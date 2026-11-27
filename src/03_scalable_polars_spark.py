"""
Part 3: Scalable Processing — Polars Lazy Engine vs. pandas Baseline & PySpark Parity.
Benchmarks core panel window transformations (lagged growth, rolling volatility, cross-sectional z-scores)
across Polars Lazy and pandas, then reproduces the exact logic in PySpark to verify numerical parity
and inspect the Catalyst physical execution plan.
"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


def polars_transform(panel_path: Path) -> pl.DataFrame:
    lf = pl.scan_parquet(panel_path)
    lf = lf.sort(["CERT", "REPDTE"]).with_columns([
        (pl.col("EQ") / pl.col("ASSET")).alias("eq_to_asset"),
        (pl.col("NCLNLS") / (pl.col("LNLSGR") + 1.0)).alias("npl_ratio"),
        ((pl.col("CHBAL") + pl.col("SC")) / pl.col("ASSET")).alias("liq_ratio"),
        pl.col("ASSET").log().alias("log_asset"),
    ]).with_columns([
        # 4-quarter asset growth & equity ratio change per bank (CERT)
        ((pl.col("ASSET") / pl.col("ASSET").shift(4).over("CERT")) - 1.0).alias("asset_growth_4q"),
        (pl.col("eq_to_asset") - pl.col("eq_to_asset").shift(4).over("CERT")).alias("eq_ratio_chg_4q"),
        pl.col("ROA").rolling_std(window_size=4, min_samples=2).over("CERT").alias("roa_vol_4q"),
    ]).with_columns([
        # Cross-sectional peer z-score within each quarter REPDTE (zero look-ahead)
        ((pl.col("eq_to_asset") - pl.col("eq_to_asset").mean().over("REPDTE"))
         / (pl.col("eq_to_asset").std().over("REPDTE") + 1e-8)).alias("eq_zscore_q"),
        ((pl.col("npl_ratio") - pl.col("npl_ratio").mean().over("REPDTE"))
         / (pl.col("npl_ratio").std().over("REPDTE") + 1e-8)).alias("npl_zscore_q"),
    ])
    return lf.collect()


def pandas_transform(panel_path: Path) -> pd.DataFrame:
    cols = ["CERT", "REPDTE", "ASSET", "EQ", "NCLNLS", "LNLSGR", "CHBAL", "SC", "ROA", "y_fail_4q"]
    df = pd.read_parquet(panel_path, columns=cols)
    df = df.sort_values(["CERT", "REPDTE"], kind="mergesort").reset_index(drop=True)

    df["eq_to_asset"] = df["EQ"] / df["ASSET"]
    df["npl_ratio"] = df["NCLNLS"] / (df["LNLSGR"] + 1.0)
    df["liq_ratio"] = (df["CHBAL"] + df["SC"]) / df["ASSET"]
    df["log_asset"] = np.log(df["ASSET"])

    g_cert = df.groupby("CERT", sort=False)
    df["asset_growth_4q"] = (df["ASSET"] / g_cert["ASSET"].shift(4)) - 1.0
    df["eq_ratio_chg_4q"] = df["eq_to_asset"] - g_cert["eq_to_asset"].shift(4)
    df["roa_vol_4q"] = g_cert["ROA"].rolling(4, min_periods=2).std().reset_index(level=0, drop=True)

    g_q = df.groupby("REPDTE", sort=False)
    df["eq_zscore_q"] = (df["eq_to_asset"] - g_q["eq_to_asset"].transform("mean")) / (
        g_q["eq_to_asset"].transform("std") + 1e-8
    )
    df["npl_zscore_q"] = (df["npl_ratio"] - g_q["npl_ratio"].transform("mean")) / (
        g_q["npl_ratio"].transform("std") + 1e-8
    )
    return df


def pyspark_parity_check(panel_path: Path, pl_df: pl.DataFrame) -> dict:
    try:
        from pyspark.sql import SparkSession, Window
        from pyspark.sql import functions as F
    except ImportError:
        return {"pyspark_available": False, "note": "Install pyspark to run Spark parity verification."}

    spark = (
        SparkSession.builder
        .appName("BFT65B-FDIC-Parity")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    t0 = time.perf_counter()
    sdf = spark.read.parquet(str(panel_path)).select(
        "CERT", "REPDTE", "ASSET", "EQ", "NCLNLS", "LNLSGR", "CHBAL", "SC", "ROA"
    )
    w_cert = Window.partitionBy("CERT").orderBy("REPDTE")
    w_q = Window.partitionBy("REPDTE")

    sdf_feat = (
        sdf
        .withColumn("eq_to_asset", F.col("EQ") / F.col("ASSET"))
        .withColumn("npl_ratio", F.col("NCLNLS") / (F.col("LNLSGR") + F.lit(1.0)))
        .withColumn("asset_growth_4q", (F.col("ASSET") / F.lag("ASSET", 4).over(w_cert)) - F.lit(1.0))
        .withColumn("eq_ratio_chg_4q", F.col("eq_to_asset") - F.lag("eq_to_asset", 4).over(w_cert))
        .withColumn(
            "eq_zscore_q",
            (F.col("eq_to_asset") - F.avg("eq_to_asset").over(w_q))
            / (F.stddev_samp("eq_to_asset").over(w_q) + F.lit(1e-8)),
        )
    )

    plan_str = sdf_feat._jdf.queryExecution().simpleString()
    sp_pd = sdf_feat.select("CERT", "REPDTE", "eq_to_asset", "asset_growth_4q", "eq_zscore_q").toPandas()
    spark_sec = time.perf_counter() - t0
    spark.stop()

    pl_sub = pl_df.select(["CERT", "REPDTE", "eq_to_asset", "asset_growth_4q", "eq_zscore_q"]).to_pandas()
    merged = pl_sub.merge(sp_pd, on=["CERT", "REPDTE"], suffixes=("_pl", "_sp"))

    max_diff_eq = float(np.nanmax(np.abs(merged["eq_to_asset_pl"] - merged["eq_to_asset_sp"])))
    max_diff_growth = float(np.nanmax(np.abs(merged["asset_growth_4q_pl"] - merged["asset_growth_4q_sp"])))
    max_diff_z = float(np.nanmax(np.abs(merged["eq_zscore_q_pl"] - merged["eq_zscore_q_sp"])))

    return {
        "pyspark_available": True,
        "pyspark_wall_sec": round(spark_sec, 3),
        "max_abs_diff_eq_to_asset": max_diff_eq,
        "max_abs_diff_asset_growth_4q": max_diff_growth,
        "max_abs_diff_eq_zscore_q": max_diff_z,
        "catalyst_plan_excerpt": plan_str[:1200],
    }


def main() -> None:
    panel_path = Path("data_processed/clean_panel.parquet")
    Path("outputs").mkdir(exist_ok=True)

    # Warmup Polars
    _ = polars_transform(panel_path)

    tracemalloc.start()
    t0 = time.perf_counter()
    pl_df = polars_transform(panel_path)
    polars_sec = time.perf_counter() - t0
    _, polars_peak_py_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    pd_df = pandas_transform(panel_path)
    pandas_sec = time.perf_counter() - t0
    _, pandas_peak_py_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    spark_res = pyspark_parity_check(panel_path, pl_df)

    bench = {
        "rows_processed": int(pl_df.height),
        "polars_lazy_wall_sec": round(polars_sec, 3),
        "pandas_wall_sec": round(pandas_sec, 3),
        "polars_speedup_vs_pandas_x": round(pandas_sec / max(polars_sec, 1e-6), 2),
        "pandas_python_heap_peak_mb": round(pandas_peak_py_mem / (1024 ** 2), 2),
        "polars_python_heap_peak_mb": round(polars_peak_py_mem / (1024 ** 2), 2),
        "pyspark_verification": spark_res,
    }
    Path("outputs/part3_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("=== Part 3: Scalable Processing Benchmark ===")
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
