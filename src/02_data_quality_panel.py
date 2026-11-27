"""
Part 2: Automated Data Quality Audit & Point-in-Time Clean Bank-Quarter Panel.
Handles:
  1. Duplicate (CERT, REPDTE) keys
  2. Structural anomalies (ASSET <= 0, negative loans/reserves/deposits)
  3. Ratio unit normalization (FDIC ratios reported in %, e.g., ROA = 1.15 -> 0.0115 or kept consistent)
  4. Missingness & historical Call Report reporting regimes (e.g., Basel RBC1AAJ post-1990s)
  5. Exited banks disambiguation: true failures (/failures) vs mergers/voluntary exits (/institutions)
  6. Point-in-time target label y_{i,q} = 1{FAILDATE in (q, q + 4 quarters]}, truncated at 2025Q2
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


def run_quality_and_panel(raw_dir: Path = Path("data_raw/fdic"),
                          proc_dir: Path = Path("data_processed")) -> dict:
    proc_dir.mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    fin = pl.read_parquet(raw_dir / "financials_zstd" / "*.parquet")
    fails = pl.read_parquet(raw_dir / "failures.parquet")
    inst = pl.read_parquet(raw_dir / "institutions.parquet")

    raw_rows = fin.height
    distinct_banks_raw = fin["CERT"].n_unique()

    # 1. Check & remove exact/key duplicates
    dup_count = fin.filter(fin.select(["CERT", "REPDTE"]).is_duplicated()).height
    fin = fin.unique(subset=["CERT", "REPDTE"], keep="last")

    # 2. Parse quarter-end date cleanly
    fin = fin.with_columns(
        pl.col("REPDTE").str.strptime(pl.Date, "%Y%m%d").alias("q_date")
    )

    # 3. Structural domain checks
    bad_asset_count = fin.filter(pl.col("ASSET").is_null() | (pl.col("ASSET") <= 0)).height
    neg_dep_count = fin.filter(pl.col("DEP") < 0).height
    neg_ln_count = fin.filter(pl.col("LNLSGR") < 0).height

    # Drop invalid reporting shells with missing or non-positive total assets
    fin = fin.filter(pl.col("ASSET").is_not_null() & (pl.col("ASSET") > 0))

    # Winsorize/sanitize impossible negative stock quantities (accounting artifacts) to null for clean imputation
    non_neg_cols = ["DEP", "DEPDOM", "BRO", "CHBAL", "SC", "LNLSGR", "LNLSNET",
                    "LNRE", "LNCI", "LNCON", "LNATRES", "NCLNLS", "P3ASSET", "P9ASSET", "NAASSET", "ORE"]
    fin = fin.with_columns([
        pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).alias(c)
        for c in non_neg_cols
    ])

    # 4. Prepare Failures & Institutions exit taxonomy
    # Parse FAILDATE flexibly (FDIC uses MM/DD/YYYY or YYYY-MM-DD)
    fails_clean = (
        fails
        .filter(pl.col("CERT").is_not_null())
        .with_columns(
            pl.col("FAILDATE").cast(pl.Utf8).str.replace_all("-", "/").str.strptime(pl.Date, "%m/%d/%Y", strict=False).alias("fail_date")
        )
        .filter(pl.col("fail_date").is_not_null())
        .sort("fail_date")
        .unique(subset=["CERT"], keep="first")
        .select(["CERT", "fail_date", "COST", "QBFASSET", "RESTYPE"])
    )

    inst_clean = (
        inst
        .filter(pl.col("CERT").is_not_null())
        .unique(subset=["CERT"], keep="last")
        .select(["CERT", "BKCLASS", "ACTIVE", "ESTYMD", "ENDEFYMD", "CHANGEC1"])
    )

    # Join static metadata & failure dates (strictly for label construction, NEVER as model features!)
    panel = (
        fin
        .join(inst_clean, on="CERT", how="left")
        .join(fails_clean.select(["CERT", "fail_date"]), on="CERT", how="left")
    )

    # 5. Remove post-failure zombie filings if any exist (q_date >= fail_date)
    post_fail_rows = panel.filter(pl.col("fail_date").is_not_null() & (pl.col("q_date") >= pl.col("fail_date"))).height
    panel = panel.filter(pl.col("fail_date").is_null() | (pl.col("q_date") < pl.col("fail_date")))

    # 6. Construct Point-in-Time Target Label:
    # y_{i,q} = 1 if bank i fails in (q_date, q_date + 4 quarters (~366 days)], else 0.
    # Mergers / voluntary closures (fail_date is null, ACTIVE == 0) remain y = 0 (censoring, NOT failure).
    panel = panel.with_columns(
        pl.col("q_date").dt.offset_by("1y").alias("horizon_end")
    ).with_columns(
        pl.when(
            pl.col("fail_date").is_not_null()
            & (pl.col("fail_date") > pl.col("q_date"))
            & (pl.col("fail_date") <= pl.col("horizon_end"))
        )
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("y_fail_4q")
    )

    # Truncate modeling panel at 2025Q2 (2025-06-30) so every quarter has a full observed 4-quarter forward window up to 2026Q2
    panel_model = panel.filter(pl.col("REPDTE") <= "20250630").sort(["CERT", "REPDTE"])

    # Compute missingness diagnostics on key Call Report fields
    missing_rates = {
        c: round(float(panel_model[c].null_count() / panel_model.height * 100), 2)
        for c in ["ASSET", "DEP", "EQ", "CHBAL", "SC", "LNLSGR", "LNATRES", "NCLNLS", "ROA", "ROE", "NIMY", "RBC1AAJ"]
    }

    # Exit taxonomy breakdown
    inactive_banks = inst_clean.filter(pl.col("ACTIVE") == 0)
    failed_certs = set(fails_clean["CERT"].to_list())
    inactive_certs = set(inactive_banks["CERT"].to_list())
    non_failure_exits = len(inactive_certs - failed_certs)

    out_path = proc_dir / "clean_panel.parquet"
    panel_model.write_parquet(out_path, compression="zstd")

    dq_report = {
        "raw_financial_rows": int(raw_rows),
        "distinct_banks_raw": int(distinct_banks_raw),
        "duplicate_cert_repdte_removed": int(dup_count),
        "non_positive_or_null_asset_removed": int(bad_asset_count),
        "negative_deposit_anomalies_sanitized": int(neg_dep_count),
        "negative_loan_anomalies_sanitized": int(neg_ln_count),
        "post_failure_rows_removed": int(post_fail_rows),
        "total_fdic_failures_matched": int(fails_clean.height),
        "non_failure_exits_mergers_closures": int(non_failure_exits),
        "clean_panel_rows_up_to_2025Q2": int(panel_model.height),
        "distinct_banks_clean": int(panel_model["CERT"].n_unique()),
        "positive_bank_quarter_labels": int(panel_model["y_fail_4q"].sum()),
        "positive_base_rate_pct": round(float(panel_model["y_fail_4q"].mean() * 100), 4),
        "field_missingness_pct": missing_rates,
    }
    Path("outputs/dq_summary.json").write_text(json.dumps(dq_report, indent=2), encoding="utf-8")
    print("=== Part 2: Data Quality & Point-in-Time Panel Summary ===")
    print(json.dumps(dq_report, indent=2))
    return dq_report


if __name__ == "__main__":
    run_quality_and_panel()
