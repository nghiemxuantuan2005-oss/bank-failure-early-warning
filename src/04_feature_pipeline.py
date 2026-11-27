"""
Part 4: Leak-Free CAMELS Feature Engineering & Temporal Split.
Builds 34 point-in-time supervisory features aligned with CAMELS pillars:
  - C (Capital Adequacy): eq_to_asset, tier1_rbc, total_rbc, capital_buffer_chg_4q
  - A (Asset Quality): npl_ratio, p3_ratio, p9_ratio, na_ratio, ore_ratio, reserve_coverage, net_chargeoff_rate, npl_chg_4q
  - M (Management Quality): cost_to_income, nonii_share, overhead_to_asset, asset_growth_1q, asset_growth_4q, loan_growth_4q
  - E (Earnings): roa, roe, nimy, net_interest_spread, provision_to_asset, roa_chg_4q, roa_vol_4q
  - L (Liquidity): cash_to_asset, liquid_to_asset, loan_to_deposit, core_deposit_ratio, brokered_dep_ratio, liq_chg_4q
  - S / Peer & Size Context: log_asset, eq_zscore_q, npl_zscore_q, roa_zscore_q, liq_zscore_q

Temporal Split (Zero Leakage):
  - Development Period: 1984Q1 -> 2007Q3 (includes 1984-1993 S&L crisis)
  - Embargo Gap:        2007Q4 -> 2008Q3 (4 full quarters gap >= 4q label horizon)
  - Held-Out Test:      2008Q4 -> 2025Q2 (includes 2008-2014 GFC wave & 2023 regional bank failures, >> 50 failures)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

DEV_END_Q = "20070930"
TEST_START_Q = "20081231"
MODEL_END_Q = "20250630"

FEATURE_COLS = [
    # Capital (5)
    "eq_to_asset", "tier1_rbc", "total_rbc", "eq_chg_1q", "eq_chg_4q",
    # Asset Quality (8)
    "npl_ratio", "p3_ratio", "p9_ratio", "na_ratio", "ore_ratio",
    "reserve_coverage", "net_chargeoff_rate", "npl_chg_4q",
    # Management & Growth (6)
    "cost_to_income", "nonii_share", "overhead_to_asset",
    "asset_growth_1q", "asset_growth_4q", "loan_growth_4q",
    # Earnings (7)
    "ROA", "ROE", "NIMY", "net_int_margin_calc", "provision_to_asset",
    "roa_chg_4q", "roa_vol_4q",
    # Liquidity & Funding (6)
    "cash_to_asset", "liquid_to_asset", "loan_to_deposit",
    "core_deposit_ratio", "brokered_dep_ratio", "liq_chg_4q",
    # Size & Cross-Sectional Peer Relative Z-Scores (5)
    "log_asset", "eq_zscore_q", "npl_zscore_q", "roa_zscore_q", "liq_zscore_q",
]


def build_feature_table(panel_path: Path = Path("data_processed/clean_panel.parquet"),
                        out_path: Path = Path("data_processed/features_panel.parquet")) -> dict:
    eps = 1.0  # $1k stabilizer in denominator
    lf = pl.scan_parquet(panel_path).sort(["CERT", "REPDTE"])

    # Step 1: Contemporaneous point-in-time ratios (strictly quarter q information)
    lf = lf.with_columns([
        (pl.col("EQ") / pl.col("ASSET")).alias("eq_to_asset"),
        (pl.col("RBC1AAJ") / 100.0).alias("tier1_rbc"),
        (pl.col("RBCRWAJ") / 100.0).alias("total_rbc"),

        (pl.col("NCLNLS") / (pl.col("LNLSGR") + eps)).alias("npl_ratio"),
        (pl.col("P3ASSET") / (pl.col("LNLSGR") + eps)).alias("p3_ratio"),
        (pl.col("P9ASSET") / (pl.col("LNLSGR") + eps)).alias("p9_ratio"),
        (pl.col("NAASSET") / (pl.col("LNLSGR") + eps)).alias("na_ratio"),
        (pl.col("ORE") / pl.col("ASSET")).alias("ore_ratio"),
        (pl.col("LNATRES") / (pl.col("NCLNLS") + eps)).alias("reserve_coverage"),
        (pl.col("NTLNLS") / (pl.col("LNLSGR") + eps)).alias("net_chargeoff_rate"),

        (pl.col("NONIX") / (pl.col("INTINC") - pl.col("EINTEXP") + pl.col("NONII") + eps)).alias("cost_to_income"),
        (pl.col("NONII") / (pl.col("INTINC") + pl.col("NONII") + eps)).alias("nonii_share"),
        (pl.col("NONIX") / pl.col("ASSET")).alias("overhead_to_asset"),

        ((pl.col("INTINC") - pl.col("EINTEXP")) / pl.col("ASSET")).alias("net_int_margin_calc"),
        (pl.col("ELNATR") / pl.col("ASSET")).alias("provision_to_asset"),

        (pl.col("CHBAL") / pl.col("ASSET")).alias("cash_to_asset"),
        ((pl.col("CHBAL") + pl.col("SC")) / pl.col("ASSET")).alias("liquid_to_asset"),
        (pl.col("LNLSNET") / (pl.col("DEP") + eps)).alias("loan_to_deposit"),
        (pl.col("DEPDOM") / (pl.col("DEP") + eps)).alias("core_deposit_ratio"),
        (pl.col("BRO") / (pl.col("DEP") + eps)).alias("brokered_dep_ratio"),

        pl.col("ASSET").log().alias("log_asset"),
    ])

    # Step 2: Backward-looking bank trajectory features (lags over CERT, strictly <= q)
    lf = lf.with_columns([
        (pl.col("eq_to_asset") - pl.col("eq_to_asset").shift(1).over("CERT")).alias("eq_chg_1q"),
        (pl.col("eq_to_asset") - pl.col("eq_to_asset").shift(4).over("CERT")).alias("eq_chg_4q"),
        (pl.col("npl_ratio") - pl.col("npl_ratio").shift(4).over("CERT")).alias("npl_chg_4q"),
        ((pl.col("ASSET") / (pl.col("ASSET").shift(1).over("CERT") + eps)) - 1.0).alias("asset_growth_1q"),
        ((pl.col("ASSET") / (pl.col("ASSET").shift(4).over("CERT") + eps)) - 1.0).alias("asset_growth_4q"),
        ((pl.col("LNLSGR") / (pl.col("LNLSGR").shift(4).over("CERT") + eps)) - 1.0).alias("loan_growth_4q"),
        (pl.col("ROA") - pl.col("ROA").shift(4).over("CERT")).alias("roa_chg_4q"),
        pl.col("ROA").rolling_std(window_size=4, min_samples=2).over("CERT").alias("roa_vol_4q"),
        (pl.col("liquid_to_asset") - pl.col("liquid_to_asset").shift(4).over("CERT")).alias("liq_chg_4q"),
    ])

    # Step 3: Cross-sectional peer z-scores within the SAME quarter REPDTE (zero future leakage)
    for src_col, z_col in [
        ("eq_to_asset", "eq_zscore_q"),
        ("npl_ratio", "npl_zscore_q"),
        ("ROA", "roa_zscore_q"),
        ("liquid_to_asset", "liq_zscore_q"),
    ]:
        lf = lf.with_columns(
            ((pl.col(src_col) - pl.col(src_col).mean().over("REPDTE"))
             / (pl.col(src_col).std().over("REPDTE") + 1e-8)).alias(z_col)
        )

    keep_cols = ["CERT", "REPDTE", "q_date", "fail_date", "y_fail_4q"] + FEATURE_COLS
    df = lf.select(keep_cols).collect()

    # Replace +/- inf with null for clean median imputation inside sklearn Pipeline
    df = df.with_columns([
        pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
        for c in FEATURE_COLS
    ])

    df.write_parquet(out_path, compression="zstd")

    dev_df = df.filter(pl.col("REPDTE") <= DEV_END_Q)
    gap_df = df.filter((pl.col("REPDTE") > DEV_END_Q) & (pl.col("REPDTE") < TEST_START_Q))
    test_df = df.filter((pl.col("REPDTE") >= TEST_START_Q) & (pl.col("REPDTE") <= MODEL_END_Q))

    dev_unique_fails = dev_df.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique()
    test_unique_fails = test_df.filter(pl.col("y_fail_4q") == 1)["CERT"].n_unique()

    split_meta = {
        "num_features": len(FEATURE_COLS),
        "feature_names": FEATURE_COLS,
        "dev_period": f"1984Q1 -> 2007Q3 (<= {DEV_END_Q})",
        "gap_period": f"2007Q4 -> 2008Q3 (4 quarters embargo)",
        "test_period": f"2008Q4 -> 2025Q2 (>= {TEST_START_Q})",
        "dev_rows": int(dev_df.height),
        "dev_pos_labels": int(dev_df["y_fail_4q"].sum()),
        "dev_unique_failed_banks": int(dev_unique_fails),
        "gap_rows_excluded": int(gap_df.height),
        "test_rows": int(test_df.height),
        "test_pos_labels": int(test_df["y_fail_4q"].sum()),
        "test_unique_failed_banks": int(test_unique_fails),
    }
    Path("outputs/part4_split_summary.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    print("=== Part 4: Feature Pipeline & Temporal Split Summary ===")
    print(json.dumps(split_meta, indent=2))
    assert test_unique_fails >= 50, f"Test period requires >= 50 failures, got {test_unique_fails}"
    return split_meta


if __name__ == "__main__":
    build_feature_table()
