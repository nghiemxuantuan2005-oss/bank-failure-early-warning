"""
Part 5: Modelling, Purged Expanding-Window Validation, Cost-Sensitive Thresholding,
Spark MLlib Demo, and Single Held-Out Test Evaluation.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Load constants cleanly from 04_feature_pipeline.py
_spec = importlib.util.spec_from_file_location("feat_mod", Path(__file__).parent / "04_feature_pipeline.py")
_feat_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_feat_mod)

DEV_END_Q = _feat_mod.DEV_END_Q
TEST_START_Q = _feat_mod.TEST_START_Q
MODEL_END_Q = _feat_mod.MODEL_END_Q
FEATURE_COLS = _feat_mod.FEATURE_COLS
SEED = 42


def estimate_cost_ratio(raw_dir: Path = Path("data_raw/fdic")) -> dict:
    """
    Estimate empirical cost of missed failure (C_FN) vs false supervisory alarm (C_FP)
    from FDIC /failures resolution cost ratio COST / QBFASSET.
    """
    fails = pd.read_parquet(raw_dir / "failures.parquet")
    valid = fails[(fails["COST"] > 0) & (fails["QBFASSET"] > 0)].copy()
    valid["loss_rate"] = (valid["COST"] / valid["QBFASSET"]).clip(0.01, 0.80)
    median_loss_rate = float(valid["loss_rate"].median())
    mean_loss_rate = float(valid["loss_rate"].mean())

    # Supervisory on-site special examination & compliance burden is estimated at ~0.5% (0.005) of bank assets
    c_fp_rate = 0.005
    cost_ratio = round(median_loss_rate / c_fp_rate, 1)
    bayes_opt_tau = round(1.0 / (1.0 + cost_ratio), 4)
    return {
        "fdic_failures_with_valid_cost": int(len(valid)),
        "median_fdic_loss_rate_pct": round(median_loss_rate * 100, 2),
        "mean_fdic_loss_rate_pct": round(mean_loss_rate * 100, 2),
        "assumed_false_alarm_exam_cost_pct": round(c_fp_rate * 100, 2),
        "c_fn_to_c_fp_ratio": cost_ratio,
        "theoretical_bayes_threshold": bayes_opt_tau,
    }


def make_pipelines() -> dict[str, Pipeline]:
    baseline_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", C=0.2, random_state=SEED)),
    ])
    challenger_hgb = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=2.0,
            random_state=SEED,
        )),
    ])
    return {"LogisticRegression_Baseline": baseline_lr, "HistGradientBoosting_Primary": challenger_hgb}


def purged_expanding_cv(dev_df: pd.DataFrame, cost_ratio: float) -> dict:
    """
    4-fold Purged Expanding-Window CV inside Development (1984Q1 -> 2007Q3),
    enforcing a 4-quarter embargo gap between each train cutoff and validation window.
    """
    folds = [
        ("19911231", "19930331", "19961231"),
        ("19951231", "19970331", "20001231"),
        ("19991231", "20010331", "20041231"),
        ("20021231", "20040331", "20070930"),
    ]
    models = make_pipelines()
    cv_summary = {}

    for name, pipe in models.items():
        oof_y, oof_p = [], []
        fold_metrics = []
        for idx, (tr_end, va_start, va_end) in enumerate(folds, 1):
            tr = dev_df[dev_df["REPDTE"] <= tr_end]
            va = dev_df[(dev_df["REPDTE"] >= va_start) & (dev_df["REPDTE"] <= va_end)]

            pipe.fit(tr[FEATURE_COLS], tr["y_fail_4q"].values)
            probs = pipe.predict_proba(va[FEATURE_COLS])[:, 1]

            oof_y.append(va["y_fail_4q"].values)
            oof_p.append(probs)
            fold_metrics.append({
                "fold": idx,
                "train_end": tr_end,
                "val_window": f"{va_start}..{va_end}",
                "val_pos": int(va["y_fail_4q"].sum()),
                "pr_auc": round(float(average_precision_score(va["y_fail_4q"], probs)), 4),
                "roc_auc": round(float(roc_auc_score(va["y_fail_4q"], probs)), 4),
            })

        y_all = np.concatenate(oof_y)
        p_all = np.concatenate(oof_p)

        # Optimize alarm threshold tau* strictly on Development OOF predictions minimizing expected cost:
        # Expected Cost = C_FN * FN + C_FP * FP  (normalized with C_FP = 1, C_FN = cost_ratio)
        grid = np.linspace(0.01, 0.50, 200)
        best_tau, best_cost = 0.05, float("inf")
        for tau in grid:
            preds = (p_all >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_all, preds).ravel()
            total_cost = cost_ratio * fn + 1.0 * fp
            if total_cost < best_cost:
                best_cost = total_cost
                best_tau = float(tau)

        cv_summary[name] = {
            "oof_pr_auc": round(float(average_precision_score(y_all, p_all)), 4),
            "oof_roc_auc": round(float(roc_auc_score(y_all, p_all)), 4),
            "oof_brier": round(float(brier_score_loss(y_all, p_all)), 5),
            "optimal_threshold_tau": round(best_tau, 4),
            "folds": fold_metrics,
        }
    return cv_summary


def spark_mllib_demo(dev_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Short PySpark MLlib GBTClassifier / LogisticRegression demonstration."""
    try:
        from pyspark.ml import Pipeline as SparkPipeline
        from pyspark.ml.classification import GBTClassifier
        from pyspark.ml.evaluation import BinaryClassificationEvaluator
        from pyspark.ml.feature import Imputer as SparkImputer, VectorAssembler
        from pyspark.sql import SparkSession
    except ImportError:
        return {"pyspark_mllib_available": False}

    spark = (
        SparkSession.builder
        .appName("BFT65B-MLlib-Demo")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # Use core 12 CAMELS indicators for fast local Spark MLlib demonstration
    demo_cols = [
        "eq_to_asset", "npl_ratio", "reserve_coverage", "net_chargeoff_rate",
        "cost_to_income", "ROA", "NIMY", "liquid_to_asset",
        "loan_to_deposit", "brokered_dep_ratio", "log_asset", "asset_growth_4q",
    ]
    imputed_cols = [f"{c}_imp" for c in demo_cols]

    tr_sp = spark.createDataFrame(dev_df[demo_cols + ["y_fail_4q"]].rename(columns={"y_fail_4q": "label"}))
    te_sp = spark.createDataFrame(test_df[demo_cols + ["y_fail_4q"]].rename(columns={"y_fail_4q": "label"}))

    imputer = SparkImputer(strategy="median", inputCols=demo_cols, outputCols=imputed_cols)
    assembler = VectorAssembler(inputCols=imputed_cols, outputCol="features", handleInvalid="keep")
    gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=30, maxDepth=4, seed=SEED)

    sp_pipe = SparkPipeline(stages=[imputer, assembler, gbt])
    sp_model = sp_pipe.fit(tr_sp)
    preds = sp_model.transform(te_sp)

    eval_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    eval_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

    res = {
        "pyspark_mllib_available": True,
        "mllib_features_used": len(demo_cols),
        "mllib_test_pr_auc": round(float(eval_pr.evaluate(preds)), 4),
        "mllib_test_roc_auc": round(float(eval_roc.evaluate(preds)), 4),
    }
    spark.stop()
    return res


def main() -> None:
    feat_path = Path("data_processed/features_panel.parquet")
    Path("outputs").mkdir(exist_ok=True)

    df = pl.read_parquet(feat_path).to_pandas()
    dev_df = df[df["REPDTE"] <= DEV_END_Q].copy()
    test_df = df[(df["REPDTE"] >= TEST_START_Q) & (df["REPDTE"] <= MODEL_END_Q)].copy()

    cost_info = estimate_cost_ratio()
    cv_res = purged_expanding_cv(dev_df, cost_info["c_fn_to_c_fp_ratio"])

    # Fit final pipelines once on full Development period and evaluate ONCE on Held-Out Test (2008Q4 -> 2025Q2)
    final_models = make_pipelines()
    test_results = {}

    for name, pipe in final_models.items():
        pipe.fit(dev_df[FEATURE_COLS], dev_df["y_fail_4q"].values)
        test_probs = pipe.predict_proba(test_df[FEATURE_COLS])[:, 1]
        y_test = test_df["y_fail_4q"].values

        tau_star = cv_res[name]["optimal_threshold_tau"]
        y_pred = (test_probs >= tau_star).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        # Top-decile capture rate (ranking efficacy for bank examiners)
        cutoff_top10 = np.quantile(test_probs, 0.90)
        recall_at_top10pct = float(y_test[test_probs >= cutoff_top10].sum() / max(y_test.sum(), 1))

        test_results[name] = {
            "selected_threshold_tau": tau_star,
            "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "test_brier_score": round(float(brier_score_loss(y_test, test_probs)), 5),
            "test_recall_at_tau": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_precision_at_tau": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1_at_tau": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "recall_in_top_10pct_risk_bucket": round(recall_at_top10pct, 4),
            "confusion_matrix": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
        }

    mllib_res = spark_mllib_demo(dev_df, test_df)

    all_metrics = {
        "cost_calibration": cost_info,
        "development_cv": cv_res,
        "held_out_test_single_evaluation": test_results,
        "spark_mllib_demo": mllib_res,
    }
    Path("outputs/metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # Consolidate all parts into a single human-readable summary for the PDF report
    summary_lines = ["=== BFT65B FINAL REPORT EXPERIMENTAL SUMMARY ==="]
    for fn_name in ["part1_acquisition_summary.json", "dq_summary.json", "part3_benchmark.json", "part4_split_summary.json", "metrics.json"]:
        p = Path("outputs") / fn_name
        if p.exists():
            summary_lines.append(f"\n--- {fn_name} ---")
            summary_lines.append(p.read_text(encoding="utf-8"))

    Path("outputs/REPORT_METRICS_SUMMARY.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print("\n=== Part 5: Final Model & Test Evaluation ===")
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
