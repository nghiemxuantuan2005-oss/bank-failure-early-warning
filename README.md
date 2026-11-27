# BFT65B Final Project: A Big-Data Pipeline for Bank Failure Early Warning

**Author:** Nghiêm Xuân Tuấn  
**Student ID:** 11231021  
**Course:** BFT65B – Big Data Analytics in Finance (National Economics University)  

---

## 1. Overview
This repository implements a reproducible, leak-free, end-to-end Big-Data engineering and early-warning modeling pipeline using public US Federal Deposit Insurance Corporation (FDIC) Call Reports (`1984Q1`–`2026Q2`), bank failure records, and institution metadata.

### Key Architectural Highlights
- **Part 1 – Resumable Acquisition & Partitioned Parquet Storage:** Politeness-throttled, retry-resilient FDIC API ingestion with JSON manifest verification, storing quarter-partitioned Parquet files (`Zstd` compression, explicit Arrow schema).
- **Part 2 – Point-in-Time Data Quality & Panel Construction:** Automated 6-check data-quality audit, distinguishing true FDIC-assisted failures (`failures.parquet`) from voluntary closures and mergers (`CHANGEC1` in `institutions.parquet`), and constructing a right-censoring-free forward 4-quarter failure label $y_{i,q} = \mathbb{I}(\text{FAILDATE}_i \in (q, q + 4\text{ quarters}])$ truncated at `2025Q2`.
- **Part 3 – Scalable Processing (Polars vs. pandas & PySpark Parity):** Vectorized lazy execution in Polars (`scan_parquet`, predicate/projection pushdown, window expressions) benchmarked against pandas, and reproduced in PySpark with execution plan analysis and numerical parity verification.
- **Part 4 – Leak-Free CAMELS Feature Pipeline:** 34 point-in-time financial ratios, multi-quarter momentum deltas, and cross-sectional peer z-scores computed strictly within each quarter (`REPDTE`), wrapped in a `scikit-learn` `Pipeline` fitted solely on training partitions.
- **Part 5 – Time-Ordered Validation & Cost-Sensitive Thresholding:** Purged/embargoed expanding-window cross-validation on Development (`1984Q1`–`2007Q3`), a mandatory 4-quarter embargo gap (`2007Q4`–`2008Q3`), empirical resolution-loss thresholding (`COST / QBFASSET`), Spark MLlib demonstration, and single evaluation on the held-out Test set (`2008Q4`–`2025Q2`).

---

## 2. Repository Structure
```text
├── README.md
├── requirements.txt
├── .gitignore
├── BFT65B_EndToEnd_Pipeline.ipynb   # Main executable notebook with inline outputs
└── src/
    ├── 01_acquire_fdic.py           # Resumable FDIC API acquisition & Parquet/Zstd storage
    ├── 02_data_quality_panel.py     # Automated DQ audit & point-in-time bank-quarter panel
    ├── 03_scalable_polars_spark.py  # Polars Lazy vs. pandas benchmark & PySpark parity
    ├── 04_feature_pipeline.py       # Leak-free CAMELS features & temporal train/test split
    └── 05_train_evaluate.py         # Expanding-window CV, cost threshold, MLlib & single test
```
*(Note: Raw and processed data folders `data_raw/` and `data_processed/` are excluded via `.gitignore` per submission rules.)*

---

## 3. End-to-End Reproduction Instructions

### Step 1: Install Dependencies
Python 3.10+ (and Java 11/17 for local PySpark) is required.
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Run the Pipeline End-to-End
You can execute either the Jupyter Notebook (`BFT65B_EndToEnd_Pipeline.ipynb` -> *Run All*) or the modular Python scripts in sequence:

```bash
# 1. Download full FDIC dataset (1984Q1 -> 2026Q2, ~1.68M rows, ~45-60 mins; resumable)
python src/01_acquire_fdic.py --start 1984-03-31 --end 2026-06-30

# 2. Run Data Quality Audit & Build Clean Point-in-Time Panel
python src/02_data_quality_panel.py

# 3. Benchmark Polars Lazy vs. pandas & Verify PySpark Execution Plan
python src/03_scalable_polars_spark.py

# 4. Generate Leak-Free CAMELS Features & Temporal Split (Dev / Gap / Test)
python src/04_feature_pipeline.py

# 5. Train Models, Optimize Cost-Sensitive Threshold, Run MLlib Demo & Evaluate Once on Test
python src/05_train_evaluate.py
```

All experimental metrics, benchmark timings, and model results are automatically written to `outputs/REPORT_METRICS_SUMMARY.txt` and `outputs/metrics.json`.

---

## 4. Academic Integrity & References
- **FDIC BankFind Suite API & Documentation:** Federal Deposit Insurance Corporation (`https://api.fdic.gov/banks/docs/`).
- **Starter Acquisition Logic:** Adapted from `fdic_download_starter.py` provided in the BFT65B course materials (National Economics University).
- **Literature References:**
  - Cole, R. A., & White, L. J. (2012). *Déjà Vu All Over Again: The Causes of U.S. Commercial Bank Failures This Time Around.* Journal of Financial Services Research, 42(1–2), 5–29.
  - Estrella, A., Park, S., & Peristiani, S. (2000). *Capital Ratios as Predictors of Bank Failure.* FRBNY Economic Policy Review, 6(2), 33–52.
  - López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley (Purged & Embargoed Time-Series Cross-Validation).
- **AI Assistance Disclosure:** Generative AI assistance (Gemini) was used to structure pipeline modularization, refactor Polars/PySpark benchmarking code, and refine technical documentation. All code execution, parameter verification, and empirical validation were conducted by the author.
