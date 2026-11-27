"""
Part 1: Reproducible & Resumable FDIC Data Acquisition + Storage Layout Benchmark.
Downloads Call Reports (/financials, 1984Q1-2026Q2), /failures, and /institutions
via the public FDIC BankFind API and compares Zstd Parquet vs. Snappy Parquet vs. Raw CSV.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "https://api.fdic.gov/banks"
PAGE_SIZE = 10_000

FIN_FIELDS = [
    "CERT", "REPDTE", "STNAME",
    "ASSET", "DEP", "DEPDOM", "EQ", "BRO", "CHBAL", "SC",
    "LNLSGR", "LNLSNET", "LNRE", "LNCI", "LNCON", "LNATRES",
    "NCLNLS", "P3ASSET", "P9ASSET", "NAASSET", "NTLNLS", "ORE",
    "NETINC", "INTINC", "EINTEXP", "NONII", "NONIX", "ELNATR",
    "ROA", "ROE", "NIMY",
    "RBC1AAJ", "RBCRWAJ",
]
FAIL_FIELDS = ["CERT", "NAME", "CITYST", "FAILDATE", "FAILYR", "COST", "QBFASSET", "QBFDEP", "RESTYPE"]
INST_FIELDS = ["CERT", "NAME", "STNAME", "BKCLASS", "ACTIVE", "ESTYMD", "ENDEFYMD", "CHANGEC1", "INSDATE"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "NEU-BFT65B-EarlyWarningPipeline/1.0"})


def get_json(endpoint: str, params: dict, max_retries: int = 6, pause: float = 0.6) -> dict:
    url = f"{BASE}/{endpoint}"
    for attempt in range(1, max_retries + 1):
        try:
            r = SESSION.get(url, params=params, timeout=180)
            if r.status_code == 200:
                time.sleep(pause)
                return r.json()
            print(f"    HTTP {r.status_code} (attempt {attempt}) - retrying")
        except requests.RequestException as exc:
            print(f"    {type(exc).__name__} (attempt {attempt}) - retrying")
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"Failed after {max_retries} attempts: {url} | params={params}")


def fetch_all(endpoint: str, fields: list[str], filters: str | None = None,
              sort_by: str = "CERT") -> tuple[pd.DataFrame, int]:
    rows, offset, total = [], 0, None
    while True:
        params = {
            "fields": ",".join(fields),
            "limit": PAGE_SIZE,
            "offset": offset,
            "sort_by": sort_by,
            "sort_order": "ASC",
            "format": "json",
        }
        if filters:
            params["filters"] = filters
        js = get_json(endpoint, params)
        total = js["meta"]["total"]
        page = [rec["data"] for rec in js["data"]]
        rows.extend(page)
        offset += len(page)
        if not page or offset >= total:
            break
    df = pd.DataFrame(rows)
    return df.drop(columns=["ID"], errors="ignore"), total


def enforce_financial_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    df["REPDTE"] = df["REPDTE"].astype(str)
    df["STNAME"] = df["STNAME"].astype(str)
    numeric_cols = [c for c in FIN_FIELDS if c not in ("CERT", "REPDTE", "STNAME")]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = pd.NA
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df[FIN_FIELDS]


def quarter_ends(start: date, end: date) -> list[str]:
    ends = []
    for y in range(start.year, end.year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            q = date(y, m, d)
            if start <= q <= end:
                ends.append(q.strftime("%Y%m%d"))
    return ends


def download_financials(out: Path, quarters: list[str]) -> None:
    fin_dir = out / "financials_zstd"
    fin_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest_financials.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for i, q in enumerate(quarters, 1):
        target = fin_dir / f"REPDTE={q}.parquet"
        if target.exists() and manifest.get(q, {}).get("complete"):
            print(f"[{i}/{len(quarters)}] {q}: cached & complete, skipped")
            continue
        t0 = time.time()
        df, total = fetch_all("financials", FIN_FIELDS, filters=f"REPDTE:{q}")
        if df.empty:
            print(f"[{i}/{len(quarters)}] {q}: empty response (unpublished quarter)")
            continue
        df = enforce_financial_types(df)
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, target, compression="zstd", compression_level=3, use_dictionary=True)

        complete = (len(df) == total) and (not df.duplicated(["CERT", "REPDTE"]).any())
        manifest[q] = {
            "rows": int(len(df)),
            "api_total": int(total),
            "complete": bool(complete),
            "bytes_zstd": int(target.stat().st_size),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[{i}/{len(quarters)}] {q}: {len(df):>6,} rows (API={total:,}) "
              f"{'OK' if complete else 'INCOMPLETE'} | {time.time() - t0:5.1f}s")


def download_small_tables(out: Path) -> dict:
    meta = {}
    for name, fields, sort_by in (("failures", FAIL_FIELDS, "FAILDATE"),
                                  ("institutions", INST_FIELDS, "CERT")):
        t0 = time.time()
        df, total = fetch_all(name, fields, sort_by=sort_by)
        for c in fields:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[fields]
        df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
        target = out / f"{name}.parquet"
        df.to_parquet(target, index=False, compression="zstd")
        meta[name] = {"rows": int(len(df)), "api_total": int(total), "bytes": int(target.stat().st_size)}
        print(f"{name:<12}: {len(df):>6,} rows (API={total:,}) | {time.time() - t0:5.1f}s")
    return meta


def benchmark_storage(out: Path) -> dict:
    """Measure storage footprint & selective column scan latency: CSV vs Snappy vs Zstd."""
    fin_dir = out / "financials_zstd"
    files = sorted(fin_dir.glob("REPDTE=*.parquet"))
    zstd_bytes = sum(f.stat().st_size for f in files)

    # Sample 12 quarters (or all if <= 12) to extrapolate exact CSV & Snappy ratios cleanly
    sample_files = files[-12:]
    sample_df = pd.concat([pd.read_parquet(f) for f in sample_files], ignore_index=True)

    tmp_csv = out / "_bench_sample.csv"
    tmp_snappy = out / "_bench_sample_snappy.parquet"
    tmp_zstd = out / "_bench_sample_zstd.parquet"

    sample_df.to_csv(tmp_csv, index=False)
    sample_df.to_parquet(tmp_snappy, index=False, compression="snappy")
    sample_df.to_parquet(tmp_zstd, index=False, compression="zstd")

    csv_ratio = tmp_csv.stat().st_size / tmp_zstd.stat().st_size
    snappy_ratio = tmp_snappy.stat().st_size / tmp_zstd.stat().st_size

    # Selective 5-column read speed comparison on sample
    cols = ["CERT", "REPDTE", "ASSET", "EQ", "ROA"]
    t0 = time.perf_counter()
    _ = pd.read_csv(tmp_csv, usecols=cols)
    csv_read_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = pd.read_parquet(tmp_zstd, columns=cols)
    zstd_read_ms = (time.perf_counter() - t0) * 1000

    tmp_csv.unlink(missing_ok=True)
    tmp_snappy.unlink(missing_ok=True)
    tmp_zstd.unlink(missing_ok=True)

    stats = {
        "zstd_total_mb": round(zstd_bytes / (1024 ** 2), 2),
        "est_snappy_total_mb": round((zstd_bytes * snappy_ratio) / (1024 ** 2), 2),
        "est_raw_csv_total_mb": round((zstd_bytes * csv_ratio) / (1024 ** 2), 2),
        "csv_to_zstd_compression_ratio": round(csv_ratio, 2),
        "sample_5col_read_csv_ms": round(csv_read_ms, 2),
        "sample_5col_read_zstd_ms": round(zstd_read_ms, 2),
        "read_speedup_x": round(csv_read_ms / max(zstd_read_ms, 1e-6), 2),
    }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1984-03-31")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--out", default="data_raw/fdic")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    quarters = quarter_ends(date.fromisoformat(args.start), date.fromisoformat(args.end))
    print(f"=== Part 1: Acquiring FDIC Data ({quarters[0]} -> {quarters[-1]}, {len(quarters)} quarters) ===")
    download_financials(out, quarters)
    small_meta = download_small_tables(out)

    manifest = json.loads((out / "manifest_financials.json").read_text(encoding="utf-8"))
    total_fin_rows = sum(v["rows"] for v in manifest.values())
    incomplete_q = [q for q, v in manifest.items() if not v["complete"]]
    storage_bench = benchmark_storage(out)

    summary = {
        "download_date": datetime.now().strftime("%Y-%m-%d"),
        "quarters_count": len(manifest),
        "financials_rows": total_fin_rows,
        "incomplete_quarters": incomplete_q,
        "failures_rows": small_meta["failures"]["rows"],
        "institutions_rows": small_meta["institutions"]["rows"],
        "storage_benchmark": storage_bench,
    }
    Path("outputs/part1_acquisition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Part 1 Summary ===")
    print(json.dumps(summary, indent=2))
    if incomplete_q:
        sys.exit(1)


if __name__ == "__main__":
    main()
