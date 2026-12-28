#!/usr/bin/env python3
"""Step 4: Clean, label, engineer causal features, and split dataset by run_id."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

BASE_NUMERIC_COLS = [
    "cpu_usage_rate",
    "cpu_throttled_rate",
    "memory_working_set_bytes",
    "memory_limit_bytes",
    "memory_to_limit_ratio",
    "network_rx_bytes_rate",
    "network_tx_bytes_rate",
    "container_restart_count",
    "http_request_count",
    "http_error_rate",
    "p95_latency_ms",
    "container_running",
]

ROLLING_SIGNAL_COLS = [
    "cpu_usage_rate",
    "cpu_throttled_rate",
    "memory_to_limit_ratio",
    "network_rx_bytes_rate",
    "network_tx_bytes_rate",
    "http_request_count",
    "http_error_rate",
    "p95_latency_ms",
]


def parse_utc_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def load_and_clean_run(run_row: pd.Series, horizon_sec: int) -> pd.DataFrame:
    run_id = run_row["run_id"]
    csv_path = RUNS_DIR / run_id / "metrics.csv"
    df = pd.read_csv(csv_path)
    df["timestamp_dt"] = parse_utc_series(df["timestamp_utc"])
    df = df.sort_values("timestamp_dt").reset_index(drop=True)

    fault = str(run_row["fault"])
    fault_start_dt = (
        pd.to_datetime(run_row["fault_start_utc"], utc=True)
        if pd.notna(run_row["fault_start_utc"]) and str(run_row["fault_start_utc"]).strip()
        else None
    )
    failure_dt = (
        pd.to_datetime(run_row["failure_time_utc"], utc=True)
        if pd.notna(run_row["failure_time_utc"]) and str(run_row["failure_time_utc"]).strip()
        else None
    )

    # Trim post-failure rows so the model only learns from pre-failure / active-normal data
    if failure_dt is not None:
        df = df[df["timestamp_dt"] <= failure_dt].copy()

    # Drop disk_io_bytes_rate (predominantly missing across cAdvisor overlayfs on Linux)
    if "disk_io_bytes_rate" in df.columns:
        df = df.drop(columns=["disk_io_bytes_rate"])

    # Strictly causal imputation within run_id: forward-fill only, then 0 for leading startup NaNs
    for col in BASE_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").ffill().fillna(0.0)

    # Labels
    if fault == "normal" or failure_dt is None:
        df["y_binary"] = 0
        df["y_fault_class"] = "normal"
        df["time_to_failure_sec"] = np.nan
    else:
        horizon_start = failure_dt - pd.Timedelta(seconds=horizon_sec)
        effective_start = max(fault_start_dt, horizon_start) if fault_start_dt is not None else horizon_start
        in_window = (df["timestamp_dt"] >= effective_start) & (df["timestamp_dt"] <= failure_dt)
        df["y_binary"] = in_window.astype(int)
        df["y_fault_class"] = np.where(in_window, fault, "normal")
        df["time_to_failure_sec"] = (failure_dt - df["timestamp_dt"]).dt.total_seconds()

    # Causal rolling & delta features (5s step -> 3=15s, 6=30s, 12=60s)
    for col in ROLLING_SIGNAL_COLS:
        s = df[col]
        for win, label in [(3, "15s"), (6, "30s"), (12, "60s")]:
            df[f"{col}_mean_{label}"] = s.rolling(window=win, min_periods=1).mean()
            df[f"{col}_std_{label}"] = s.rolling(window=win, min_periods=1).std().fillna(0.0)
            df[f"{col}_max_{label}"] = s.rolling(window=win, min_periods=1).max()
        df[f"{col}_diff_15s"] = (s - s.shift(3)).fillna(0.0)
        df[f"{col}_diff_30s"] = (s - s.shift(6)).fillna(0.0)

    return df


def assign_splits(manifest_ok: pd.DataFrame, seed: int = 42) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    split_map: dict[str, str] = {}
    for (_, _), grp in manifest_ok.groupby(["stack", "fault"]):
        run_ids = sorted(grp["run_id"].tolist())
        rng.shuffle(run_ids)
        n = len(run_ids)
        n_test = max(1, round(n * 0.2))
        n_val = max(1, round(n * 0.2))
        n_train = n - n_val - n_test
        for rid in run_ids[:n_train]:
            split_map[rid] = "train"
        for rid in run_ids[n_train : n_train + n_val]:
            split_map[rid] = "val"
        for rid in run_ids[n_train + n_val :]:
            split_map[rid] = "test"
    return split_map


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean, label, and featurize experiment runs.")
    parser.add_argument("--horizon_sec", type=int, default=60, help="Pre-failure positive label horizon (seconds).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for grouped train/val/test split.")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST_PATH)
    manifest_ok = manifest[manifest["status"] == "OK"].copy().reset_index(drop=True)
    split_map = assign_splits(manifest_ok, seed=args.seed)

    frames = []
    for _, row in manifest_ok.iterrows():
        run_df = load_and_clean_run(row, horizon_sec=args.horizon_sec)
        run_df["split"] = split_map[row["run_id"]]
        frames.append(run_df)

    full_df = pd.concat(frames, ignore_index=True)

    # One-hot encode stack
    for st in ["node", "php", "python"]:
        full_df[f"stack_{st}"] = (full_df["stack"] == st).astype(int)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name in ["train", "val", "test"]:
        sub = full_df[full_df["split"] == split_name].reset_index(drop=True)
        sub.to_parquet(OUT_DIR / f"{split_name}.parquet", index=False)

    full_df.to_parquet(OUT_DIR / "dataset_all.parquet", index=False)

    non_feature_cols = {
        "timestamp_utc",
        "timestamp_dt",
        "run_id",
        "stack",
        "fault_label",
        "y_binary",
        "y_fault_class",
        "time_to_failure_sec",
        "split",
    }
    feature_cols = [c for c in full_df.columns if c not in non_feature_cols]

    summary = {
        "ok_runs": int(len(manifest_ok)),
        "excluded_check_runs": int((manifest["status"] != "OK").sum()),
        "horizon_sec": args.horizon_sec,
        "total_rows": int(len(full_df)),
        "num_features": len(feature_cols),
        "feature_cols": feature_cols,
        "splits": {
            s: {
                "runs": int(full_df[full_df["split"] == s]["run_id"].nunique()),
                "rows": int((full_df["split"] == s).sum()),
                "pos_rows": int(full_df[full_df["split"] == s]["y_binary"].sum()),
            }
            for s in ["train", "val", "test"]
        },
        "fault_class_counts": full_df["y_fault_class"].value_counts().to_dict(),
    }
    (OUT_DIR / "feature_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared dataset: {summary['total_rows']} rows, {summary['num_features']} features across {summary['ok_runs']} OK runs (excluded {summary['excluded_check_runs']} CHECK runs).")
    for s, info in summary["splits"].items():
        pos_pct = 100.0 * info["pos_rows"] / max(1, info["rows"])
        print(f"  {s:5s}: {info['runs']:2d} runs | {info['rows']:4d} rows | {info['pos_rows']:4d} positives ({pos_pct:.1f}%)")
    print("Fault class counts:", summary["fault_class_counts"])
    print(f"Saved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
