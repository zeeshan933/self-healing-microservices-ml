#!/usr/bin/env python3
"""Validate manifest.csv and all data/runs/*/metrics.csv files."""

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"


def main() -> int:
    print("=== Dataset Validation ===")

    manifest_rows: list[dict] = []
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
            manifest_rows = list(csv.DictReader(f))
    else:
        print(f"Warning: {MANIFEST_PATH} not found.")

    print(f"\nManifest runs: {len(manifest_rows)}")

    # Runs per stack and fault
    stack_fault_counts: Counter[tuple[str, str]] = Counter()
    flagged_runs: list[tuple[str, str, str, str]] = []
    lead_times_by_fault: dict[str, list[float]] = defaultdict(list)

    for row in manifest_rows:
        stack = row.get("stack", "")
        fault = row.get("fault", "")
        status = row.get("status", "")
        run_id = row.get("run_id", "")
        lead_str = (row.get("lead_time_sec") or "").strip()

        stack_fault_counts[(stack, fault)] += 1
        if status in ("CHECK", "FAILED"):
            flagged_runs.append((run_id, stack, fault, status))

        if lead_str:
            try:
                lead_times_by_fault[fault].append(float(lead_str))
            except ValueError:
                pass

    print("\nRuns per stack and fault:")
    if stack_fault_counts:
        for (stack, fault), count in sorted(stack_fault_counts.items()):
            print(f"  {stack:8s} {fault:12s}: {count}")
    else:
        print("  (none)")

    print("\nRuns marked CHECK or FAILED:")
    if flagged_runs:
        for run_id, stack, fault, status in flagged_runs:
            print(f"  {run_id} ({stack}/{fault}): {status}")
    else:
        print("  (none)")

    print("\nLead time (sec) per fault type (min / median / max):")
    if lead_times_by_fault:
        for fault in sorted(lead_times_by_fault):
            vals = lead_times_by_fault[fault]
            print(
                f"  {fault:12s}: min={min(vals):.2f}, "
                f"median={statistics.median(vals):.2f}, max={max(vals):.2f} (n={len(vals)})"
            )
    else:
        print("  (none)")

    # Scan all data/runs/*/metrics.csv
    csv_files = sorted(RUNS_DIR.glob("*/metrics.csv")) if RUNS_DIR.exists() else []
    total_rows = 0
    missing_by_col: Counter[str] = Counter()
    all_columns: list[str] = []
    duplicate_timestamps = 0

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and not all_columns:
                all_columns = list(reader.fieldnames)
            seen_ts: set[str] = set()
            for row in reader:
                total_rows += 1
                ts = row.get("timestamp_utc", "")
                if ts in seen_ts:
                    duplicate_timestamps += 1
                else:
                    seen_ts.add(ts)
                for col, val in row.items():
                    if val is None or val == "":
                        missing_by_col[col] += 1

    print(f"\nMetrics CSV files scanned: {len(csv_files)}")
    print(f"Total rows: {total_rows}")
    print(f"Duplicate timestamps: {duplicate_timestamps}")
    print("\nMissing values per column:")
    if all_columns:
        for col in all_columns:
            print(f"  {col}: {missing_by_col.get(col, 0)}")
    else:
        print("  (no metrics.csv files found)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
