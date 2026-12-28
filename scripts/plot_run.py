#!/usr/bin/env python3
"""Plot memory working set and p95 latency for a completed run."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_utc(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def plot_run(run_id: str) -> Path:
    run_dir = PROJECT_ROOT / "data" / "runs" / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    csv_path = run_dir / "metrics.csv"

    run_start = parse_utc(meta["run_start_utc"])
    fault_start_s = None
    if meta.get("fault_start_utc"):
        fault_start_s = (parse_utc(meta["fault_start_utc"]) - run_start).total_seconds()
    failure_s = None
    if meta.get("failure_time_utc"):
        failure_s = (parse_utc(meta["failure_time_utc"]) - run_start).total_seconds()

    times: list[float] = []
    mem_mib: list[float | None] = []
    p95_ms: list[float | None] = []

    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t_s = (parse_utc(row["timestamp_utc"]) - run_start).total_seconds()
            times.append(t_s)
            m = row["memory_working_set_bytes"]
            mem_mib.append(float(m) / (1024 * 1024) if m != "" else None)
            p = row["p95_latency_ms"]
            p95_ms.append(float(p) if p != "" else None)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    title = f"{run_id} | stack={meta['stack']} | fault={meta['fault']} | params={meta.get('fault_params', {})}"
    fig.suptitle(title, fontsize=11)

    ax1.plot(times, mem_mib, color="#1f77b4", marker="o", markersize=2.5, label="Memory Working Set (MiB)")
    ax1.set_ylabel("Memory (MiB)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(times, p95_ms, color="#2ca02c", marker="o", markersize=2.5, label="p95 Latency (ms)")
    ax2.set_ylabel("p95 Latency (ms)")
    ax2.set_xlabel("Elapsed Time (s)")
    ax2.grid(True, alpha=0.3)

    for ax in (ax1, ax2):
        if fault_start_s is not None:
            ax.axvline(fault_start_s, color="#ff7f0e", linestyle="--", linewidth=1.5, label="fault_start")
        if failure_s is not None:
            ax.axvline(failure_s, color="#d62728", linestyle="--", linewidth=1.5, label="failure_time")
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_path = run_dir / "plot.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot to {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot memory and p95 latency for a run.")
    parser.add_argument("--run_id", required=True)
    args = parser.parse_args()
    plot_run(args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
