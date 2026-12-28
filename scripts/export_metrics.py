#!/usr/bin/env python3
"""Export 5-second resolution Prometheus + HTTP log metrics for a completed run."""

import argparse
import csv
import json
import math
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

CSV_COLUMNS = [
    "timestamp_utc",
    "run_id",
    "stack",
    "fault_label",
    "cpu_usage_rate",
    "cpu_throttled_rate",
    "memory_working_set_bytes",
    "memory_limit_bytes",
    "memory_to_limit_ratio",
    "network_rx_bytes_rate",
    "network_tx_bytes_rate",
    "disk_io_bytes_rate",
    "container_restart_count",
    "http_request_count",
    "http_error_rate",
    "p95_latency_ms",
    "container_running",
]


def parse_utc(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def fmt_utc_epoch(epoch_sec: int) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def prom_query_range(prom_url: str, query: str, start_ts: int, end_ts: int, step_sec: int = 5) -> dict[int, float]:
    params = urllib.parse.urlencode({
        "query": query,
        "start": str(start_ts),
        "end": str(end_ts),
        "step": f"{step_sec}s",
    })
    url = f"{prom_url.rstrip('/')}/api/v1/query_range?{params}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed for '{query}': {payload}")

    results = payload.get("data", {}).get("result", [])
    series: dict[int, float] = {}
    if not results:
        return series

    # If multiple series exist (e.g. old container id briefly overlapping), prefer latest value per ts
    for item in results:
        for ts_raw, val_raw in item.get("values", []):
            ts_int = int(round(float(ts_raw)))
            try:
                val = float(val_raw)
                if math.isnan(val) or math.isinf(val):
                    continue
                series[ts_int] = val
            except (ValueError, TypeError):
                continue
    return series


def fetch_http_logs(container: str, since_dt: datetime, until_dt: datetime) -> list[dict]:
    since_str = (since_dt - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    until_str = (until_dt + timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    proc = subprocess.run(
        ["docker", "logs", "--since", since_str, "--until", until_str, container],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    entries = []
    for line in combined.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        route = obj.get("route")
        ts_str = obj.get("timestamp")
        if route not in ("/work", "/health") or not ts_str:
            continue
        try:
            obj["_epoch"] = parse_utc(ts_str).timestamp()
            entries.append(obj)
        except Exception:
            continue
    return entries


def fmt_num(val: float | None, decimals: int = 6) -> str:
    if val is None:
        return ""
    if decimals == 0:
        return str(int(round(val)))
    return f"{val:.{decimals}f}".rstrip("0").rstrip(".")


def export_run(run_id: str) -> Path:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prom_url = cfg["prometheus_url"]

    run_dir = PROJECT_ROOT / "data" / "runs" / run_id
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stack = meta["stack"]
    container = meta.get("container_name") or cfg["stacks"][stack]["container"]
    fault_label = meta["fault"]

    start_dt = parse_utc(meta["run_start_utc"])
    end_dt = parse_utc(meta["end_utc"])
    step = 5

    start_ts = int(math.ceil(start_dt.timestamp() / step) * step)
    end_ts = int(math.floor(end_dt.timestamp() / step) * step)
    if end_ts < start_ts:
        end_ts = start_ts

    grid = list(range(start_ts, end_ts + 1, step))

    # Query Prometheus at 5s step
    q_cpu = f'sum(rate(container_cpu_usage_seconds_total{{name="{container}"}}[15s]))'
    q_throt = f'sum(rate(container_cpu_cfs_throttled_seconds_total{{name="{container}"}}[15s]))'
    q_mem = f'max(container_memory_working_set_bytes{{name="{container}"}})'
    q_mem_lim = f'max(container_spec_memory_limit_bytes{{name="{container}"}})'
    q_net_rx = f'sum(rate(container_network_receive_bytes_total{{name="{container}"}}[15s]))'
    q_net_tx = f'sum(rate(container_network_transmit_bytes_total{{name="{container}"}}[15s]))'
    q_disk_blk = f'sum(rate(container_blkio_device_usage_total{{name="{container}",operation=~"Read|Write"}}[15s]))'
    q_disk_r = f'sum(rate(container_fs_reads_bytes_total{{name="{container}"}}[15s]))'
    q_disk_w = f'sum(rate(container_fs_writes_bytes_total{{name="{container}"}}[15s]))'
    q_start = f'max(container_start_time_seconds{{name="{container}"}})'
    q_seen = f'max(container_last_seen{{name="{container}"}})'

    s_cpu = prom_query_range(prom_url, q_cpu, start_ts, end_ts, step)
    s_throt = prom_query_range(prom_url, q_throt, start_ts, end_ts, step)
    s_mem = prom_query_range(prom_url, q_mem, start_ts, end_ts, step)
    s_mem_lim = prom_query_range(prom_url, q_mem_lim, start_ts, end_ts, step)
    s_net_rx = prom_query_range(prom_url, q_net_rx, start_ts, end_ts, step)
    s_net_tx = prom_query_range(prom_url, q_net_tx, start_ts, end_ts, step)
    s_disk_blk = prom_query_range(prom_url, q_disk_blk, start_ts, end_ts, step)
    s_disk_r = prom_query_range(prom_url, q_disk_r, start_ts, end_ts, step)
    s_disk_w = prom_query_range(prom_url, q_disk_w, start_ts, end_ts, step)
    s_start = prom_query_range(prom_url, q_start, start_ts, end_ts, step)
    s_seen = prom_query_range(prom_url, q_seen, start_ts, end_ts, step)

    # Fetch and bucket HTTP logs into (t - 5, t]
    logs = fetch_http_logs(container, start_dt, end_dt)
    buckets: dict[int, list[dict]] = {t: [] for t in grid}
    for entry in logs:
        ep = entry["_epoch"]
        bucket_t = int(math.ceil(ep / step) * step)
        if bucket_t in buckets:
            buckets[bucket_t].append(entry)

    # Track container restarts from changes in container_start_time_seconds
    restart_count = 0
    last_start_time: float | None = None

    rows: list[dict[str, str]] = []
    for t in grid:
        seen = s_seen.get(t)
        running = 1 if (seen is not None and (t - seen) <= 15.0) else 0

        st_val = s_start.get(t)
        if st_val is not None:
            if last_start_time is None:
                last_start_time = st_val
            elif abs(st_val - last_start_time) > 1.0:
                restart_count += 1
                last_start_time = st_val

        # If container is not running, do not carry stale Prometheus gauges forward
        cpu_val = s_cpu.get(t) if running else None
        throt_val = s_throt.get(t) if running else None
        mem_val = s_mem.get(t) if running else None
        mem_lim_val = s_mem_lim.get(t) if running else None
        mem_ratio = (mem_val / mem_lim_val) if (mem_val is not None and mem_lim_val and mem_lim_val > 0) else None
        net_rx_val = s_net_rx.get(t) if running else None
        net_tx_val = s_net_tx.get(t) if running else None

        db = s_disk_blk.get(t) if running else None
        dr = s_disk_r.get(t) if running else None
        dw = s_disk_w.get(t) if running else None
        if db is not None:
            disk_val = db
        elif dr is not None or dw is not None:
            disk_val = (dr or 0.0) + (dw or 0.0)
        else:
            disk_val = None

        b_logs = buckets[t]
        req_count = len(b_logs)
        if req_count > 0:
            err_5xx = sum(1 for x in b_logs if int(x.get("status_code", 0)) >= 500)
            err_rate: float | None = err_5xx / req_count
            work_lats = [float(x["latency_ms"]) for x in b_logs if x.get("route") == "/work" and "latency_ms" in x]
            all_lats = [float(x["latency_ms"]) for x in b_logs if "latency_ms" in x]
            p95_val = percentile(work_lats if work_lats else all_lats, 95)
        else:
            err_rate = None
            p95_val = None

        rows.append({
            "timestamp_utc": fmt_utc_epoch(t),
            "run_id": run_id,
            "stack": stack,
            "fault_label": fault_label,
            "cpu_usage_rate": fmt_num(cpu_val, 6),
            "cpu_throttled_rate": fmt_num(throt_val, 6),
            "memory_working_set_bytes": fmt_num(mem_val, 0),
            "memory_limit_bytes": fmt_num(mem_lim_val, 0),
            "memory_to_limit_ratio": fmt_num(mem_ratio, 6),
            "network_rx_bytes_rate": fmt_num(net_rx_val, 2),
            "network_tx_bytes_rate": fmt_num(net_tx_val, 2),
            "disk_io_bytes_rate": fmt_num(disk_val, 2),
            "container_restart_count": str(restart_count),
            "http_request_count": str(req_count),
            "http_error_rate": fmt_num(err_rate, 6),
            "p95_latency_ms": fmt_num(p95_val, 2),
            "container_running": str(running),
        })

    out_path = run_dir / "metrics.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # Print per-run quality report
    timestamps = [r["timestamp_utc"] for r in rows]
    dup_count = len(timestamps) - len(set(timestamps))
    missing_per_col = {
        col: sum(1 for r in rows if r[col] == "")
        for col in CSV_COLUMNS
    }
    total_missing = sum(missing_per_col.values())
    non_zero_missing = {k: v for k, v in missing_per_col.items() if v > 0}

    # Verify memory_to_limit_ratio consistency for every row
    ratio_mismatches = 0
    for idx, r in enumerate(rows, start=1):
        m_s = r["memory_working_set_bytes"]
        lim_s = r["memory_limit_bytes"]
        rat_s = r["memory_to_limit_ratio"]
        if m_s != "" and lim_s != "" and float(lim_s) > 0:
            expected = float(m_s) / float(lim_s)
            if rat_s == "" or abs(float(rat_s) - expected) > 1e-5:
                ratio_mismatches += 1
                print(
                    f"  WARNING: Row {idx} ({r['timestamp_utc']}) memory_to_limit_ratio={rat_s} "
                    f"differs from recomputed {expected:.6f}"
                )

    print(f"Exported {out_path}")
    print(f"  Rows: {len(rows)}")
    print(f"  Duplicate timestamps: {dup_count}")
    print(f"  Total missing cells: {total_missing}")
    print(f"  Memory ratio mismatches: {ratio_mismatches}")
    if non_zero_missing:
        print(f"  Missing by column: {non_zero_missing}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export 5s metrics CSV for a completed run.")
    parser.add_argument("--run_id", required=True)
    args = parser.parse_args()
    export_run(args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
