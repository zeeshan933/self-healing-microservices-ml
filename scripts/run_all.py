#!/usr/bin/env python3
"""Run all fault-injection and normal experiments sequentially."""

import argparse
import csv
import json
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPTS_DIR / "config.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
LOG_PATH = PROJECT_ROOT / "logs" / "run_all.log"

STACK_FAULTS = {
    "python": ["memory_leak", "cpu_loop", "error_spike", "normal"],
    "node": ["memory_leak", "error_spike", "normal"],
    "php": ["memory_leak", "cpu_loop", "error_spike", "normal"],
}
MANIFEST_COLUMNS = [
    "run_id",
    "stack",
    "fault",
    "seed",
    "fault_start_utc",
    "failure_time_utc",
    "lead_time_sec",
    "rows",
    "status",
]

BATCH_SHUFFLE_SEED = 42
FAULT_START_SEED = 2026
BASE_RUN_SEED = 1000
PAUSE_SEC = 60
DRY_RUN_PAUSE_SEC = 10


def log_msg(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_utc(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def wait_for_health(host_url: str, timeout_sec: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err = None
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(f"{host_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {host_url}/health ({last_err})")


def ensure_clean_container(stack_cfg: dict) -> None:
    container = stack_cfg["container"]
    host_url = stack_cfg["host_url"]
    subprocess.run(
        ["docker", "restart", container],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    wait_for_health(host_url, timeout_sec=30.0)


def count_csv_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        return sum(1 for _ in reader)


def update_manifest(row: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("run_id") != row["run_id"]:
                    existing.append(r)

    existing.append({col: str(row.get(col, "")) for col in MANIFEST_COLUMNS})
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)


def run_step(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        for line in proc.stdout.strip().splitlines():
            log_msg(f"  | {line}")
    if proc.stderr:
        for line in proc.stderr.strip().splitlines():
            log_msg(f"  ! {line}")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


def execute_single_run(item: dict, duration_sec: int) -> dict:
    run_id = item["run_id"]
    stack = item["stack"]
    fault = item["fault"]
    seed = item["seed"]
    fault_start_sec = item["fault_start_sec"]

    cmd_exp = [
        sys.executable,
        str(SCRIPTS_DIR / "run_experiment.py"),
        "--stack", stack,
        "--fault", fault,
        "--run_id", run_id,
        "--duration_sec", str(duration_sec),
        "--fault_start_sec", str(fault_start_sec),
        "--seed", str(seed),
    ]
    run_step(cmd_exp)
    run_step([sys.executable, str(SCRIPTS_DIR / "export_metrics.py"), "--run_id", run_id])
    run_step([sys.executable, str(SCRIPTS_DIR / "plot_run.py"), "--run_id", run_id])

    run_dir = PROJECT_ROOT / "data" / "runs" / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    rows = count_csv_rows(run_dir / "metrics.csv")

    fault_start_utc = meta.get("fault_start_utc") or ""
    failure_time_utc = meta.get("failure_time_utc") or ""

    lead_time_sec: float | None = None
    if fault_start_utc and failure_time_utc:
        lead_time_sec = round(
            (parse_utc(failure_time_utc) - parse_utc(fault_start_utc)).total_seconds(), 2
        )

    if fault == "normal":
        status = "CHECK" if failure_time_utc else "OK"
    else:
        if not failure_time_utc or lead_time_sec is None or lead_time_sec < 40:
            status = "CHECK"
        else:
            status = "OK"

    return {
        "run_id": run_id,
        "stack": stack,
        "fault": fault,
        "seed": seed,
        "fault_start_utc": fault_start_utc,
        "failure_time_utc": failure_time_utc,
        "lead_time_sec": "" if lead_time_sec is None else lead_time_sec,
        "rows": rows,
        "status": status,
    }


def build_plan(
    runs_per_condition: int,
    fault_start_override: int | None,
    excludes: set[str],
) -> list[dict]:
    fault_rng = random.Random(FAULT_START_SEED)
    plan: list[dict] = []
    seed_counter = BASE_RUN_SEED

    for stack, faults in STACK_FAULTS.items():
        for fault in faults:
            if f"{stack}_{fault}" in excludes:
                continue
            for idx in range(1, runs_per_condition + 1):
                seed_counter += 1
                fault_start_sec = (
                    fault_start_override
                    if fault_start_override is not None
                    else fault_rng.randint(180, 300)
                )
                plan.append({
                    "run_id": f"{stack}_{fault}_{idx:02d}",
                    "stack": stack,
                    "fault": fault,
                    "seed": seed_counter,
                    "fault_start_sec": fault_start_sec,
                })

    shuffle_rng = random.Random(BATCH_SHUFFLE_SEED)
    shuffle_rng.shuffle(plan)
    return plan


def print_plan(plan: list[dict]) -> None:
    counts: dict[tuple[str, str], int] = {}
    for item in plan:
        key = (item["stack"], item["fault"])
        counts[key] = counts.get(key, 0) + 1
    print("Planned runs per stack and fault:")
    for (stack, fault), count in sorted(counts.items()):
        print(f"  {stack:8s} {fault:12s}: {count}")
    print(f"Total planned runs: {len(plan)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all experiments sequentially.")
    parser.add_argument("--runs_per_condition", type=int, default=7)
    parser.add_argument("--duration_sec", type=int, default=600)
    parser.add_argument("--fault_start_sec", type=int, default=None)
    parser.add_argument("--max_runs", type=int, default=None)
    parser.add_argument("--exclude", action="append", default=[], help="Condition to exclude, e.g. php_cpu_loop.")
    parser.add_argument("--print_plan", action="store_true", help="Print planned counts per stack and fault and exit.")
    parser.add_argument("--dry_run", action="store_true", help="Short dry-run mode (10s inter-run pause).")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    excludes = set(args.exclude)
    plan = build_plan(args.runs_per_condition, args.fault_start_sec, excludes)

    if args.print_plan:
        print_plan(plan)
        return 0

    stacks = sorted({item["stack"] for item in plan})
    pause_sec = DRY_RUN_PAUSE_SEC if args.dry_run else PAUSE_SEC

    log_msg(
        f"Starting run_all (stacks={stacks}, total_planned={len(plan)}, "
        f"duration_sec={args.duration_sec}, pause_sec={pause_sec}, "
        f"max_runs={args.max_runs}, dry_run={args.dry_run})"
    )

    executed = 0
    for idx, item in enumerate(plan, start=1):
        if args.max_runs is not None and executed >= args.max_runs:
            log_msg(f"Reached --max_runs={args.max_runs}; stopping.")
            break

        run_id = item["run_id"]
        run_dir = PROJECT_ROOT / "data" / "runs" / run_id
        if (run_dir / "meta.json").exists() and (run_dir / "metrics.csv").exists():
            log_msg(f"[{idx}/{len(plan)}] Skipping completed run {run_id}")
            continue

        if executed > 0:
            log_msg(f"Pausing {pause_sec}s before next run...")
            time.sleep(pause_sec)

        stack_cfg = cfg["stacks"][item["stack"]]
        log_msg(
            f"[{idx}/{len(plan)}] Preparing {run_id} "
            f"(stack={item['stack']}, fault={item['fault']}, seed={item['seed']}, "
            f"fault_start_sec={item['fault_start_sec']})"
        )

        manifest_row: dict | None = None
        for attempt in (1, 2):
            try:
                log_msg(f"Restarting {stack_cfg['container']} to a clean state (attempt {attempt}/2)...")
                ensure_clean_container(stack_cfg)
                manifest_row = execute_single_run(item, args.duration_sec)
                log_msg(
                    f"Completed {run_id}: status={manifest_row['status']}, "
                    f"rows={manifest_row['rows']}, lead_time_sec={manifest_row['lead_time_sec']}"
                )
                break
            except Exception as exc:
                log_msg(f"ERROR on {run_id} (attempt {attempt}/2): {exc}")
                if attempt == 2:
                    log_msg(f"FAILED {run_id} after retry; continuing batch.")
                    manifest_row = {
                        "run_id": run_id,
                        "stack": item["stack"],
                        "fault": item["fault"],
                        "seed": item["seed"],
                        "fault_start_utc": "",
                        "failure_time_utc": "",
                        "lead_time_sec": "",
                        "rows": count_csv_rows(run_dir / "metrics.csv"),
                        "status": "FAILED",
                    }

        if manifest_row is not None:
            update_manifest(manifest_row)
        executed += 1

    log_msg(f"Batch finished. Executed {executed} run(s). Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
