#!/usr/bin/env python3
"""Run a single fault-injection (or normal) experiment against one app stack."""

import argparse
import json
import math
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def fmt_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=check,
    )


def http_request(url: str, method: str = "GET", timeout: float = 3.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def wait_for_health(host_url: str, timeout_sec: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err = None
    while time.monotonic() < deadline:
        try:
            code, _ = http_request(f"{host_url}/health", timeout=2.0)
            if code == 200:
                return
            last_err = f"HTTP {code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {host_url}/health ({last_err})")


def inspect_container(container: str) -> dict:
    proc = run_cmd(["docker", "inspect", container])
    data = json.loads(proc.stdout)
    return data[0]


def get_container_limits(inspect_data: dict) -> tuple[str, float]:
    hc = inspect_data.get("HostConfig", {})
    mem_bytes = hc.get("Memory", 0)
    nano_cpus = hc.get("NanoCpus", 0)
    mem_str = f"{mem_bytes // (1024 * 1024)}m" if mem_bytes else "unlimited"
    cpus = round(nano_cpus / 1e9, 3) if nano_cpus else 0.0
    return mem_str, cpus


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


def read_recent_work_logs(container: str, since_dt: datetime) -> list[dict]:
    since_str = since_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    proc = run_cmd(["docker", "logs", "--since", since_str, container], check=False)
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
        if obj.get("route") == "/work":
            entries.append(obj)
    return entries


def pick_fault_params(fault: str, rng: random.Random, cfg: dict) -> dict:
    ranges = cfg["fault_ranges"]
    if fault == "memory_leak":
        r = ranges["memory_leak"]
        return {"mb_per_sec": round(rng.uniform(r["mb_per_sec_min"], r["mb_per_sec_max"]), 2)}
    if fault == "cpu_loop":
        r = ranges["cpu_loop"]
        return {
            "intensity": round(rng.uniform(r["intensity_min"], r["intensity_max"]), 2),
            "ramp_sec": rng.randint(int(r["ramp_sec_min"]), int(r["ramp_sec_max"])),
        }
    if fault == "error_spike":
        r = ranges["error_spike"]
        return {
            "rate": round(rng.uniform(r["rate_min"], r["rate_max"]), 2),
            "ramp_sec": rng.randint(int(r["ramp_sec_min"]), int(r["ramp_sec_max"])),
        }
    return {}


def trigger_fault(host_url: str, fault: str, params: dict) -> None:
    endpoint_map = {
        "memory_leak": "/fault/memory-leak",
        "cpu_loop": "/fault/cpu-loop",
        "error_spike": "/fault/error-spike",
    }
    qs = urllib.parse.urlencode(params)
    url = f"{host_url}{endpoint_map[fault]}?{qs}"
    code, body = http_request(url, method="POST", timeout=5.0)
    if code != 200:
        raise RuntimeError(f"Failed to trigger fault {url}: HTTP {code} {body}")


def stop_fault_quietly(host_url: str) -> None:
    try:
        http_request(f"{host_url}/fault/stop", method="POST", timeout=3.0)
    except Exception:
        pass


def restore_container(container: str, host_url: str) -> None:
    print(f"[cleanup] Restoring {container} to a healthy state...")
    run_cmd(["docker", "restart", container], check=False)
    wait_for_health(host_url, timeout_sec=30.0)
    stop_fault_quietly(host_url)
    print(f"[cleanup] {container} is healthy.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one fault-injection experiment.")
    parser.add_argument("--stack", required=True, choices=["node", "python", "php"])
    parser.add_argument("--fault", required=True, choices=["memory_leak", "cpu_loop", "error_spike", "normal"])
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--duration_sec", type=int, default=600)
    parser.add_argument("--fault_start_sec", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.fault != "normal" and args.fault_start_sec >= args.duration_sec:
        print("Error: --fault_start_sec must be less than --duration_sec", file=sys.stderr)
        return 2

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    stack_cfg = cfg["stacks"][args.stack]
    container = stack_cfg["container"]
    host_url = stack_cfg["host_url"]
    internal_url = stack_cfg["internal_url"]
    thresholds = cfg["failure_thresholds"]

    run_dir = PROJECT_ROOT / "data" / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reset target app container to a fresh, healthy state
    print(f"[1/6] Resetting {container}...")
    run_cmd(["docker", "restart", container])
    wait_for_health(host_url, timeout_sec=30.0)
    stop_fault_quietly(host_url)

    init_inspect = inspect_container(container)
    initial_restart_count = init_inspect.get("RestartCount", 0)
    mem_limit, cpus = get_container_limits(init_inspect)
    print(f"      {container} healthy (mem_limit={mem_limit}, cpus={cpus}, restarts={initial_restart_count})")

    # Pick fault parameters deterministically from seed
    rng = random.Random(args.seed)
    fault_params = pick_fault_params(args.fault, rng, cfg) if args.fault != "normal" else {}

    # 2. Start Locust traffic targeting ONLY this app
    locust_container = f"locust-exp-{args.run_id}"
    run_cmd(["docker", "rm", "-f", locust_container], check=False)
    locust_users = str(cfg["locust"]["users"])
    locust_spawn_rate = str(cfg["locust"]["spawn_rate"])

    print(f"[2/6] Starting Locust ({locust_container}) -> {args.stack} ({locust_users} users, {args.duration_sec}s)...")
    run_cmd([
        "docker", "compose", "run", "-d",
        "--name", locust_container,
        "-e", f"TARGET_STACK={args.stack}",
        "locust",
        "--headless",
        "--locustfile=/mnt/locust/locustfile.py",
        f"--host={internal_url}",
        f"--users={locust_users}",
        f"--spawn-rate={locust_spawn_rate}",
        f"--run-time={args.duration_sec}s",
        f"--csv=/mnt/results/{args.run_id}",
        "--csv-full-history",
    ])

    # 3. Record run start UTC
    run_start_dt = utc_now()
    run_start_mono = time.monotonic()
    fault_start_dt: datetime | None = None
    failure_time_dt: datetime | None = None
    fault_triggered = False

    cpu_p95_streak = 0
    health_fail_streak = 0

    print(f"[3/6] Run started at {fmt_utc(run_start_dt)} (fault={args.fault}, seed={args.seed}, params={fault_params})")

    try:
        while True:
            elapsed = time.monotonic() - run_start_mono
            if elapsed >= args.duration_sec:
                break

            # 4. Trigger fault at fault_start_sec
            if args.fault != "normal" and not fault_triggered and elapsed >= args.fault_start_sec:
                fault_start_dt = utc_now()
                print(f"[4/6] Triggering {args.fault} at t={elapsed:.1f}s ({fmt_utc(fault_start_dt)}) params={fault_params}")
                trigger_fault(host_url, args.fault, fault_params)
                fault_triggered = True

            # 5. Failure detection (only after fault starts, for fault runs)
            if args.fault != "normal" and fault_triggered and failure_time_dt is None:
                now_dt = utc_now()

                if args.fault == "memory_leak":
                    info = inspect_container(container)
                    state = info.get("State", {})
                    oom = bool(state.get("OOMKilled", False))
                    running = bool(state.get("Running", True))
                    restarts = int(info.get("RestartCount", 0))
                    if oom or (not running) or (restarts > initial_restart_count):
                        failure_time_dt = now_dt
                        print(
                            f"[5/6] FAILURE detected (memory_leak) at t={elapsed:.1f}s "
                            f"({fmt_utc(failure_time_dt)}): OOMKilled={oom}, Running={running}, Restarts={restarts}"
                        )

                elif args.fault == "cpu_loop":
                    # Check /health responsiveness
                    health_ok = False
                    try:
                        code, _ = http_request(f"{host_url}/health", timeout=thresholds["health_timeout_sec"])
                        health_ok = (code == 200)
                    except Exception:
                        health_ok = False

                    if not health_ok:
                        health_fail_streak += 1
                    else:
                        health_fail_streak = 0

                    # Check /work p95 latency over recent 10s window
                    window_logs = read_recent_work_logs(container, now_dt - timedelta(seconds=10))
                    latencies = [float(x["latency_ms"]) for x in window_logs if "latency_ms" in x]
                    p95 = percentile(latencies, 95)
                    if p95 is not None and p95 > thresholds["cpu_p95_latency_ms"]:
                        cpu_p95_streak += 1
                    else:
                        cpu_p95_streak = 0

                    if cpu_p95_streak >= thresholds["cpu_p95_consecutive_sec"]:
                        failure_time_dt = now_dt
                        print(
                            f"[5/6] FAILURE detected (cpu_loop p95>{thresholds['cpu_p95_latency_ms']}ms "
                            f"for {cpu_p95_streak}s, latest p95={p95:.1f}ms) at t={elapsed:.1f}s ({fmt_utc(failure_time_dt)})"
                        )
                    elif health_fail_streak >= thresholds["health_fail_consecutive_sec"]:
                        failure_time_dt = now_dt
                        print(
                            f"[5/6] FAILURE detected (cpu_loop /health unresponsive for {health_fail_streak}s) "
                            f"at t={elapsed:.1f}s ({fmt_utc(failure_time_dt)})"
                        )

                elif args.fault == "error_spike":
                    win_sec = thresholds["error_window_sec"]
                    window_logs = read_recent_work_logs(container, now_dt - timedelta(seconds=win_sec))
                    total = len(window_logs)
                    if total >= thresholds["error_min_requests"]:
                        err_5xx = sum(1 for x in window_logs if int(x.get("status_code", 0)) >= 500)
                        rate = err_5xx / total
                        if rate > thresholds["error_rate_threshold"]:
                            failure_time_dt = now_dt
                            print(
                                f"[5/6] FAILURE detected (error_spike 5xx rate={rate:.2%}, {err_5xx}/{total} in {win_sec}s) "
                                f"at t={elapsed:.1f}s ({fmt_utc(failure_time_dt)})"
                            )

            # Sleep until the next 1-second tick
            next_tick = run_start_mono + math.floor(elapsed) + 1.0
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(min(sleep_for, max(0.0, args.duration_sec - (time.monotonic() - run_start_mono))))

    finally:
        end_dt = utc_now()
        print(f"[6/6] Run finished at {fmt_utc(end_dt)}. Stopping Locust and fault...")
        run_cmd(["docker", "rm", "-f", locust_container], check=False)
        stop_fault_quietly(host_url)

    meta = {
        "run_id": args.run_id,
        "stack": args.stack,
        "container_name": container,
        "fault": args.fault,
        "seed": args.seed,
        "duration_sec": args.duration_sec,
        "fault_start_sec": args.fault_start_sec if args.fault != "normal" else None,
        "fault_params": fault_params,
        "run_start_utc": fmt_utc(run_start_dt),
        "fault_start_utc": fmt_utc(fault_start_dt),
        "failure_time_utc": fmt_utc(failure_time_dt),
        "mem_limit": mem_limit,
        "cpus": cpus,
        "end_utc": fmt_utc(end_dt),
    }

    meta_path = run_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metadata to {meta_path}")
    if args.fault != "normal" and failure_time_dt is None:
        print(f"WARNING: No failure was detected for fault={args.fault} within {args.duration_sec}s.")

    # Restore target app container to a healthy state for the next run
    restore_container(container, host_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
