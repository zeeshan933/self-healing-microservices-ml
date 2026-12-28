"""Live closed-loop & reactive-baseline validation protocol for containerized microservices."""

import argparse
import csv
import json
import math
import pickle
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPTS_DIR / "config.json"
GUARDRAIL_CONFIG_PATH = SCRIPTS_DIR / "guardrail_config.json"
GUARDRAIL_SCRIPT = SCRIPTS_DIR / "guardrail.py"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import guardrail  # noqa: E402

LIVE_CSV_COLUMNS = [
    "stack",
    "fault",
    "guardrail",
    "detect_time_after_fault_sec",
    "restart_time_sec",
    "oom_killed",
    "outage_prevented",
    "false_restart",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def http_request(url: str, method: str = "GET", timeout: float = 3.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def wait_healthy(host_url: str, timeout_sec: float = 30.0, poll_sec: float = 0.5) -> None:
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
        time.sleep(poll_sec)
    raise RuntimeError(f"Timeout waiting for {host_url}/health ({last_err})")


def stop_fault_quietly(host_url: str) -> None:
    try:
        http_request(f"{host_url}/fault/stop", method="POST", timeout=3.0)
    except Exception:
        pass


def reset_container(container: str, host_url: str, timeout_sec: float = 30.0, poll_sec: float = 0.5) -> dict:
    subprocess.run(["docker", "restart", container], cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True)
    wait_healthy(host_url, timeout_sec=timeout_sec, poll_sec=poll_sec)
    stop_fault_quietly(host_url)
    return inspect_container(container)


def stop_locust_load(locust_name: str) -> None:
    subprocess.run(["docker", "rm", "-f", locust_name], cwd=str(PROJECT_ROOT), check=False, capture_output=True)


def start_locust_load(
    stack: str,
    internal_url: str,
    locust_name: str,
    users: int | str,
    spawn_rate: int | str,
    run_time_sec: int,
) -> None:
    stop_locust_load(locust_name)
    subprocess.run(
        [
            "docker", "compose", "run", "-d", "--name", locust_name,
            "-e", f"TARGET_STACK={stack}", "locust",
            "--headless", "--locustfile=/mnt/locust/locustfile.py",
            f"--host={internal_url}", f"--users={users}",
            f"--spawn-rate={spawn_rate}", f"--run-time={int(run_time_sec)}s",
        ],
        cwd=str(PROJECT_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def inspect_container(container: str) -> dict:
    proc = subprocess.run(
        ["docker", "inspect", container],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)[0]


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
    proc = subprocess.run(
        ["docker", "logs", "--since", since_str, container],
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
        if obj.get("route") == "/work":
            entries.append(obj)
    return entries


def pick_fault_params(fault: str, seed: int, cfg: dict) -> dict:
    if fault == "normal":
        return {}
    rng = random.Random(seed)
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
    raise ValueError(f"Unsupported fault: {fault}")


def trigger_fault(host_url: str, fault: str, params: dict) -> None:
    ep = {
        "memory_leak": "/fault/memory-leak",
        "cpu_loop": "/fault/cpu-loop",
        "error_spike": "/fault/error-spike",
    }[fault]
    qs = urllib.parse.urlencode(params)
    code, body = http_request(f"{host_url}{ep}?{qs}", method="POST", timeout=5.0)
    if code != 200:
        raise RuntimeError(f"POST {host_url}{ep}?{qs} failed with HTTP {code}: {body}")


def check_reactive_failure(
    fault: str,
    container: str,
    host_url: str,
    initial_restart_count: int,
    thresholds: dict,
    state_streaks: dict[str, int],
) -> tuple[bool, bool]:
    """Return (reactive_failed, oom_killed) using config.json failure_thresholds without modifying them."""
    info = inspect_container(container)
    st = info.get("State", {})
    oom = bool(st.get("OOMKilled", False))
    running = bool(st.get("Running", True))
    restarts = int(info.get("RestartCount", 0))

    if oom or (not running) or (restarts > initial_restart_count):
        return True, oom

    if fault == "normal" or fault == "memory_leak":
        return False, oom

    now_dt = utc_now()
    if fault == "cpu_loop":
        health_ok = False
        try:
            code, _ = http_request(f"{host_url}/health", timeout=float(thresholds["health_timeout_sec"]))
            health_ok = code == 200
        except Exception:
            health_ok = False
        state_streaks["health_fail"] = 0 if health_ok else (state_streaks["health_fail"] + 1)

        win_logs = read_recent_work_logs(container, now_dt - timedelta(seconds=10))
        lats = [float(x["latency_ms"]) for x in win_logs if "latency_ms" in x]
        p95 = percentile(lats, 95)
        if p95 is not None and p95 > float(thresholds["cpu_p95_latency_ms"]):
            state_streaks["cpu_p95"] += 1
        else:
            state_streaks["cpu_p95"] = 0

        failed = (
            state_streaks["cpu_p95"] >= int(thresholds["cpu_p95_consecutive_sec"])
            or state_streaks["health_fail"] >= int(thresholds["health_fail_consecutive_sec"])
        )
        return failed, oom

    if fault == "error_spike":
        win_sec = int(thresholds["error_window_sec"])
        win_logs = read_recent_work_logs(container, now_dt - timedelta(seconds=win_sec))
        total = len(win_logs)
        if total >= int(thresholds["error_min_requests"]):
            err_5xx = sum(1 for x in win_logs if int(x.get("status_code", 0)) >= 500)
            if (err_5xx / total) > float(thresholds["error_rate_threshold"]):
                return True, oom
        return False, oom

    return False, oom


def append_result_row(out_csv: Path, row: dict) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not out_csv.exists()) or (out_csv.stat().st_size == 0)
    with out_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LIVE_CSV_COLUMNS, lineterminator="\n")
        if need_header:
            writer.writeheader()
        writer.writerow(row)


def build_full_protocol(repeats: int = 5, base_seed: int = 2026) -> list[dict]:
    """
    Build the 60-run Linux live protocol:
      - Guardrail ON:
          python: 5 memory_leak, 5 error_spike, 5 cpu_loop, 5 normal (20)
          node:   5 memory_leak, 5 error_spike, 5 normal             (15)
      - Guardrail OFF (reactive baseline, paired seeds for identical fault parameters):
          python: 5 memory_leak, 5 error_spike, 5 cpu_loop           (15)
          node:   5 memory_leak, 5 error_spike                       (10)
    """
    fault_offsets = {"memory_leak": 100, "error_spike": 200, "cpu_loop": 300, "normal": 400}
    stack_offsets = {"python": 0, "node": 1000}

    plan: list[dict] = []
    for guardrail_on in [True, False]:
        for stack, faults in [
            ("python", ["memory_leak", "error_spike", "cpu_loop", "normal"]),
            ("node", ["memory_leak", "error_spike", "normal"]),
        ]:
            for fault in faults:
                if (not guardrail_on) and fault == "normal":
                    continue
                for rep in range(1, repeats + 1):
                    seed = base_seed + stack_offsets[stack] + fault_offsets[fault] + rep
                    plan.append({
                        "stack": stack,
                        "fault": fault,
                        "guardrail_on": guardrail_on,
                        "rep": rep,
                        "seed": seed,
                    })
    return plan


def run_single_live_case(
    stack: str,
    fault: str,
    guardrail_on: bool,
    seed: int,
    rep: int,
    cfg: dict,
    g_cfg: dict,
    bin_model,
    mc_model,
    feature_cols: list[str],
    thr: float,
    warmup_ticks: int = 15,
    fault_timeout_sec: float = 210.0,
    normal_monitor_sec: float = 120.0,
) -> dict:
    stack_cfg = cfg["stacks"][stack]
    container = stack_cfg["container"]
    host_url = stack_cfg["host_url"]
    internal_url = stack_cfg["internal_url"]
    thresholds = cfg["failure_thresholds"]

    interval_sec = float(g_cfg["interval_sec"])
    history_maxlen = int(g_cfg["history_maxlen"])
    cfg_warmup_ticks = int(g_cfg.get("warmup_ticks", 14))
    min_warmup_ticks = max(cfg_warmup_ticks, int(math.ceil(75.0 / interval_sec)))
    effective_warmup_ticks = max(int(warmup_ticks), min_warmup_ticks)
    buffer_maxlen = max(history_maxlen, effective_warmup_ticks)
    consecutive_alerts = int(g_cfg["consecutive_alerts"])
    min_confirm_sec = consecutive_alerts * interval_sec
    health_timeout_sec = float(g_cfg["health_timeout_sec"])
    health_poll_sec = float(g_cfg["health_poll_sec"])
    alert_log_path = guardrail.resolve_project_path(g_cfg["alert_log_path"])
    ticks_csv_path = guardrail.resolve_project_path(g_cfg["ticks_csv_path"])

    mode_str = "on" if guardrail_on else "off"
    params = pick_fault_params(fault, seed, cfg)
    locust_name = f"locust-live-{stack}-{fault}-{mode_str}-{rep}"
    locust_users = str(cfg["locust"]["users"])
    locust_spawn = str(cfg["locust"]["spawn_rate"])
    locust_runtime = int((effective_warmup_ticks + 12) * interval_sec + max(fault_timeout_sec, normal_monitor_sec) + 60)

    print(
        f"\n=== Live Run: stack={stack} | fault={fault} | guardrail={mode_str} | rep={rep} | "
        f"warmup={effective_warmup_ticks} ticks ({effective_warmup_ticks * interval_sec:.0f}s) | params={params} ===",
        flush=True,
    )

    # 1. Reset container before each run
    init_info = reset_container(container, host_url, timeout_sec=health_timeout_sec, poll_sec=health_poll_sec)
    initial_restarts = int(init_info.get("RestartCount", 0))

    # 2. Start Locust load FIRST
    start_locust_load(
        stack=stack,
        internal_url=internal_url,
        locust_name=locust_name,
        users=locust_users,
        spawn_rate=locust_spawn,
        run_time_sec=locust_runtime,
    )

    history: deque[dict] = deque(maxlen=buffer_maxlen)
    detect_time_sec: float | None = None
    restart_sec: float | None = None
    oom_killed = False
    outage_prevented = False
    false_restart = False

    try:
        # 3. Warm-up under Locust load (>= 75s / >= warmup_ticks): collect ticks into buffer WITHOUT predicting or counting streaks
        t_pre_base = time.monotonic()
        if guardrail_on:
            for warm_idx in range(1, effective_warmup_ticks + 1):
                target_mono = t_pre_base + warm_idx * interval_sec
                rem = target_mono - time.monotonic()
                if rem > 0:
                    time.sleep(rem)
                tick = guardrail.collect_tick(container, stack, cfg["prometheus_url"])
                history.append(tick)

            # 4. Two-quiet-ticks check after >= 75s warm-up under load
            pre_streak = 0
            quiet_ticks = 0
            max_check_ticks = 12
            t_check_base = time.monotonic()

            for chk_idx in range(1, max_check_ticks + 1):
                target_mono = t_check_base + chk_idx * interval_sec
                rem = target_mono - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

                ts_utc = guardrail.utc_now_str()
                tick = guardrail.collect_tick(container, stack, cfg["prometheus_url"])
                history.append(tick)
                X = guardrail.build_feature_vector(history, stack, feature_cols)
                prob = float(bin_model.predict_proba(X)[0, 1])
                mc_pred = str(mc_model.predict(X)[0])

                if prob >= thr:
                    pre_streak += 1
                    quiet_ticks = 0
                else:
                    pre_streak = 0
                    quiet_ticks += 1

                guardrail.append_tick_csv(ticks_csv_path, ts_utc, container, prob, mc_pred, pre_streak)

                if pre_streak >= consecutive_alerts:
                    warn_msg = (
                        f"WARNING: Guardrail fired BEFORE fault start on {container} "
                        f"(stack={stack}, fault={fault}, rep={rep}, prob={prob:.3f}, streak={pre_streak}). Aborting run."
                    )
                    guardrail.log_alert(warn_msg, alert_log_path=alert_log_path)
                    return {
                        "stack": stack,
                        "fault": fault,
                        "guardrail": mode_str,
                        "detect_time_after_fault_sec": "",
                        "restart_time_sec": "",
                        "oom_killed": "no",
                        "outage_prevented": "no",
                        "false_restart": "yes",
                    }

                if quiet_ticks >= 2:
                    break
            else:
                warn_msg = (
                    f"WARNING: {container} did not achieve 2 consecutive quiet ticks before fault start "
                    f"(stack={stack}, fault={fault}, rep={rep}). Aborting run."
                )
                guardrail.log_alert(warn_msg, alert_log_path=alert_log_path)
                return {
                    "stack": stack,
                    "fault": fault,
                    "guardrail": mode_str,
                    "detect_time_after_fault_sec": "",
                    "restart_time_sec": "",
                    "oom_killed": "no",
                    "outage_prevented": "no",
                    "false_restart": "no",
                }
        else:
            time.sleep(effective_warmup_ticks * interval_sec)

        # 3. Normal run (no fault injected)
        if fault == "normal":
            t_norm_start = time.monotonic()
            norm_streak = 0
            n_norm_ticks = max(1, int(math.ceil(normal_monitor_sec / interval_sec)))
            for tick_idx in range(1, n_norm_ticks + 1):
                target_mono = t_norm_start + tick_idx * interval_sec
                rem = target_mono - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

                ts_utc = guardrail.utc_now_str()
                tick = guardrail.collect_tick(container, stack, cfg["prometheus_url"])
                history.append(tick)
                X = guardrail.build_feature_vector(history, stack, feature_cols)
                prob = float(bin_model.predict_proba(X)[0, 1])
                mc_pred = str(mc_model.predict(X)[0])

                norm_streak = (norm_streak + 1) if prob >= thr else 0
                if guardrail_on:
                    guardrail.append_tick_csv(ticks_csv_path, ts_utc, container, prob, mc_pred, norm_streak)

                if guardrail_on and norm_streak >= consecutive_alerts:
                    false_restart = True
                    restart_sec = guardrail.restart_container(
                        container, host_url, health_timeout_sec=health_timeout_sec, health_poll_sec=health_poll_sec
                    )
                    guardrail.log_alert(
                        f"FALSE RESTART on normal run {container} (rep={rep}, prob={prob:.3f}, recovery={restart_sec}s)",
                        alert_log_path=alert_log_path,
                    )
                    break

            return {
                "stack": stack,
                "fault": fault,
                "guardrail": mode_str,
                "detect_time_after_fault_sec": "",
                "restart_time_sec": f"{restart_sec:.2f}" if restart_sec is not None else "",
                "oom_killed": "no",
                "outage_prevented": "no",
                "false_restart": "yes" if false_restart else "no",
            }

        # 4. Fault run: inject fault and measure timing strictly from real fault start
        trigger_fault(host_url, fault, params)
        t_fault = time.monotonic()
        print(f"  Fault {fault} active; monitoring (guardrail={mode_str}, min_confirm={min_confirm_sec:.1f}s)...", flush=True)

        post_streak = 0
        reactive_failed = False
        reactive_streaks = {"cpu_p95": 0, "health_fail": 0}
        max_post_ticks = max(2, int(math.ceil(fault_timeout_sec / interval_sec)))

        for post_idx in range(1, max_post_ticks + 1):
            target_mono = t_fault + post_idx * interval_sec

            # Poll reactive failure every 1s up to the next 5s guardrail tick boundary
            while True:
                now_m = time.monotonic()
                if now_m >= target_mono:
                    break
                step_sleep = min(1.0, target_mono - now_m)
                if step_sleep > 0:
                    time.sleep(step_sleep)

                rf, oom_now = check_reactive_failure(
                    fault, container, host_url, initial_restarts, thresholds, reactive_streaks
                )
                if oom_now:
                    oom_killed = True
                if rf and not reactive_failed:
                    reactive_failed = True
                    if not guardrail_on:
                        detect_time_sec = round(time.monotonic() - t_fault, 2)
                        restart_sec = guardrail.restart_container(
                            container, host_url, health_timeout_sec=health_timeout_sec, health_poll_sec=health_poll_sec
                        )
                        outage_prevented = False
                        print(
                            f"  [Reactive OFF] Failure at t+{detect_time_sec:.2f}s "
                            f"(OOMKilled={oom_killed}) -> restarted in {restart_sec:.2f}s",
                            flush=True,
                        )
                        break

            if (not guardrail_on) and reactive_failed:
                break

            # Guardrail tick boundary reached: post_idx * interval_sec after real fault start
            rf_tick, oom_tick = check_reactive_failure(
                fault, container, host_url, initial_restarts, thresholds, reactive_streaks
            )
            if oom_tick:
                oom_killed = True
            if rf_tick:
                reactive_failed = True

            if not guardrail_on:
                if reactive_failed:
                    detect_time_sec = round(time.monotonic() - t_fault, 2)
                    restart_sec = guardrail.restart_container(
                        container, host_url, health_timeout_sec=health_timeout_sec, health_poll_sec=health_poll_sec
                    )
                    outage_prevented = False
                    print(
                        f"  [Reactive OFF] Failure at t+{detect_time_sec:.2f}s "
                        f"(OOMKilled={oom_killed}) -> restarted in {restart_sec:.2f}s",
                        flush=True,
                    )
                    break
                continue

            # Guardrail ON evaluation at exact 5s tick boundary
            ts_utc = guardrail.utc_now_str()
            tick = guardrail.collect_tick(container, stack, cfg["prometheus_url"])
            history.append(tick)
            X = guardrail.build_feature_vector(history, stack, feature_cols)
            prob = float(bin_model.predict_proba(X)[0, 1])
            mc_pred = str(mc_model.predict(X)[0])

            post_streak = (post_streak + 1) if prob >= thr else 0
            guardrail.append_tick_csv(ticks_csv_path, ts_utc, container, prob, mc_pred, post_streak)

            elapsed_after_fault = time.monotonic() - t_fault
            print(
                f"  t+{elapsed_after_fault:5.2f}s | prob={prob:.3f} | pred={mc_pred:11s} | "
                f"streak={post_streak} | oom={oom_killed} | reactive_failed={reactive_failed}",
                flush=True,
            )

            if post_streak >= consecutive_alerts:
                # post_idx >= consecutive_alerts and time.monotonic() >= t_fault + post_idx * interval_sec
                if elapsed_after_fault < min_confirm_sec:
                    time.sleep(min_confirm_sec - elapsed_after_fault)
                    elapsed_after_fault = time.monotonic() - t_fault
                detect_time_sec = round(elapsed_after_fault, 2)
                had_outage_before_restart = reactive_failed or oom_killed
                restart_sec = guardrail.restart_container(
                    container, host_url, health_timeout_sec=health_timeout_sec, health_poll_sec=health_poll_sec
                )
                post_info = inspect_container(container)
                if bool(post_info.get("State", {}).get("OOMKilled", False)):
                    oom_killed = True
                outage_prevented = (not had_outage_before_restart) and (not oom_killed)
                print(
                    f"  [Guardrail ON] Triggered at t+{detect_time_sec:.2f}s -> restarted in {restart_sec:.2f}s "
                    f"(OOMKilled={oom_killed}, outage_prevented={outage_prevented})",
                    flush=True,
                )
                break

            if oom_killed or reactive_failed:
                # Container already suffered outage before guardrail triggered
                outage_prevented = False
                if not bool(inspect_container(container).get("State", {}).get("Running", True)):
                    break

    finally:
        stop_locust_load(locust_name)
        try:
            reset_container(container, host_url, timeout_sec=health_timeout_sec, poll_sec=health_poll_sec)
        except Exception:
            pass

    return {
        "stack": stack,
        "fault": fault,
        "guardrail": mode_str,
        "detect_time_after_fault_sec": f"{detect_time_sec:.2f}" if detect_time_sec is not None else "",
        "restart_time_sec": f"{restart_sec:.2f}" if restart_sec is not None else "",
        "oom_killed": "yes" if oom_killed else "no",
        "outage_prevented": "yes" if outage_prevented else "no",
        "false_restart": "yes" if false_restart else "no",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live guardrail validation protocol.")
    parser.add_argument(
        "--guardrail_config",
        type=Path,
        default=GUARDRAIL_CONFIG_PATH,
        help="Path to guardrail JSON config file.",
    )
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("models"),
        help="Directory containing model_config.json, lgbm_binary.pkl, and lgbm_multiclass.pkl (default: models).",
    )
    parser.add_argument(
        "--dry_check",
        action="store_true",
        help="Run one non-destructive guardrail tick via sys.executable and one single live check.",
    )
    parser.add_argument("--stack", choices=["python", "node"], default="python", help="Stack for --dry_check.")
    parser.add_argument(
        "--fault",
        choices=["memory_leak", "error_spike", "cpu_loop", "normal"],
        default="memory_leak",
        help="Fault for --dry_check.",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Repeats per condition in full protocol (default: 5).")
    parser.add_argument("--seed", type=int, default=2026, help="Base seed for deterministic fault parameters.")
    parser.add_argument("--warmup_ticks", type=int, default=15, help="Warm-up ticks (5s each, >=15 = 75s) under load before quiet check.")
    parser.add_argument("--fault_timeout_sec", type=float, default=210.0, help="Max post-fault monitoring seconds.")
    parser.add_argument("--normal_monitor_sec", type=float, default=120.0, help="Post-warmup normal run seconds.")
    parser.add_argument("--cooldown_between_runs_sec", type=float, default=5.0)
    parser.add_argument("--append", action="store_true", help="Append to existing output CSV instead of overwriting.")
    args = parser.parse_args()

    if args.dry_check and args.stack == "node" and args.fault == "cpu_loop":
        print("Error: node cpu_loop is excluded from the protocol; pick memory_leak, error_spike, or normal.", file=sys.stderr)
        return 2

    model_dir = guardrail.resolve_project_path(args.model_dir)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    g_cfg = guardrail.load_guardrail_config(args.guardrail_config)
    model_cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    feature_cols = model_cfg["feature_cols"]
    thr = float(model_cfg["binary_threshold"])

    with (model_dir / "lgbm_binary.pkl").open("rb") as f:
        bin_model = pickle.load(f)
    with (model_dir / "lgbm_multiclass.pkl").open("rb") as f:
        mc_model = pickle.load(f)

    if args.dry_check:
        print("[dry_check 1/2] Running one non-destructive guardrail tick via sys.executable...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(GUARDRAIL_SCRIPT),
                "--guardrail_config",
                str(args.guardrail_config),
                "--model_dir",
                str(model_dir),
                "--dry_run",
                "--once",
                "--stacks",
                args.stack,
            ],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
        out_csv = RESULTS_DIR / "live_validation_dry_check.csv"
        if not args.append and out_csv.exists():
            out_csv.unlink()
        print("[dry_check 2/2] Running 1 closed-loop check...", flush=True)
        row = run_single_live_case(
            stack=args.stack,
            fault=args.fault,
            guardrail_on=True,
            seed=args.seed,
            rep=1,
            cfg=cfg,
            g_cfg=g_cfg,
            bin_model=bin_model,
            mc_model=mc_model,
            feature_cols=feature_cols,
            thr=thr,
            warmup_ticks=args.warmup_ticks,
            fault_timeout_sec=args.fault_timeout_sec,
            normal_monitor_sec=args.normal_monitor_sec,
        )
        append_result_row(out_csv, row)
        print(f"\nSaved dry-check result to {guardrail.rel_posix(out_csv)}: {row}", flush=True)
        return 0

    out_csv = RESULTS_DIR / "live_validation.csv"
    if not args.append and out_csv.exists():
        out_csv.unlink()

    plan = build_full_protocol(repeats=args.repeats, base_seed=args.seed)
    total_runs = len(plan)
    print(f"Starting full live validation protocol: {total_runs} runs -> {guardrail.rel_posix(out_csv)}", flush=True)

    for idx, item in enumerate(plan, start=1):
        print(f"\n[{idx}/{total_runs}] Preparing run...", flush=True)
        row = run_single_live_case(
            stack=item["stack"],
            fault=item["fault"],
            guardrail_on=item["guardrail_on"],
            seed=item["seed"],
            rep=item["rep"],
            cfg=cfg,
            g_cfg=g_cfg,
            bin_model=bin_model,
            mc_model=mc_model,
            feature_cols=feature_cols,
            thr=thr,
            warmup_ticks=args.warmup_ticks,
            fault_timeout_sec=args.fault_timeout_sec,
            normal_monitor_sec=args.normal_monitor_sec,
        )
        append_result_row(out_csv, row)
        if idx < total_runs and args.cooldown_between_runs_sec > 0:
            time.sleep(args.cooldown_between_runs_sec)

    print(f"\nCompleted {total_runs} runs. Saved results to {guardrail.rel_posix(out_csv)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
