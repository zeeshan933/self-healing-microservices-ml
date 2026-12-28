"""Step 6: Real-time ML self-healing guardrail with retry limits, tick CSV logging, and SMTP email alerts."""

import argparse
import csv
import json
import os
import pickle
import smtplib
import subprocess
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
CONFIG_PATH = PROJECT_ROOT / "scripts" / "config.json"
GUARDRAIL_CONFIG_PATH = PROJECT_ROOT / "scripts" / "guardrail_config.json"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_ALERT_LOG_PATH = PROJECT_ROOT / "logs" / "guardrail_alerts.log"
DEFAULT_TICKS_CSV_PATH = PROJECT_ROOT / "logs" / "guardrail_ticks.csv"

TICK_CSV_COLUMNS = [
    "timestamp_utc",
    "container",
    "predicted_probability",
    "predicted_fault_class",
    "confirmation_counter",
]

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


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_guardrail_config(config_path: Path = GUARDRAIL_CONFIG_PATH) -> dict:
    defaults = {
        "stacks": ["node", "python", "php"],
        "interval_sec": 5,
        "history_maxlen": 12,
        "warmup_ticks": 14,
        "consecutive_alerts": 2,
        "cooldown_sec": 120,
        "max_restarts_in_window": 3,
        "restart_window_minutes": 30,
        "health_timeout_sec": 30.0,
        "health_poll_sec": 0.5,
        "alert_log_path": "logs/guardrail_alerts.log",
        "ticks_csv_path": "logs/guardrail_ticks.csv",
    }
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        defaults.update(loaded)
    return defaults


def apply_env_overrides(cfg: dict) -> dict:
    """Allow Docker deployments to override host-only URLs without editing config.json.

    PROMETHEUS_URL       -> replaces cfg["prometheus_url"] (e.g. http://prometheus:9090)
    USE_INTERNAL_URLS=1  -> health checks use each stack's internal_url (container DNS)
    """
    prom = os.getenv("PROMETHEUS_URL", "").strip()
    if prom:
        cfg["prometheus_url"] = prom
    if os.getenv("USE_INTERNAL_URLS", "").strip().lower() in ("1", "true", "yes"):
        for stack_cfg in cfg.get("stacks", {}).values():
            if stack_cfg.get("internal_url"):
                stack_cfg["host_url"] = stack_cfg["internal_url"]
    return cfg


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_alert_file(msg: str, alert_log_path: Path = DEFAULT_ALERT_LOG_PATH) -> str:
    line = f"[{utc_now_str()}] {msg}"
    alert_log_path.parent.mkdir(parents=True, exist_ok=True)
    with alert_log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    return line


def log_alert(msg: str, alert_log_path: Path = DEFAULT_ALERT_LOG_PATH) -> None:
    line = write_alert_file(msg, alert_log_path=alert_log_path)
    print(line, flush=True)


def append_tick_csv(
    ticks_csv_path: Path,
    timestamp_utc: str,
    container: str,
    prob: float,
    pred_class: str,
    confirmation_counter: int,
) -> None:
    ticks_csv_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not ticks_csv_path.exists()) or (ticks_csv_path.stat().st_size == 0)
    with ticks_csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if need_header:
            writer.writerow(TICK_CSV_COLUMNS)
        writer.writerow([
            timestamp_utc,
            container,
            f"{prob:.6f}",
            pred_class,
            int(confirmation_counter),
        ])


def prom_instant(prom_url: str, query: str) -> float | None:
    params = urllib.parse.urlencode({"query": query})
    url = f"{prom_url.rstrip('/')}/api/v1/query?{params}"
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload.get("data", {}).get("result", [])
        if not res:
            return None
        val = float(res[-1]["value"][1])
        return None if (np.isnan(val) or np.isinf(val)) else val
    except Exception:
        return None


def collect_tick(container: str, stack: str, prom_url: str) -> dict:
    cpu = prom_instant(prom_url, f'rate(container_cpu_usage_seconds_total{{name="{container}"}}[15s])')
    throttled = prom_instant(prom_url, f'rate(container_cpu_cfs_throttled_seconds_total{{name="{container}"}}[15s])')
    mem_ws = prom_instant(prom_url, f'container_memory_working_set_bytes{{name="{container}"}}')
    mem_lim = prom_instant(prom_url, f'container_spec_memory_limit_bytes{{name="{container}"}}')
    net_rx = prom_instant(prom_url, f'rate(container_network_receive_bytes_total{{name="{container}"}}[15s])')
    net_tx = prom_instant(prom_url, f'rate(container_network_transmit_bytes_total{{name="{container}"}}[15s])')

    mem_ratio = (mem_ws / mem_lim) if (mem_ws is not None and mem_lim and mem_lim > 0) else None

    running, restarts = 1.0, 0.0
    try:
        proc = subprocess.run(
            ["docker", "inspect", container],
            capture_output=True, text=True, check=True, timeout=3.0,
        )
        info = json.loads(proc.stdout)[0]
        running = 1.0 if info.get("State", {}).get("Running", False) else 0.0
        restarts = float(info.get("RestartCount", 0))
    except Exception:
        pass

    since_str = (datetime.now(timezone.utc) - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    http_cnt, err_rate, p95_ms = 0.0, None, None
    try:
        proc = subprocess.run(
            ["docker", "logs", "--since", since_str, container],
            capture_output=True, text=True, check=False, timeout=3.0,
        )
        lats, errs, total = [], 0, 0
        for line in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("route") in ("/work", "/health"):
                total += 1
                if int(obj.get("status_code", 0)) >= 500:
                    errs += 1
                if "latency_ms" in obj:
                    lats.append(float(obj["latency_ms"]))
        http_cnt = float(total)
        if total > 0:
            err_rate = errs / total
        if lats:
            p95_ms = float(np.percentile(lats, 95))
    except Exception:
        pass

    return {
        "stack": stack,
        "cpu_usage_rate": cpu,
        "cpu_throttled_rate": throttled,
        "memory_working_set_bytes": mem_ws,
        "memory_limit_bytes": mem_lim,
        "memory_to_limit_ratio": mem_ratio,
        "network_rx_bytes_rate": net_rx,
        "network_tx_bytes_rate": net_tx,
        "container_restart_count": restarts,
        "http_request_count": http_cnt,
        "http_error_rate": err_rate,
        "p95_latency_ms": p95_ms,
        "container_running": running,
    }


def build_feature_vector(history: deque[dict], stack: str, feature_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(list(history))
    for col in BASE_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").ffill().fillna(0.0)

    latest = df.iloc[-1].to_dict()
    feats: dict[str, float] = {col: float(latest[col]) for col in BASE_NUMERIC_COLS}

    for col in ROLLING_SIGNAL_COLS:
        s = df[col]
        for win, label in [(3, "15s"), (6, "30s"), (12, "60s")]:
            tail = s.tail(win)
            feats[f"{col}_mean_{label}"] = float(tail.mean())
            feats[f"{col}_std_{label}"] = float(tail.std(ddof=1)) if len(tail) > 1 else 0.0
            feats[f"{col}_max_{label}"] = float(tail.max())
        feats[f"{col}_diff_15s"] = float(s.iloc[-1] - s.iloc[-4]) if len(s) >= 4 else 0.0
        feats[f"{col}_diff_30s"] = float(s.iloc[-1] - s.iloc[-7]) if len(s) >= 7 else 0.0

    for st in ["node", "php", "python"]:
        feats[f"stack_{st}"] = 1.0 if stack == st else 0.0

    return pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)


def get_smtp_settings() -> dict[str, str | int]:
    host = os.getenv("SMTP_HOST", "").strip()
    port_raw = os.getenv("SMTP_PORT", "587").strip()
    port = int(port_raw) if port_raw else 587
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    to_addr = os.getenv("ALERT_EMAIL_TO", "").strip()
    from_addr = os.getenv("SMTP_FROM", "").strip() or user
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "to_addr": to_addr,
        "from_addr": from_addr,
    }


def send_email_alert(
    subject: str,
    body: str,
    alert_log_path: Path = DEFAULT_ALERT_LOG_PATH,
) -> bool:
    smtp_cfg = get_smtp_settings()
    host = str(smtp_cfg["host"])
    port = int(smtp_cfg["port"])
    user = str(smtp_cfg["user"])
    password = str(smtp_cfg["password"])
    to_addr = str(smtp_cfg["to_addr"])
    from_addr = str(smtp_cfg["from_addr"])
    log_display = rel_posix(alert_log_path)

    compact_body = " | ".join(line.strip() for line in body.strip().splitlines() if line.strip())

    if not (host and user and password and to_addr):
        write_alert_file(
            f"ALERT (SMTP not configured; no email sent) | Subject: {subject} | {compact_body}",
            alert_log_path=alert_log_path,
        )
        print(f"No email was sent (SMTP is not configured). Alert written to {log_display}: {subject}", flush=True)
        return False

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=10) as srv:
                srv.login(user, password)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=10) as srv:
                srv.ehlo()
                srv.starttls()
                srv.ehlo()
                srv.login(user, password)
                srv.send_message(msg)
        log_alert(f"EMAIL sent to {to_addr}: {subject}", alert_log_path=alert_log_path)
        return True
    except Exception as exc:
        write_alert_file(
            f"ALERT (SMTP send failed: {exc}; no email sent) | Subject: {subject} | {compact_body}",
            alert_log_path=alert_log_path,
        )
        print(f"No email was sent (SMTP error: {exc}). Alert written to {log_display}: {subject}", flush=True)
        return False


def restart_container(
    container: str,
    host_url: str,
    health_timeout_sec: float = 30.0,
    health_poll_sec: float = 0.5,
) -> float:
    t0 = time.monotonic()
    subprocess.run(["docker", "restart", container], check=True, capture_output=True, text=True)
    deadline = time.monotonic() + health_timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{host_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(health_poll_sec)
    return round(time.monotonic() - t0, 2)


def prune_restart_window(timestamps: deque[float], now_mono: float, window_sec: float) -> None:
    while timestamps and (now_mono - timestamps[0]) > window_sec:
        timestamps.popleft()


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time ML self-healing guardrail.")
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
    parser.add_argument("--stacks", nargs="+", default=None)
    parser.add_argument("--interval_sec", type=float, default=None)
    parser.add_argument("--warmup_ticks", type=int, default=None)
    parser.add_argument("--consecutive_alerts", type=int, default=None)
    parser.add_argument("--cooldown_sec", type=float, default=None)
    parser.add_argument("--max_restarts", type=int, default=None)
    parser.add_argument("--restart_window_minutes", type=float, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Log alerts without restarting containers.")
    parser.add_argument("--once", action="store_true", help="Run a single polling cycle and exit.")
    parser.add_argument("--test_email", action="store_true", help="Send one test email and print whether it succeeded.")
    parser.add_argument("--no_dotenv", action="store_true", help="Do not load .env; use shell environment variables only.")
    args = parser.parse_args()

    if not args.no_dotenv:
        load_dotenv(ENV_PATH)

    g_cfg = load_guardrail_config(args.guardrail_config)
    alert_log_path = resolve_project_path(g_cfg["alert_log_path"])
    ticks_csv_path = resolve_project_path(g_cfg["ticks_csv_path"])

    if args.test_email:
        subject = "[Self-Healing Guardrail] Test Email"
        body = (
            f"Timestamp: {utc_now_str()}\n"
            "This is a test message from scripts/guardrail.py (--test_email).\n"
        )
        ok = send_email_alert(subject, body, alert_log_path=alert_log_path)
        if ok:
            print("Test email result: SUCCEEDED (1 test message sent).", flush=True)
            return 0
        print("Test email result: FAILED (no email was sent).", flush=True)
        return 1

    stacks: list[str] = args.stacks if args.stacks is not None else list(g_cfg["stacks"])
    interval_sec = float(args.interval_sec if args.interval_sec is not None else g_cfg["interval_sec"])
    history_maxlen = int(g_cfg["history_maxlen"])
    warmup_ticks = int(args.warmup_ticks if args.warmup_ticks is not None else g_cfg["warmup_ticks"])
    buffer_maxlen = max(history_maxlen, warmup_ticks)
    consecutive_alerts = int(
        args.consecutive_alerts if args.consecutive_alerts is not None else g_cfg["consecutive_alerts"]
    )
    cooldown_sec = float(args.cooldown_sec if args.cooldown_sec is not None else g_cfg["cooldown_sec"])
    max_restarts = int(args.max_restarts if args.max_restarts is not None else g_cfg["max_restarts_in_window"])
    restart_window_min = float(
        args.restart_window_minutes if args.restart_window_minutes is not None else g_cfg["restart_window_minutes"]
    )
    restart_window_sec = restart_window_min * 60.0
    health_timeout_sec = float(g_cfg["health_timeout_sec"])
    health_poll_sec = float(g_cfg["health_poll_sec"])

    model_dir = resolve_project_path(args.model_dir)
    cfg = apply_env_overrides(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    model_cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    feature_cols = model_cfg["feature_cols"]
    threshold = float(model_cfg["binary_threshold"])

    with (model_dir / "lgbm_binary.pkl").open("rb") as f:
        bin_model = pickle.load(f)
    with (model_dir / "lgbm_multiclass.pkl").open("rb") as f:
        mc_model = pickle.load(f)

    histories: dict[str, deque[dict]] = {s: deque(maxlen=buffer_maxlen) for s in stacks}
    streaks: dict[str, int] = {s: 0 for s in stacks}
    last_restart: dict[str, float | None] = {s: None for s in stacks}
    restart_timestamps: dict[str, deque[float]] = {s: deque() for s in stacks}
    manual_attention: dict[str, bool] = {s: False for s in stacks}

    log_alert(
        f"Guardrail started (stacks={stacks}, threshold={threshold}, "
        f"warmup_ticks={warmup_ticks}, consecutive={consecutive_alerts}, cooldown={cooldown_sec}s, "
        f"retry_limit={max_restarts}/{restart_window_min}min, dry_run={args.dry_run})",
        alert_log_path=alert_log_path,
    )

    while True:
        loop_start = time.monotonic()
        for stack in stacks:
            stack_cfg = cfg["stacks"][stack]
            container = stack_cfg["container"]
            ts_utc = utc_now_str()
            tick = collect_tick(container, stack, cfg["prometheus_url"])
            histories[stack].append(tick)

            if len(histories[stack]) < warmup_ticks:
                streaks[stack] = 0
                if args.once:
                    log_alert(
                        f"[WARMUP] {container}: buffer={len(histories[stack])}/{warmup_ticks} "
                        "(no prediction yet, streak=0)",
                        alert_log_path=alert_log_path,
                    )
                continue

            X = build_feature_vector(histories[stack], stack, feature_cols)
            prob = float(bin_model.predict_proba(X)[0, 1])
            pred_fault = str(mc_model.predict(X)[0])

            if prob >= threshold:
                streaks[stack] += 1
            else:
                streaks[stack] = 0

            append_tick_csv(
                ticks_csv_path=ticks_csv_path,
                timestamp_utc=ts_utc,
                container=container,
                prob=prob,
                pred_class=pred_fault,
                confirmation_counter=streaks[stack],
            )

            if args.once:
                status_tag = "needs manual attention" if manual_attention[stack] else "active"
                log_alert(
                    f"[TICK] {container}: prob={prob:.3f} (thr={threshold}), "
                    f"pred_class={pred_fault}, streak={streaks[stack]}, status={status_tag}",
                    alert_log_path=alert_log_path,
                )

            now_mono = time.monotonic()
            in_cooldown = (
                last_restart[stack] is not None and (now_mono - last_restart[stack]) < cooldown_sec
            )

            if streaks[stack] >= consecutive_alerts and not in_cooldown:
                if manual_attention[stack]:
                    continue

                prune_restart_window(restart_timestamps[stack], now_mono, restart_window_sec)
                if len(restart_timestamps[stack]) >= max_restarts:
                    manual_attention[stack] = True
                    log_alert(
                        f"MANUAL ATTENTION REQUIRED {container}: status='needs manual attention' "
                        f"(restarted {len(restart_timestamps[stack])} times within {restart_window_min:.1f} min; "
                        f"automatic restarts stopped).",
                        alert_log_path=alert_log_path,
                    )
                    esc_subject = f"[Self-Healing Escalation] {container} needs manual attention"
                    esc_body = (
                        f"Container: {container} (stack={stack})\n"
                        f"Status: needs manual attention\n"
                        f"Reason: Restarted {len(restart_timestamps[stack])} times within {restart_window_min:.1f} minutes.\n"
                        f"Latest predicted fault: {pred_fault} (probability={prob:.3f}, threshold={threshold})\n"
                        "Action: Automatic restarts have been stopped for this container.\n"
                    )
                    send_email_alert(esc_subject, esc_body, alert_log_path=alert_log_path)
                    continue

                subject = f"[Self-Healing Alert] {container} predicted {pred_fault} (p={prob:.2f})"
                if args.dry_run:
                    log_alert(
                        f"ALERT (dry_run) {container}: prob={prob:.3f}, fault={pred_fault}",
                        alert_log_path=alert_log_path,
                    )
                    action_line = "DRY_RUN (no restart)"
                else:
                    rec_sec = restart_container(
                        container,
                        stack_cfg["host_url"],
                        health_timeout_sec=health_timeout_sec,
                        health_poll_sec=health_poll_sec,
                    )
                    done_mono = time.monotonic()
                    last_restart[stack] = done_mono
                    restart_timestamps[stack].append(done_mono)
                    prune_restart_window(restart_timestamps[stack], done_mono, restart_window_sec)
                    histories[stack].clear()
                    log_alert(
                        f"REMEDIATED {container}: fault={pred_fault}, prob={prob:.3f}, "
                        f"restart_recovery={rec_sec}s "
                        f"(restarts_in_window={len(restart_timestamps[stack])}/{max_restarts})",
                        alert_log_path=alert_log_path,
                    )
                    action_line = f"docker restart (recovered in {rec_sec}s)"

                streaks[stack] = 0
                body = (
                    f"Container: {container} (stack={stack})\n"
                    f"Predicted fault: {pred_fault}\n"
                    f"Failure probability: {prob:.3f} (threshold={threshold})\n"
                    f"Restarts in last {restart_window_min:.1f} min: {len(restart_timestamps[stack])}/{max_restarts}\n"
                    f"Action: {action_line}\n"
                )
                send_email_alert(subject, body, alert_log_path=alert_log_path)

        if args.once:
            break
        elapsed = time.monotonic() - loop_start
        if elapsed < interval_sec:
            time.sleep(interval_sec - elapsed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
