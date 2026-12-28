"""Live diagnostic: poll python app under normal Locust load for 150s and log top-10 |z-score| features."""

import argparse
import csv
import json
import math
import pickle
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPTS_DIR / "config.json"
GUARDRAIL_CONFIG_PATH = SCRIPTS_DIR / "guardrail_config.json"
TRAIN_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "train.parquet"
OUT_CSV_PATH = PROJECT_ROOT / "results" / "diagnose_live.csv"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import guardrail  # noqa: E402
import live_validation  # noqa: E402


def compute_train_normal_stats(train_df: pd.DataFrame, stack: str, feature_cols: list[str]) -> tuple[pd.Series, pd.Series]:
    sub = train_df[(train_df["stack"] == stack) & (train_df["fault_label"] == "normal")]
    if sub.empty:
        raise RuntimeError(f"No normal rows found in {TRAIN_PARQUET_PATH} for stack={stack}")
    means = sub[feature_cols].astype(float).mean()
    stds = sub[feature_cols].astype(float).std(ddof=0)
    return means, stds


def rank_top_z_features(
    live_row: pd.Series,
    means: pd.Series,
    stds: pd.Series,
    feature_cols: list[str],
    top_k: int = 10,
) -> list[dict]:
    ranked = []
    for col in feature_cols:
        val = float(live_row[col])
        mu = float(means[col])
        sd = float(stds[col])
        if sd <= 1e-12:
            if abs(val - mu) <= 1e-12:
                z = 0.0
            else:
                z = 9999.0 if val > mu else -9999.0
        else:
            z = (val - mu) / sd
        ranked.append({
            "feature": col,
            "live_val": val,
            "train_mean": mu,
            "train_std": sd,
            "z_score": z,
            "abs_z": abs(z),
        })
    ranked.sort(key=lambda item: item["abs_z"], reverse=True)
    return ranked[:top_k]


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose live telemetry z-scores on healthy python app (no restarts, no faults).")
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("models_win"),
        help="Model directory containing model_config.json, lgbm_binary.pkl, lgbm_multiclass.pkl (default: models_win).",
    )
    parser.add_argument("--guardrail_config", type=Path, default=GUARDRAIL_CONFIG_PATH)
    parser.add_argument("--duration_sec", type=int, default=150, help="Normal load duration in seconds (default: 150).")
    args = parser.parse_args()

    stack = "python"
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    g_cfg = guardrail.load_guardrail_config(args.guardrail_config)
    model_dir = guardrail.resolve_project_path(args.model_dir)
    model_cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))

    feature_cols: list[str] = list(model_cfg["feature_cols"])
    threshold = float(model_cfg["binary_threshold"])
    with (model_dir / "lgbm_binary.pkl").open("rb") as f:
        bin_model = pickle.load(f)
    with (model_dir / "lgbm_multiclass.pkl").open("rb") as f:
        mc_model = pickle.load(f)

    train_df = pd.read_parquet(TRAIN_PARQUET_PATH)
    means, stds = compute_train_normal_stats(train_df, stack=stack, feature_cols=feature_cols)

    stack_cfg = cfg["stacks"][stack]
    container = stack_cfg["container"]
    internal_url = stack_cfg["internal_url"]
    interval_sec = float(g_cfg["interval_sec"])
    history_maxlen = int(g_cfg["history_maxlen"])
    warmup_ticks = int(g_cfg.get("warmup_ticks", 14))
    buffer_maxlen = max(history_maxlen, warmup_ticks)

    locust_name = "locust-diagnose-python"
    locust_users = cfg["locust"]["users"]
    locust_spawn = cfg["locust"]["spawn_rate"]
    n_ticks = max(1, int(math.ceil(args.duration_sec / interval_sec)))

    print(
        f"Starting live diagnostic (stack={stack}, container={container}, model_dir={guardrail.rel_posix(model_dir)}, "
        f"thr={threshold}, duration={args.duration_sec}s, ticks={n_ticks}; NO restarts, NO faults)...",
        flush=True,
    )

    live_validation.start_locust_load(
        stack=stack,
        internal_url=internal_url,
        locust_name=locust_name,
        users=locust_users,
        spawn_rate=locust_spawn,
        run_time_sec=args.duration_sec + 15,
    )

    history: deque[dict] = deque(maxlen=buffer_maxlen)
    csv_rows: list[dict] = []

    try:
        t0 = time.monotonic()
        for tick_idx in range(1, n_ticks + 1):
            target_mono = t0 + tick_idx * interval_sec
            rem = target_mono - time.monotonic()
            if rem > 0:
                time.sleep(rem)

            ts_utc = guardrail.utc_now_str()
            tick = guardrail.collect_tick(container, stack, cfg["prometheus_url"])
            history.append(tick)

            X = guardrail.build_feature_vector(history, stack, feature_cols)
            prob = float(bin_model.predict_proba(X)[0, 1])
            mc_pred = str(mc_model.predict(X)[0])
            top10 = rank_top_z_features(X.iloc[0], means, stds, feature_cols, top_k=10)

            elapsed = time.monotonic() - t0
            print(
                f"\n[Tick {tick_idx:2d}/{n_ticks}] t+{elapsed:5.1f}s ({ts_utc}) | buf={len(history):2d} | "
                f"prob={prob:.4f} (thr={threshold}) | pred_class={mc_pred}",
                flush=True,
            )
            top_summary_parts = []
            row_rec: dict[str, object] = {
                "tick": tick_idx,
                "timestamp_utc": ts_utc,
                "elapsed_sec": round(elapsed, 2),
                "buffer_len": len(history),
                "prob": round(prob, 6),
                "pred_class": mc_pred,
                "exceeds_threshold": prob >= threshold,
            }
            for rank_i, item in enumerate(top10, start=1):
                print(
                    f"    #{rank_i:2d} {item['feature']:34s} | z={item['z_score']:+8.2f} | "
                    f"live={item['live_val']:.4g} | train_mean={item['train_mean']:.4g} | train_std={item['train_std']:.4g}",
                    flush=True,
                )
                top_summary_parts.append(f"{item['feature']}:{item['z_score']:+.2f}")
                row_rec[f"top{rank_i}_feature"] = item["feature"]
                row_rec[f"top{rank_i}_z"] = round(item["z_score"], 4)
                row_rec[f"top{rank_i}_live"] = round(item["live_val"], 6)
                row_rec[f"top{rank_i}_train_mean"] = round(item["train_mean"], 6)
            row_rec["top10_summary"] = "; ".join(top_summary_parts)
            csv_rows.append(row_rec)
    finally:
        live_validation.stop_locust_load(locust_name)

    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with OUT_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSaved diagnostic output ({len(csv_rows)} ticks) to {guardrail.rel_posix(OUT_CSV_PATH)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
