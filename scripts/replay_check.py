"""Offline train/serve parity test: replay data/runs/*/metrics.csv through guardrail.build_feature_vector."""

import json
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
DATA_RUNS_DIR = PROJECT_ROOT / "data" / "runs"
DATASET_ALL_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_all.parquet"
MODELS_WIN_DIR = PROJECT_ROOT / "models_win"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import guardrail  # noqa: E402

DEFAULT_RUN_IDS = [
    "python_normal_01",
    "node_normal_01",
    "php_normal_01",
    "python_memory_leak_01",
]


def row_to_tick(row: pd.Series, stack: str) -> dict:
    tick: dict[str, object] = {"stack": stack}
    for col in guardrail.BASE_NUMERIC_COLS:
        val = row.get(col)
        tick[col] = None if pd.isna(val) else float(val)
    return tick


def main() -> int:
    model_cfg = json.loads((MODELS_WIN_DIR / "model_config.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = list(model_cfg["feature_cols"])
    threshold = float(model_cfg["binary_threshold"])

    with (MODELS_WIN_DIR / "lgbm_binary.pkl").open("rb") as f:
        bin_model = pickle.load(f)
    with (MODELS_WIN_DIR / "lgbm_multiclass.pkl").open("rb") as f:
        mc_model = pickle.load(f)

    ds_all = pd.read_parquet(DATASET_ALL_PATH)
    ds_all["timestamp_utc_norm"] = pd.to_datetime(ds_all["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    max_abs_diff = pd.Series(0.0, index=feature_cols, dtype=float)
    max_abs_diff_info: dict[str, tuple[str, str, float, float]] = {}
    matched_rows_total = 0

    print(f"Loaded {MODELS_WIN_DIR.name}/model_config.json: model={model_cfg['best_binary_model']}, threshold={threshold}")
    print(f"Replaying runs: {DEFAULT_RUN_IDS}\n")

    run_summaries = []

    for run_id in DEFAULT_RUN_IDS:
        csv_path = DATA_RUNS_DIR / run_id / "metrics.csv"
        raw_df = pd.read_csv(csv_path)
        raw_df["timestamp_dt"] = pd.to_datetime(raw_df["timestamp_utc"], utc=True)
        raw_df = raw_df.sort_values("timestamp_dt").reset_index(drop=True)
        raw_df["timestamp_utc_norm"] = raw_df["timestamp_dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        ref_sub = ds_all[ds_all["run_id"] == run_id].set_index("timestamp_utc_norm")
        stack = str(raw_df["stack"].iloc[0])
        fault_label = str(raw_df["fault_label"].iloc[0])

        history: deque[dict] = deque(maxlen=12)
        probs: list[float] = []
        probs_after_12: list[float] = []
        tick_rows_for_run = []

        for idx, row in raw_df.iterrows():
            ts_norm = str(row["timestamp_utc_norm"])
            if ts_norm not in ref_sub.index:
                # Post-failure rows were trimmed in dataset_all.parquet
                continue

            history.append(row_to_tick(row, stack))
            X_live = guardrail.build_feature_vector(history, stack, feature_cols)
            prob = float(bin_model.predict_proba(X_live)[0, 1])
            mc_pred = str(mc_model.predict(X_live)[0])

            ref_vec = ref_sub.loc[ts_norm, feature_cols].astype(float)
            live_vec = X_live.iloc[0].astype(float)
            diff = (live_vec - ref_vec).abs()

            for col in feature_cols:
                d_val = float(diff[col])
                if d_val > float(max_abs_diff[col]):
                    max_abs_diff[col] = d_val
                    max_abs_diff_info[col] = (run_id, ts_norm, float(live_vec[col]), float(ref_vec[col]))

            matched_rows_total += 1
            tick_num = idx + 1
            probs.append(prob)
            if tick_num >= 12:
                probs_after_12.append(prob)

            tick_rows_for_run.append({
                "tick": tick_num,
                "timestamp_utc": ts_norm,
                "prob": prob,
                "mc_pred": mc_pred,
                "exceeds": prob >= threshold,
                "max_feat_diff": float(diff.max()),
            })

        print(f"=== Run {run_id} ({stack}/{fault_label}, matched_ticks={len(tick_rows_for_run)}) ===")
        for tr in tick_rows_for_run:
            flag = " *EXC*" if tr["exceeds"] else ""
            print(
                f"  tick={tr['tick']:3d} | {tr['timestamp_utc']} | prob={tr['prob']:.4f} | "
                f"class={tr['mc_pred']:11s} | max_diff={tr['max_feat_diff']:.2e}{flag}"
            )

        n_exc = sum(1 for tr in tick_rows_for_run if tr["exceeds"])
        n_exc_after_12 = sum(1 for tr in tick_rows_for_run if tr["tick"] >= 12 and tr["exceeds"])
        run_summaries.append({
            "run_id": run_id,
            "fault": fault_label,
            "ticks": len(tick_rows_for_run),
            "max_prob_all": max(probs) if probs else 0.0,
            "max_prob_tick12plus": max(probs_after_12) if probs_after_12 else 0.0,
            "ticks_ge_thr": n_exc,
            "ticks_ge_thr_tick12plus": n_exc_after_12,
        })
        print()

    print(f"=== Per-Feature Parity Summary Across {matched_rows_total} Matched Rows ===")
    diff_gt_1e6 = max_abs_diff[max_abs_diff > 1e-6].sort_values(ascending=False)
    print(f"Features with max |diff| > 1e-6: {len(diff_gt_1e6)} / {len(feature_cols)}")
    print(f"Overall max |diff| across all 103 features: {float(max_abs_diff.max()):.6e}")

    print("\nAll 103 features max |diff| (non-zero or > 1e-6 highlighted):")
    for col in feature_cols:
        val = float(max_abs_diff[col])
        tag = " [>1e-6]" if val > 1e-6 else ""
        print(f"  {col:36s}: {val:.6e}{tag}")

    if not diff_gt_1e6.empty:
        print("\nFeatures differing by > 1e-6 (details):")
        for col, d_val in diff_gt_1e6.items():
            rid, ts_s, lv, rv = max_abs_diff_info[col]
            print(f"  {col:36s}: max_diff={d_val:.6e} (at {rid} {ts_s}: live={lv}, parquet={rv})")

    print(f"\n=== Normal & Fault Run Probability Summary (threshold={threshold}) ===")
    for rs in run_summaries:
        print(
            f"  {rs['run_id']:22s} ({rs['fault']:11s}) | ticks={rs['ticks']:3d} | "
            f"max_prob={rs['max_prob_all']:.4f} | max_prob(t>=12)={rs['max_prob_tick12plus']:.4f} | "
            f"ticks>=thr={rs['ticks_ge_thr']}/{rs['ticks']} (t>=12: {rs['ticks_ge_thr_tick12plus']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
