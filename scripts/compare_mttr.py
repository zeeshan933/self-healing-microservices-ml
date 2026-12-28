#!/usr/bin/env python3
"""Step 7: Compare Proactive ML Guardrail vs. Reactive Static Thresholds (MTTR & Lead Time)."""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESTART_RECOVERY_SEC = 5.0  # Typical docker restart + /health readiness time


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_cfg = json.loads((MODELS_DIR / "model_config.json").read_text(encoding="utf-8"))
    feature_cols = model_cfg["feature_cols"]
    threshold = float(model_cfg["binary_threshold"])

    with (MODELS_DIR / "lgbm_binary.pkl").open("rb") as f:
        bin_model = pickle.load(f)

    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    manifest = pd.read_csv(MANIFEST_PATH).set_index("run_id")

    test_df["ml_prob"] = bin_model.predict_proba(test_df[feature_cols])[:, 1]
    test_df["ml_alert"] = (test_df["ml_prob"] >= threshold).astype(int)

    records = []
    for run_id, grp in test_df.groupby("run_id"):
        grp = grp.sort_values("timestamp_dt").reset_index(drop=True)
        fault = str(grp["fault_label"].iloc[0])
        stack = str(grp["stack"].iloc[0])

        # 2-consecutive-tick guardrail confirmation (10s window)
        streak = 0
        ml_trigger_idx = None
        for idx, val in enumerate(grp["ml_alert"].tolist()):
            streak = streak + 1 if val == 1 else 0
            if streak >= 2:
                ml_trigger_idx = idx
                break

        if fault == "normal":
            records.append({
                "run_id": run_id,
                "stack": stack,
                "fault": fault,
                "static_lead_time_sec": None,
                "ml_lead_before_failure_sec": None,
                "ml_false_alarm": ml_trigger_idx is not None,
                "reactive_outage_sec": 0.0,
                "proactive_outage_sec": RESTART_RECOVERY_SEC if ml_trigger_idx is not None else 0.0,
            })
            continue

        static_lead = float(manifest.loc[run_id, "lead_time_sec"])
        ml_lead = (
            float(grp.loc[ml_trigger_idx, "time_to_failure_sec"])
            if ml_trigger_idx is not None
            else 0.0
        )

        # Reactive static threshold only triggers at/after failure_time_utc -> user-facing outage + restart
        # Proactive ML triggers `ml_lead` seconds BEFORE failure -> graceful restart prevents outage
        reactive_mttr = static_lead + RESTART_RECOVERY_SEC
        proactive_mttr = (static_lead - ml_lead) + RESTART_RECOVERY_SEC if ml_trigger_idx is not None else reactive_mttr
        outage_prevented = ml_trigger_idx is not None and ml_lead > RESTART_RECOVERY_SEC

        records.append({
            "run_id": run_id,
            "stack": stack,
            "fault": fault,
            "static_lead_time_sec": round(static_lead, 1),
            "ml_lead_before_failure_sec": round(ml_lead, 1),
            "ml_false_alarm": False,
            "reactive_total_time_to_recover_sec": round(reactive_mttr, 1),
            "proactive_total_time_to_recover_sec": round(proactive_mttr, 1),
            "reactive_outage_sec": RESTART_RECOVERY_SEC,
            "proactive_outage_sec": 0.0 if outage_prevented else RESTART_RECOVERY_SEC,
            "outage_prevented": outage_prevented,
        })

    res_df = pd.DataFrame(records)
    res_df.to_csv(RESULTS_DIR / "mttr_comparison.csv", index=False)

    fault_df = res_df[res_df["fault"] != "normal"]
    normal_df = res_df[res_df["fault"] == "normal"]

    summary = (
        fault_df.groupby("fault")
        .agg(
            runs=("run_id", "count"),
            outages_prevented=("outage_prevented", "sum"),
            median_ml_lead_sec=("ml_lead_before_failure_sec", "median"),
            median_reactive_ttr_sec=("reactive_total_time_to_recover_sec", "median"),
            median_proactive_ttr_sec=("proactive_total_time_to_recover_sec", "median"),
        )
        .reset_index()
    )

    print("=== Step 7: Proactive ML Guardrail vs. Reactive Static Thresholds (Test Set) ===")
    print(summary.to_string(index=False))
    print(
        f"\nOverall fault runs: {int(fault_df['outage_prevented'].sum())}/{len(fault_df)} outages prevented | "
        f"Normal false alarms (2-tick guardrail): {int(normal_df['ml_false_alarm'].sum())}/{len(normal_df)}"
    )
    print(
        f"Overall median time from fault start to recovery: "
        f"Reactive={fault_df['reactive_total_time_to_recover_sec'].median():.1f}s vs "
        f"Proactive ML={fault_df['proactive_total_time_to_recover_sec'].median():.1f}s "
        f"(saved {fault_df['ml_lead_before_failure_sec'].median():.1f}s)"
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    faults = summary["fault"].tolist()
    x = np.arange(len(faults))
    w = 0.35

    axes[0].bar(x - w / 2, summary["median_reactive_ttr_sec"], width=w, label="Reactive Static Threshold", color="#d9534f")
    axes[0].bar(x + w / 2, summary["median_proactive_ttr_sec"], width=w, label="Proactive ML Guardrail", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(faults)
    axes[0].set_ylabel("Median Time to Recover from Fault Start (s)")
    axes[0].set_title("Time to Recover: Reactive vs. Proactive ML")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(faults, summary["median_ml_lead_sec"], color="#1f77b4")
    axes[1].set_ylabel("Median Early-Warning Lead Time (s)")
    axes[1].set_title("ML Early-Warning Lead Time Before Failure")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "mttr_comparison.png", dpi=150)
    plt.close()
    print(f"Saved {RESULTS_DIR / 'mttr_comparison.csv'} and {RESULTS_DIR / 'mttr_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
