"""Fixed copy of scripts/compare_mttr.py: count detections only at/after fault_start_utc and report pre-fault false alarms separately."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OLD_MTTR_CSV = PROJECT_ROOT / "results" / "mttr_comparison.csv"
RESTART_RECOVERY_SEC = 5.0


def write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized.encode("utf-8"))


def save_csv_lf(df: pd.DataFrame, path: Path) -> None:
    write_lf(path, df.to_csv(index=False, lineterminator="\n"))


def load_or_refit_binary_model(model_cfg: dict, feature_cols: list[str]) -> tuple[object, str]:
    pkl_path = MODELS_DIR / "lgbm_binary.pkl"
    try:
        with pkl_path.open("rb") as f:
            mdl = pickle.load(f)
        return mdl, "loaded_pickle"
    except Exception as exc:
        train_df = pd.read_parquet(DATA_DIR / "train.parquet")
        val_df = pd.read_parquet(DATA_DIR / "val.parquet")
        X_tr, y_tr = train_df[feature_cols], train_df["y_binary"].to_numpy()
        X_va, y_va = val_df[feature_cols], val_df["y_binary"].to_numpy()
        best_name = model_cfg.get("best_binary_model", "RandomForest")

        if best_name == "RandomForest":
            mdl = RandomForestClassifier(
                n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
            )
            mdl.fit(X_tr, y_tr)
        elif best_name == "LogReg_Balanced":
            mdl = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ])
            mdl.fit(X_tr, y_tr)
        else:
            pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
            mdl = LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=31,
                subsample_for_bin=5000, scale_pos_weight=pos_w, random_state=42, verbose=-1
            )
            mdl.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[early_stopping(30, verbose=False), log_evaluation(0)],
            )
        return mdl, f"refit_{best_name}_on_train_parquet ({type(exc).__name__})"


def summarize_by_fault(res_df: pd.DataFrame) -> pd.DataFrame:
    fault_df = res_df[res_df["fault"] != "normal"].copy()
    grp = (
        fault_df.groupby("fault", sort=True)
        .agg(
            runs=("run_id", "count"),
            pre_fault_false_alarms=("pre_fault_false_alarm", "sum"),
            outages_prevented=("outage_prevented", "sum"),
            median_ml_lead_sec=("ml_lead_before_failure_sec", "median"),
            median_reactive_ttr_sec=("reactive_total_time_to_recover_sec", "median"),
            median_proactive_ttr_sec=("proactive_total_time_to_recover_sec", "median"),
        )
        .reset_index()
    )
    all_row = pd.DataFrame([{
        "fault": "ALL_FAULTS",
        "runs": int(len(fault_df)),
        "pre_fault_false_alarms": int(fault_df["pre_fault_false_alarm"].sum()),
        "outages_prevented": int(fault_df["outage_prevented"].sum()),
        "median_ml_lead_sec": float(fault_df["ml_lead_before_failure_sec"].median()),
        "median_reactive_ttr_sec": float(fault_df["reactive_total_time_to_recover_sec"].median()),
        "median_proactive_ttr_sec": float(fault_df["proactive_total_time_to_recover_sec"].median()),
    }])
    return pd.concat([grp, all_row], ignore_index=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_cfg = json.loads((MODELS_DIR / "model_config.json").read_text(encoding="utf-8"))
    feature_cols = model_cfg["feature_cols"]
    threshold = float(model_cfg["binary_threshold"])

    bin_model, model_source = load_or_refit_binary_model(model_cfg, feature_cols)

    test_df = pd.read_parquet(DATA_DIR / "test.parquet").copy()
    manifest = pd.read_csv(MANIFEST_PATH).set_index("run_id")

    test_df["ml_prob"] = bin_model.predict_proba(test_df[feature_cols])[:, 1]
    test_df["ml_alert"] = (test_df["ml_prob"] >= threshold).astype(int)

    records_fixed = []
    records_unfixed_same_model = []

    for run_id, grp in test_df.groupby("run_id"):
        grp = grp.sort_values("timestamp_dt").reset_index(drop=True)
        fault = str(grp["fault_label"].iloc[0])
        stack = str(grp["stack"].iloc[0])

        # Old logic (from t=0 without checking fault_start_utc)
        streak_old = 0
        old_trigger_idx = None
        for idx, val in enumerate(grp["ml_alert"].tolist()):
            streak_old = streak_old + 1 if val == 1 else 0
            if streak_old >= 2:
                old_trigger_idx = idx
                break

        if fault == "normal":
            row_norm = {
                "run_id": run_id,
                "stack": stack,
                "fault": fault,
                "static_lead_time_sec": None,
                "ml_lead_before_failure_sec": None,
                "ml_false_alarm": old_trigger_idx is not None,
                "pre_fault_false_alarm": False,
                "reactive_total_time_to_recover_sec": None,
                "proactive_total_time_to_recover_sec": None,
                "reactive_outage_sec": 0.0,
                "proactive_outage_sec": RESTART_RECOVERY_SEC if old_trigger_idx is not None else 0.0,
                "outage_prevented": None,
            }
            records_fixed.append(row_norm)
            records_unfixed_same_model.append(row_norm.copy())
            continue

        fault_start_dt = pd.to_datetime(manifest.loc[run_id, "fault_start_utc"], utc=True)

        # Corrected logic: separate pre-fault (< fault_start_utc) from post-fault (>= fault_start_utc)
        streak_pre = 0
        streak_post = 0
        pre_fault_fa = False
        post_trigger_idx = None
        for idx, (val, ts_dt) in enumerate(zip(grp["ml_alert"].tolist(), grp["timestamp_dt"].tolist())):
            if ts_dt < fault_start_dt:
                streak_pre = streak_pre + 1 if val == 1 else 0
                if streak_pre >= 2:
                    pre_fault_fa = True
            else:
                streak_post = streak_post + 1 if val == 1 else 0
                if streak_post >= 2 and post_trigger_idx is None:
                    post_trigger_idx = idx

        static_lead = float(manifest.loc[run_id, "lead_time_sec"])

        for rec_list, trig_idx, pf_flag in [
            (records_fixed, post_trigger_idx, pre_fault_fa),
            (records_unfixed_same_model, old_trigger_idx, pre_fault_fa),
        ]:
            ml_lead = float(grp.loc[trig_idx, "time_to_failure_sec"]) if trig_idx is not None else 0.0
            reactive_mttr = static_lead + RESTART_RECOVERY_SEC
            proactive_mttr = (
                (static_lead - ml_lead) + RESTART_RECOVERY_SEC if trig_idx is not None else reactive_mttr
            )
            outage_prevented = (trig_idx is not None) and (ml_lead > RESTART_RECOVERY_SEC)
            rec_list.append({
                "run_id": run_id,
                "stack": stack,
                "fault": fault,
                "static_lead_time_sec": round(static_lead, 1),
                "ml_lead_before_failure_sec": round(ml_lead, 1),
                "ml_false_alarm": False,
                "pre_fault_false_alarm": pf_flag,
                "reactive_total_time_to_recover_sec": round(reactive_mttr, 1),
                "proactive_total_time_to_recover_sec": round(proactive_mttr, 1),
                "reactive_outage_sec": RESTART_RECOVERY_SEC,
                "proactive_outage_sec": 0.0 if outage_prevented else RESTART_RECOVERY_SEC,
                "outage_prevented": outage_prevented,
            })

    df_fixed = pd.DataFrame(records_fixed)
    df_unfixed_same = pd.DataFrame(records_unfixed_same_model)
    save_csv_lf(df_fixed, OUT_DIR / "mttr_comparison_fixed.csv")

    sum_fixed = summarize_by_fault(df_fixed)
    sum_unfixed_same = summarize_by_fault(df_unfixed_same)

    if OLD_MTTR_CSV.exists():
        old_raw = pd.read_csv(OLD_MTTR_CSV)
        old_raw["pre_fault_false_alarm"] = False
        sum_old_csv = summarize_by_fault(old_raw)
    else:
        sum_old_csv = sum_unfixed_same.copy()

    merged = sum_fixed.merge(
        sum_unfixed_same[["fault", "outages_prevented", "median_ml_lead_sec", "median_proactive_ttr_sec"]],
        on="fault",
        suffixes=("_fixed", "_unfixed_same_sklearn"),
    ).merge(
        sum_old_csv[["fault", "outages_prevented", "median_ml_lead_sec", "median_proactive_ttr_sec"]].rename(
            columns={
                "outages_prevented": "outages_prevented_old_csv",
                "median_ml_lead_sec": "median_ml_lead_sec_old_csv",
                "median_proactive_ttr_sec": "median_proactive_ttr_sec_old_csv",
            }
        ),
        on="fault",
    )
    merged["delta_lead_vs_unfixed_same_sklearn"] = (
        merged["median_ml_lead_sec_fixed"] - merged["median_ml_lead_sec_unfixed_same_sklearn"]
    ).round(2)
    merged["delta_lead_vs_old_csv"] = (
        merged["median_ml_lead_sec_fixed"] - merged["median_ml_lead_sec_old_csv"]
    ).round(2)
    merged["delta_proactive_ttr_vs_old_csv"] = (
        merged["median_proactive_ttr_sec_fixed"] - merged["median_proactive_ttr_sec_old_csv"]
    ).round(2)
    merged["model_source"] = model_source

    save_csv_lf(merged, OUT_DIR / "mttr_per_fault_comparison.csv")
    print(f"MTTR fixed complete ({model_source}). Pre-fault false alarms on test set: {int(df_fixed['pre_fault_false_alarm'].sum())}/14")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
