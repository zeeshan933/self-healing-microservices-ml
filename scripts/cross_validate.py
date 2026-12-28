#!/usr/bin/env python3
"""5-fold Stratified Group Cross-Validation across all 100 OK runs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    feature_cols = meta["feature_cols"]
    df = pd.read_parquet(DATA_DIR / "dataset_all.parquet")

    X = df[feature_cols]
    y = df["y_binary"].to_numpy()
    groups = df["run_id"].to_numpy()
    # Stratify by stack + fault at run level via StratifiedGroupKFold on y_binary
    sgkf = StratifiedGroupKFold(n_splits=5)

    specs = ["LogReg_Balanced", "RandomForest", "LightGBM_Weighted"]
    fold_rows = []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_te, y_te = X.iloc[te_idx], y[te_idx]
        df_te = df.iloc[te_idx].copy()
        pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

        models = {
            "LogReg_Balanced": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
            "RandomForest": RandomForestClassifier(
                n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "LightGBM_Weighted": LGBMClassifier(
                n_estimators=150, learning_rate=0.05, num_leaves=31,
                scale_pos_weight=pos_w, random_state=42, verbose=-1
            ),
        }

        for name in specs:
            mdl = models[name]
            mdl.fit(X_tr, y_tr)
            prob = mdl.predict_proba(X_te)[:, 1]
            thr = 0.40 if name == "LogReg_Balanced" else 0.17
            pred = (prob >= thr).astype(int)

            df_te["pred"] = pred
            fault_runs = df_te[df_te["fault_label"] != "normal"]["run_id"].unique()
            normal_runs = df_te[df_te["fault_label"] == "normal"]["run_id"].unique()

            detected, leads = 0, []
            for rid in fault_runs:
                sub = df_te[df_te["run_id"] == rid].sort_values("timestamp_dt")
                streak, hit_idx = 0, None
                for idx, val in enumerate(sub["pred"].tolist()):
                    streak = streak + 1 if val == 1 else 0
                    if streak >= 2:
                        hit_idx = idx
                        break
                if hit_idx is not None:
                    detected += 1
                    leads.append(float(sub.iloc[hit_idx]["time_to_failure_sec"]))

            false_alarms = 0
            for rid in normal_runs:
                sub = df_te[df_te["run_id"] == rid].sort_values("timestamp_dt")
                streak = 0
                for val in sub["pred"].tolist():
                    streak = streak + 1 if val == 1 else 0
                    if streak >= 2:
                        false_alarms += 1
                        break

            fold_rows.append({
                "fold": fold,
                "model": name,
                "roc_auc": roc_auc_score(y_te, prob),
                "pr_auc": average_precision_score(y_te, prob),
                "f1": f1_score(y_te, pred, zero_division=0),
                "fault_detected": detected,
                "fault_total": len(fault_runs),
                "normal_fa": false_alarms,
                "normal_total": len(normal_runs),
                "median_lead_sec": float(np.median(leads)) if leads else 0.0,
            })

    cv_df = pd.DataFrame(fold_rows)
    cv_df.to_csv(RESULTS_DIR / "cv_5fold_details.csv", index=False)

    summary = (
        cv_df.groupby("model")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            faults_detected=("fault_detected", "sum"),
            faults_total=("fault_total", "sum"),
            normal_fa=("normal_fa", "sum"),
            normal_total=("normal_total", "sum"),
            median_lead_sec=("median_lead_sec", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS_DIR / "cv_5fold_summary.csv", index=False)

    print("=== 5-Fold Stratified Group CV (All 100 Runs / 8,014 Rows) ===")
    for _, r in summary.iterrows():
        print(
            f"{r['model']:18s} | ROC-AUC={r['roc_auc_mean']:.4f}±{r['roc_auc_std']:.4f} | "
            f"PR-AUC={r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.4f} | "
            f"F1={r['f1_mean']:.4f}±{r['f1_std']:.4f} | "
            f"Detected={int(r['faults_detected'])}/{int(r['faults_total'])} | "
            f"FA={int(r['normal_fa'])}/{int(r['normal_total'])} | "
            f"Lead={r['median_lead_sec']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
