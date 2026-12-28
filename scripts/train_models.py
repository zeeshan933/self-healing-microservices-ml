#!/usr/bin/env python3
"""Step 5: Train, tune, evaluate ML models and compute SHAP explanations."""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 3)


def eval_run_level(df_test: pd.DataFrame, y_prob: np.ndarray, thr: float) -> dict:
    df = df_test[["run_id", "fault_label", "y_binary", "time_to_failure_sec"]].copy()
    df["pred"] = (y_prob >= thr).astype(int)

    fault_runs = df[df["fault_label"] != "normal"]["run_id"].unique()
    normal_runs = df[df["fault_label"] == "normal"]["run_id"].unique()

    detected_leads: list[float] = []
    for rid in fault_runs:
        sub = df[df["run_id"] == rid]
        alerts = sub[sub["pred"] == 1]
        if not alerts.empty:
            # First alert's time_to_failure_sec is the ML lead time before failure
            lead = float(alerts.iloc[0]["time_to_failure_sec"])
            detected_leads.append(lead)

    false_alarms = 0
    for rid in normal_runs:
        sub = df[df["run_id"] == rid]
        if (sub["pred"] == 1).any():
            false_alarms += 1

    return {
        "fault_runs_detected": f"{len(detected_leads)}/{len(fault_runs)}",
        "normal_false_alarms": f"{false_alarms}/{len(normal_runs)}",
        "median_ml_lead_sec": round(float(np.median(detected_leads)), 1) if detected_leads else None,
        "min_ml_lead_sec": round(float(np.min(detected_leads)), 1) if detected_leads else None,
    }


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    feature_cols = meta["feature_cols"]

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train, y_train = train_df[feature_cols], train_df["y_binary"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["y_binary"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["y_binary"].to_numpy()

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    models: dict[str, object] = {}

    # 1. Logistic Regression (baseline)
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr.fit(X_train, y_train)
    models["LogReg_Balanced"] = lr

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["RandomForest"] = rf

    # 3. LightGBM (weighted)
    lgbm = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=5000,
        scale_pos_weight=pos_weight,
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(30, verbose=False), log_evaluation(0)],
    )
    models["LightGBM_Weighted"] = lgbm

    # 4. LightGBM + SMOTE (on train only)
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    lgbm_sm = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    lgbm_sm.fit(
        X_train_sm,
        y_train_sm,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(30, verbose=False), log_evaluation(0)],
    )
    models["LightGBM_SMOTE"] = lgbm_sm

    # Evaluate all binary models
    rows = []
    best_name, best_pr_auc, best_thr, best_model = None, -1.0, 0.5, None
    for name, mdl in models.items():
        val_prob = mdl.predict_proba(X_val)[:, 1]
        thr = tune_threshold(y_val, val_prob)
        test_prob = mdl.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= thr).astype(int)

        pr_auc = float(average_precision_score(y_test, test_prob))
        roc_auc = float(roc_auc_score(y_test, test_prob))
        f1 = float(f1_score(y_test, test_pred, zero_division=0))
        prec = float(precision_score(y_test, test_pred, zero_division=0))
        rec = float(recall_score(y_test, test_pred, zero_division=0))
        run_stats = eval_run_level(test_df, test_prob, thr)

        rows.append({
            "model": name,
            "val_threshold": thr,
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "test_f1": round(f1, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            **run_stats,
        })
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_name = name
            best_thr = thr
            best_model = mdl

    comp_df = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    print("=== Binary Early-Warning Model Comparison (Test Set) ===")
    print(comp_df.to_string(index=False))

    # Save best binary model
    with (MODELS_DIR / "lgbm_binary.pkl").open("wb") as f:
        pickle.dump(best_model, f)

    # 5. Multi-class Fault Diagnosis (LightGBM)
    y_train_mc = train_df["y_fault_class"]
    y_val_mc = val_df["y_fault_class"]
    y_test_mc = test_df["y_fault_class"]

    mc_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    mc_model.fit(
        X_train,
        y_train_mc,
        eval_set=[(X_val, y_val_mc)],
        callbacks=[early_stopping(30, verbose=False), log_evaluation(0)],
    )
    mc_pred = mc_model.predict(X_test)
    print("\n=== Multi-Class Fault Diagnosis (Test Set) ===")
    print(classification_report(y_test_mc, mc_pred, digits=4, zero_division=0))

    with (MODELS_DIR / "lgbm_multiclass.pkl").open("wb") as f:
        pickle.dump(mc_model, f)

    # Save model config
    model_cfg = {
        "best_binary_model": best_name,
        "binary_threshold": best_thr,
        "feature_cols": feature_cols,
        "multiclass_classes": list(mc_model.classes_),
    }
    (MODELS_DIR / "model_config.json").write_text(json.dumps(model_cfg, indent=2) + "\n", encoding="utf-8")

    # 6. SHAP Explainability on LightGBM_Weighted
    explainer = shap.TreeExplainer(lgbm)
    shap_vals = explainer.shap_values(X_test)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.head(20).to_csv(RESULTS_DIR / "shap_top_features.csv", index=False)

    print("\n=== Top 10 SHAP Features (LightGBM_Weighted) ===")
    print(shap_df.head(10).to_string(index=False))

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_test, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary.png", dpi=150)
    plt.close()

    print(f"\nSaved models to {MODELS_DIR} and results to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
