"""Retrain binary and multiclass guardrail models in Windows .venv and save to models_win/ (read-only on models/, data/, results/)."""

import datetime
import importlib.metadata
import json
import pickle
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*Unknown solver options: iprint.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
LINUX_MODELS_DIR = PROJECT_ROOT / "models"
LINUX_RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_WIN_DIR = PROJECT_ROOT / "models_win"


def write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized.encode("utf-8"))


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
            lead = float(alerts.iloc[0]["time_to_failure_sec"])
            detected_leads.append(lead)

    false_alarms = 0
    for rid in normal_runs:
        sub = df[df["run_id"] == rid]
        if (sub["pred"] == 1).any():
            false_alarms += 1

    return {
        "fault_runs_detected": f"{len(detected_leads)}/{len(fault_runs)}",
        "fault_runs_detected_num": len(detected_leads),
        "fault_runs_total": len(fault_runs),
        "normal_false_alarms": f"{false_alarms}/{len(normal_runs)}",
        "normal_false_alarms_num": false_alarms,
        "normal_runs_total": len(normal_runs),
        "median_ml_lead_sec": round(float(np.median(detected_leads)), 1) if detected_leads else None,
        "min_ml_lead_sec": round(float(np.min(detected_leads)), 1) if detected_leads else None,
    }


def collect_versions() -> dict[str, str]:
    pkgs = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "lightgbm", "imbalanced-learn"]
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for p in pkgs:
        try:
            info[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            info[p] = "not_installed"
    return info


def main() -> int:
    MODELS_WIN_DIR.mkdir(parents=True, exist_ok=True)

    linux_cfg = json.loads((LINUX_MODELS_DIR / "model_config.json").read_text(encoding="utf-8"))
    linux_comp = pd.read_csv(LINUX_RESULTS_DIR / "model_comparison.csv").set_index("model")

    meta = json.loads((DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    feature_cols = meta["feature_cols"]
    assert feature_cols == linux_cfg["feature_cols"], "Feature list mismatch vs models/model_config.json"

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

    # 2. Random Forest (same as models/model_config.json best_binary_model)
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

    rows = []
    best_name, best_pr_auc, best_thr, best_model = None, -1.0, 0.5, None
    metrics_by_name: dict[str, dict] = {}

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

        rec_dict = {
            "model": name,
            "val_threshold": thr,
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "test_f1": round(f1, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "fault_runs_detected": run_stats["fault_runs_detected"],
            "normal_false_alarms": run_stats["normal_false_alarms"],
            "median_ml_lead_sec": run_stats["median_ml_lead_sec"],
            "min_ml_lead_sec": run_stats["min_ml_lead_sec"],
        }
        rows.append(rec_dict)
        metrics_by_name[name] = {**rec_dict, **run_stats}

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_name = name
            best_thr = thr
            best_model = mdl

    comp_df = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
    write_lf(MODELS_WIN_DIR / "model_comparison_win.csv", comp_df.to_csv(index=False, lineterminator="\n"))

    # Retrain and save the exact binary model architecture used in models/model_config.json ("RandomForest")
    target_bin_name = str(linux_cfg["best_binary_model"])
    selected_model = models[target_bin_name]
    selected_thr = float(metrics_by_name[target_bin_name]["val_threshold"])

    print("=== Windows Retrained Binary Model Comparison (Test Set) ===")
    print(comp_df.to_string(index=False))

    with (MODELS_WIN_DIR / "lgbm_binary.pkl").open("wb") as f:
        pickle.dump(selected_model, f)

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
    mc_acc = float(accuracy_score(y_test_mc, mc_pred))
    mc_macro_f1 = float(f1_score(y_test_mc, mc_pred, average="macro", zero_division=0))

    print("\n=== Windows Retrained Multi-Class Fault Diagnosis (Test Set) ===")
    print(f"Accuracy={mc_acc:.4f}, Macro-F1={mc_macro_f1:.4f}")
    print(classification_report(y_test_mc, mc_pred, digits=4, zero_division=0))

    with (MODELS_WIN_DIR / "lgbm_multiclass.pkl").open("wb") as f:
        pickle.dump(mc_model, f)

    model_cfg_win = {
        "best_binary_model": target_bin_name,
        "binary_threshold": selected_thr,
        "feature_cols": feature_cols,
        "multiclass_classes": [str(c) for c in mc_model.classes_],
    }
    write_lf(MODELS_WIN_DIR / "model_config.json", json.dumps(model_cfg_win, indent=2) + "\n")

    # Verify round-trip unpickling in current .venv
    with (MODELS_WIN_DIR / "lgbm_binary.pkl").open("rb") as f:
        _ = pickle.load(f)
    with (MODELS_WIN_DIR / "lgbm_multiclass.pkl").open("rb") as f:
        _ = pickle.load(f)

    # Compare retrained binary model against original Linux model
    linux_best_name = str(linux_cfg["best_binary_model"])
    linux_best_thr = float(linux_cfg["binary_threshold"])
    linux_row = linux_comp.loc[linux_best_name]
    win_sel = metrics_by_name[target_bin_name]

    print(f"\n=== Side-by-Side Comparison: Linux ({linux_best_name}) vs. Windows ({target_bin_name}) ===")
    comparisons = [
        ("best_binary_model", linux_best_name, target_bin_name),
        ("val_threshold", linux_best_thr, selected_thr),
        ("test_roc_auc", float(linux_row["test_roc_auc"]), float(win_sel["test_roc_auc"])),
        ("test_pr_auc", float(linux_row["test_pr_auc"]), float(win_sel["test_pr_auc"])),
        ("test_f1", float(linux_row["test_f1"]), float(win_sel["test_f1"])),
        ("test_precision", float(linux_row["test_precision"]), float(win_sel["test_precision"])),
        ("test_recall", float(linux_row["test_recall"]), float(win_sel["test_recall"])),
        ("fault_runs_detected", str(linux_row["fault_runs_detected"]), str(win_sel["fault_runs_detected"])),
        ("normal_false_alarms", str(linux_row["normal_false_alarms"]), str(win_sel["normal_false_alarms"])),
        ("median_ml_lead_sec", float(linux_row["median_ml_lead_sec"]), float(win_sel["median_ml_lead_sec"])),
    ]
    for metric_name, old_val, new_val in comparisons:
        if isinstance(old_val, float) and isinstance(new_val, float):
            diff = new_val - old_val
            flag = " [|diff| > 0.02]" if abs(diff) > 0.02 else ""
            print(f"  {metric_name:22s} | Linux={old_val:8.4f} | Win={new_val:8.4f} | diff={diff:+8.4f}{flag}")
        else:
            print(f"  {metric_name:22s} | Linux={str(old_val):>8s} | Win={str(new_val):>8s}")

    # Write models_win/README.txt
    versions = collect_versions()
    today_str = datetime.date.today().isoformat()
    readme_lines = [
        "Windows Retrained Guardrail Models (models_win/)",
        "================================================",
        f"Date generated: {today_str}",
        "Generated by: scripts/train_models_win.py",
        "Source splits: data/processed/train.parquet, data/processed/val.parquet, data/processed/test.parquet (read-only)",
        "",
        "Saved artifacts:",
        f"  - model_config.json   (best_binary_model={target_bin_name}, binary_threshold={selected_thr}, 103 feature_cols)",
        f"  - lgbm_binary.pkl     ({target_bin_name} binary early-warning classifier)",
        "  - lgbm_multiclass.pkl (LGBMClassifier 4-class fault diagnosis model)",
        "",
        "Python and library versions used (.venv):",
        f"  - python:           {versions['python']}",
        f"  - platform:         {versions['platform']}",
        f"  - scikit-learn:     {versions['scikit-learn']}",
        f"  - lightgbm:         {versions['lightgbm']}",
        f"  - imbalanced-learn: {versions['imbalanced-learn']}",
        f"  - numpy:            {versions['numpy']}",
        f"  - pandas:           {versions['pandas']}",
        f"  - pyarrow:          {versions['pyarrow']}",
        f"  - scipy:            {versions['scipy']}",
        "",
    ]
    write_lf(MODELS_WIN_DIR / "README.txt", "\n".join(readme_lines))
    print(f"\nSaved retrained models, model_config.json, and README.txt to {Path('models_win').as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
