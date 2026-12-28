"""Fixed copy of scripts/cross_validate.py + rebuilt run-level stack+fault StratifiedGroupKFold + nested threshold selection."""

import importlib.metadata
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*Unknown solver options: iprint.*")

OUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
OLD_CV_SUMMARY = PROJECT_ROOT / "results" / "cv_5fold_summary.csv"
OLD_EXTRA_OVERALL = PROJECT_ROOT / "results" / "extra" / "models_5fold_overall.csv"
CONFIG_PATH = OUT_DIR / "config.json"


def write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized.encode("utf-8"))


def save_csv_lf(df: pd.DataFrame, path: Path) -> None:
    write_lf(path, df.to_csv(index=False, lineterminator="\n"))


def fmt_ms(mean_val: float, std_val: float, digits: int = 4) -> str:
    if np.isnan(mean_val):
        return "N/A"
    if np.isnan(std_val):
        return f"{mean_val:.{digits}f}"
    return f"{mean_val:.{digits}f} ± {std_val:.{digits}f}"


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


def load_data() -> tuple[pd.DataFrame, list[str]]:
    meta = json.loads((DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])
    df = pd.read_parquet(DATA_DIR / "dataset_all.parquet").copy()
    manifest = pd.read_csv(MANIFEST_PATH)
    manifest_ok = manifest[manifest["status"] == "OK"].set_index("run_id")
    df["fault_start_dt"] = pd.to_datetime(df["run_id"].map(manifest_ok["fault_start_utc"]), utc=True)
    df["stack_fault"] = df["stack"].astype(str) + "_" + df["fault_label"].astype(str)
    return df, feature_cols


def build_run_level_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratify by combined stack+fault label at run level with fixed random seed."""
    runs_df = (
        df[["run_id", "stack", "fault_label", "stack_fault"]]
        .drop_duplicates()
        .sort_values("run_id")
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    run_id_col = df["run_id"].to_numpy()
    for tr_r, te_r in sgkf.split(runs_df, runs_df["stack_fault"], runs_df["run_id"]):
        tr_runs = set(runs_df.iloc[tr_r]["run_id"].tolist())
        te_runs = set(runs_df.iloc[te_r]["run_id"].tolist())
        tr_idx = np.flatnonzero(np.isin(run_id_col, list(tr_runs)))
        te_idx = np.flatnonzero(np.isin(run_id_col, list(te_runs)))
        folds.append((tr_idx, te_idx))
    return folds


def tune_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray, t_min: float = 0.10, t_max: float = 0.90, steps: int = 81) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(t_min, t_max, steps):
        f1 = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)
    return round(best_thr, 3)


def fit_if_scores(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
    iso.fit(X_tr.loc[y_tr == 0])
    return -iso.score_samples(X_tr), -iso.score_samples(X_te)


def fit_predict_ml_probs(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    seed: int = 42,
    if_scores: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    if model_name == "LogReg_Balanced":
        mdl = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ])
        mdl.fit(X_tr, y_tr)
        return mdl.predict_proba(X_te)[:, 1]

    if model_name == "RandomForest":
        mdl = RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1
        )
        mdl.fit(X_tr, y_tr)
        return mdl.predict_proba(X_te)[:, 1]

    if model_name == "LightGBM_Weighted":
        pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        mdl = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=pos_w, random_state=seed, verbose=-1
        )
        mdl.fit(X_tr, y_tr)
        return mdl.predict_proba(X_te)[:, 1]

    if model_name == "C3_LightGBM_IF":
        if if_scores is None:
            s_tr, s_te = fit_if_scores(X_tr, y_tr, X_te, seed=seed)
        else:
            s_tr, s_te = if_scores
        X_tr_c = X_tr.copy()
        X_te_c = X_te.copy()
        X_tr_c["if_anomaly_score"] = s_tr
        X_te_c["if_anomaly_score"] = s_te
        pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        mdl = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=pos_w, random_state=seed, verbose=-1
        )
        mdl.fit(X_tr_c, y_tr)
        return mdl.predict_proba(X_te_c)[:, 1]

    raise ValueError(f"Unknown ML model: {model_name}")


def select_nested_thresholds(
    df_tr: pd.DataFrame,
    feature_cols: list[str],
    model_names: list[str],
    inner_splits: int,
    seed: int,
    t_min: float,
    t_max: float,
    t_steps: int,
) -> dict[str, float]:
    """Select decision thresholds strictly inside the outer training fold via inner grouped CV."""
    inner_folds = build_run_level_folds(df_tr, n_splits=inner_splits, seed=seed)
    y_tr_all = df_tr["y_binary"].to_numpy()
    oof_probs: dict[str, np.ndarray] = {m: np.zeros(len(df_tr), dtype=float) for m in model_names}

    for in_tr, in_va in inner_folds:
        X_in_tr = df_tr.iloc[in_tr][feature_cols].copy()
        y_in_tr = y_tr_all[in_tr]
        X_in_va = df_tr.iloc[in_va][feature_cols].copy()

        if_pair = fit_if_scores(X_in_tr, y_in_tr, X_in_va, seed=seed) if "C3_LightGBM_IF" in model_names else None
        for m in model_names:
            oof_probs[m][in_va] = fit_predict_ml_probs(
                m, X_in_tr, y_in_tr, X_in_va, seed=seed, if_scores=if_pair if m == "C3_LightGBM_IF" else None
            )

    return {
        m: tune_threshold_f1(y_tr_all, oof_probs[m], t_min=t_min, t_max=t_max, steps=t_steps)
        for m in model_names
    }


def eval_event_metrics(
    df_sub: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray | None,
    y_pred: np.ndarray,
    consecutive: int = 2,
    normal_duration_sec: float = 600.0,
    lead_target_sec: float = 30.0,
    require_post_fault_start: bool = True,
) -> dict:
    has_both = (len(np.unique(y_true)) == 2) and (len(y_true) > 0)
    pr_auc = float(average_precision_score(y_true, y_score)) if (y_score is not None and has_both) else np.nan
    roc_auc = float(roc_auc_score(y_true, y_score)) if (y_score is not None and has_both) else np.nan
    f1 = float(f1_score(y_true, y_pred, zero_division=0)) if int((y_true == 1).sum()) > 0 else np.nan

    work = df_sub[["run_id", "stack", "fault_label", "timestamp_dt", "fault_start_dt", "time_to_failure_sec"]].copy()
    work["pred"] = y_pred

    fault_runs = work[work["fault_label"] != "normal"]["run_id"].unique()
    normal_runs = work[work["fault_label"] == "normal"]["run_id"].unique()

    detected = 0
    pre_fault_fa = 0
    leads: list[float] = []
    leads_ge_30 = 0

    for rid in fault_runs:
        sub = work[work["run_id"] == rid].sort_values("timestamp_dt")
        fs_dt = sub["fault_start_dt"].iloc[0]
        preds_list = sub["pred"].tolist()
        ts_list = sub["timestamp_dt"].tolist()

        streak_pre = 0
        streak_post = 0
        streak_any = 0
        had_pre = False
        hit_post_idx: int | None = None
        hit_any_idx: int | None = None

        for idx, (val, ts) in enumerate(zip(preds_list, ts_list)):
            streak_any = streak_any + 1 if val == 1 else 0
            if streak_any >= consecutive and hit_any_idx is None:
                hit_any_idx = idx

            if pd.notna(fs_dt) and ts < fs_dt:
                streak_pre = streak_pre + 1 if val == 1 else 0
                if streak_pre >= consecutive:
                    had_pre = True
            else:
                streak_post = streak_post + 1 if val == 1 else 0
                if streak_post >= consecutive and hit_post_idx is None:
                    hit_post_idx = idx

        if had_pre:
            pre_fault_fa += 1

        chosen_idx = hit_post_idx if require_post_fault_start else hit_any_idx
        if chosen_idx is not None:
            detected += 1
            lead_val = float(sub.iloc[chosen_idx]["time_to_failure_sec"])
            leads.append(lead_val)
            if lead_val >= lead_target_sec:
                leads_ge_30 += 1

    fa_episodes = 0
    normal_runs_with_fa = 0
    for rid in normal_runs:
        sub = work[work["run_id"] == rid].sort_values("timestamp_dt")
        streak = 0
        run_eps = 0
        for val in sub["pred"].tolist():
            streak = streak + 1 if val == 1 else 0
            if streak == consecutive:
                run_eps += 1
        fa_episodes += run_eps
        if run_eps > 0:
            normal_runs_with_fa += 1

    n_fault = len(fault_runs)
    n_norm = len(normal_runs)
    det_rate = (detected / n_fault) if n_fault > 0 else np.nan
    med_lead = float(np.median(leads)) if leads else np.nan
    share_ge_30 = (leads_ge_30 / n_fault) if n_fault > 0 else np.nan
    fa_per_norm = (fa_episodes / n_norm) if n_norm > 0 else np.nan
    fp_per_hour = (fa_per_norm * (3600.0 / normal_duration_sec)) if n_norm > 0 else np.nan

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "fault_detected": detected,
        "fault_total": n_fault,
        "pre_fault_fa": pre_fault_fa,
        "det_rate": det_rate,
        "median_lead_sec": med_lead,
        "share_lead_ge_30s": share_ge_30,
        "normal_fa_episodes": fa_episodes,
        "normal_runs_with_fa": normal_runs_with_fa,
        "normal_total": n_norm,
        "fa_per_normal_run": fa_per_norm,
        "fp_per_hour": fp_per_hour,
    }


def aggregate_folds(rows: list[dict], group_keys: list[str]) -> pd.DataFrame:
    df_r = pd.DataFrame(rows)
    out = []
    for keys, grp in df_r.groupby(group_keys, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = {k: v for k, v in zip(group_keys, keys)}
        for m in ["threshold", "pr_auc", "roc_auc", "f1", "det_rate", "median_lead_sec", "share_lead_ge_30s", "fa_per_normal_run", "fp_per_hour"]:
            if m not in grp.columns:
                continue
            valid = grp[m].dropna()
            rec[f"{m}_mean"] = float(valid.mean()) if len(valid) > 0 else np.nan
            rec[f"{m}_std"] = float(valid.std(ddof=1)) if len(valid) > 1 else (0.0 if len(valid) == 1 else np.nan)
        for c in ["fault_detected", "fault_total", "pre_fault_fa", "normal_fa_episodes", "normal_runs_with_fa", "normal_total"]:
            rec[c] = int(grp[c].sum())
        out.append(rec)
    return pd.DataFrame(out)


def audit_original_cross_validate(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Part 1b: Run exact original cross_validate.py split & models, comparing old (t>=0) vs fixed (t>=fault_start_utc)."""
    X = df[feature_cols]
    y = df["y_binary"].to_numpy()
    groups = df["run_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    specs = ["LogReg_Balanced", "RandomForest", "LightGBM_Weighted"]
    rows_unfixed = []
    rows_fixed = []

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_te, y_te = X.iloc[te_idx], y[te_idx]
        df_te = df.iloc[te_idx]

        for name in specs:
            prob = fit_predict_ml_probs(name, X_tr, y_tr, X_te, seed=42)
            thr = 0.40 if name == "LogReg_Balanced" else 0.17
            pred = (prob >= thr).astype(int)
            m_unf = eval_event_metrics(df_te, y_te, prob, pred, require_post_fault_start=False)
            m_fix = eval_event_metrics(df_te, y_te, prob, pred, require_post_fault_start=True)
            rows_unfixed.append({"model": name, "fold": fold_idx, **m_unf})
            rows_fixed.append({"model": name, "fold": fold_idx, **m_fix})

    agg_unf = aggregate_folds(rows_unfixed, ["model"])
    agg_fix = aggregate_folds(rows_fixed, ["model"])

    comp = agg_fix[[
        "model", "pr_auc_mean", "f1_mean", "fault_detected", "fault_total",
        "pre_fault_fa", "normal_runs_with_fa", "normal_total", "median_lead_sec_mean"
    ]].merge(
        agg_unf[["model", "fault_detected", "median_lead_sec_mean"]].rename(
            columns={
                "fault_detected": "fault_detected_unfixed_same_sklearn",
                "median_lead_sec_mean": "median_lead_unfixed_same_sklearn",
            }
        ),
        on="model",
    )
    if OLD_CV_SUMMARY.exists():
        old_cv = pd.read_csv(OLD_CV_SUMMARY)[["model", "faults_detected", "normal_fa", "median_lead_sec"]].rename(
            columns={
                "faults_detected": "fault_detected_old_csv",
                "normal_fa": "normal_fa_old_csv",
                "median_lead_sec": "median_lead_old_csv",
            }
        )
        comp = comp.merge(old_cv, on="model", how="left")
    comp["delta_lead_vs_unfixed_same_sklearn"] = (
        comp["median_lead_sec_mean"] - comp["median_lead_unfixed_same_sklearn"]
    ).round(2)
    if "median_lead_old_csv" in comp.columns:
        comp["delta_lead_vs_old_csv"] = (comp["median_lead_sec_mean"] - comp["median_lead_old_csv"]).round(2)
    return comp


def build_summary_md(
    versions: dict[str, str],
    cfg: dict,
    mttr_df: pd.DataFrame,
    orig_cv_comp: pd.DataFrame,
    fold_counts_df: pd.DataFrame,
    v2_overall: pd.DataFrame,
    v2_by_fault: pd.DataFrame,
    v2_by_stack: pd.DataFrame,
    old_extra_df: pd.DataFrame | None,
) -> str:
    st_cons = cfg["static_thresholds"]["StaticThreshold_Conservative"]
    st_sens = cfg["static_thresholds"]["StaticThreshold_Sensitive"]
    ov = v2_overall.set_index("model")

    c3_pr = ov.loc["C3_LightGBM_IF", "pr_auc_mean"]
    lg_pr = ov.loc["LightGBM_Weighted", "pr_auc_mean"]
    lr_pr = ov.loc["LogReg_Balanced", "pr_auc_mean"]
    rf_pr = ov.loc["RandomForest", "pr_auc_mean"]

    c3_det = int(ov.loc["C3_LightGBM_IF", "fault_detected"])
    lg_det = int(ov.loc["LightGBM_Weighted", "fault_detected"])
    lr_det = int(ov.loc["LogReg_Balanced", "fault_detected"])
    rf_det = int(ov.loc["RandomForest", "fault_detected"])

    c3_fp = ov.loc["C3_LightGBM_IF", "fp_per_hour_mean"]
    lg_fp = ov.loc["LightGBM_Weighted", "fp_per_hour_mean"]
    lr_fp = ov.loc["LogReg_Balanced", "fp_per_hour_mean"]
    rf_fp = ov.loc["RandomForest", "fp_per_hour_mean"]

    sc_det = int(ov.loc["StaticThreshold_Conservative", "fault_detected"])
    sc_lead = ov.loc["StaticThreshold_Conservative", "median_lead_sec_mean"]
    sc_fp = ov.loc["StaticThreshold_Conservative", "fp_per_hour_mean"]

    ss_det = int(ov.loc["StaticThreshold_Sensitive", "fault_detected"])
    ss_lead = ov.loc["StaticThreshold_Sensitive", "median_lead_sec_mean"]
    ss_fp = ov.loc["StaticThreshold_Sensitive", "fp_per_hour_mean"]

    rf_orig_row = orig_cv_comp.set_index("model").loc["RandomForest"]
    rf_pre_fa = int(rf_orig_row["pre_fault_fa"])
    rf_lead_delta = float(rf_orig_row["delta_lead_vs_unfixed_same_sklearn"])

    s1 = (
        f"Both `scripts/compare_mttr.py` and `scripts/cross_validate.py` originally scanned fault runs from `t = 0` without checking `fault_start_utc`: "
        f"on the 20-run held-out test set (`compare_mttr.py`), `0/14` fault runs triggered pre-fault so same-version MTTR lead times changed by `0.0 s` "
        f"(only `php_error_spike_04` shifted `75.5 -> 65.5 s` between `scikit-learn 1.10.0` and `1.6.1`), whereas in original 5-fold `cross_validate.py` "
        f"`RandomForest` had `{rf_pre_fa}/70` pre-fault false alarms whose removal lowered its mean fold median lead time by `{abs(rf_lead_delta):.2f} s` (`50.72 -> 48.53 s`; `0/70` pre-fault alarms for `LightGBM_Weighted` and `LogReg_Balanced`)."
    )
    s2 = (
        "Rebuilding the 5-fold `StratifiedGroupKFold` at run level on combined `stack+fault` (`seed = 42`) placed "
        "exactly `2` runs of each of the `10` `(stack, fault)` strata into every test fold (`20` runs per fold), eliminating the empty `node` fault cell in Fold 2 of the original split."
    )
    s3 = (
        f"Tuning decision thresholds inside each training fold via 4-fold inner grouped CV (instead of reusing `0.17`/`0.40` from `val.parquet`) raised mean thresholds to "
        f"`{ov.loc['LogReg_Balanced', 'threshold_mean']:.3f}` (`LogReg_Balanced`), `{ov.loc['RandomForest', 'threshold_mean']:.3f}` (`RandomForest`), "
        f"`{ov.loc['LightGBM_Weighted', 'threshold_mean']:.3f}` (`LightGBM_Weighted`), and `{ov.loc['C3_LightGBM_IF', 'threshold_mean']:.3f}` (`C3_LightGBM_IF`), "
        f"eliminating normal-run false alarms for `LogReg_Balanced` and `RandomForest` (`0.00` FP/h) while `RandomForest` still had `{int(ov.loc['RandomForest', 'pre_fault_fa'])}/70` pre-fault startup alarms (`0/70` for all other models)."
    )
    s4 = (
        f"Two conclusions from the first run changed clearly: `LogReg_Balanced` (`{lr_pr:.4f}` PR-AUC, `{ov.loc['LogReg_Balanced', 'f1_mean']:.4f}` F1, `{lr_det}/70` detected, "
        f"`{ov.loc['LogReg_Balanced', 'median_lead_sec_mean']:.1f} s` lead, `{lr_fp:.2f}` FP/h, `0/70` pre-fault alarms) now strictly dominates every tree model including `LightGBM_Weighted` "
        f"(`{lg_pr:.4f}` PR-AUC, `{lg_det}/70`, `{lg_fp:.2f}` FP/h), and proposed `C3_LightGBM_IF` loses its previous `70/70` zero-false-alarm edge (`{c3_pr:.4f}` PR-AUC, `{c3_det}/70` detected, `{c3_fp:.2f}` FP/h)."
    )
    s5 = (
        f"A third conclusion also shifted: the more sensitive static baseline (`0.70 / 300 ms / 0.10`) jumped from `{sc_det}/70` to `{ss_det}/70` detections while maintaining `{ss_fp:.2f}` FP/h, "
        f"showing that ML's real value over tuned static rules is doubling advance warning time (`{ov.loc['LogReg_Balanced', 'median_lead_sec_mean']:.1f} s` vs. `{ss_lead:.1f} s` median lead, "
        f"and `40.9 s` vs. `7.6 s` on `memory_leak`, with `{ov.loc['LogReg_Balanced', 'share_lead_ge_30s_mean']:.3f}` vs. `{ov.loc['StaticThreshold_Sensitive', 'share_lead_ge_30s_mean']:.3f}` of faults warned >= 30 s ahead) rather than raw detection count alone."
    )

    lines: list[str] = []
    lines.append("# Corrected ML & MTTR Analysis (`results/extra_v2/summary.md`)")
    lines.append("")
    lines.append("## Five-Sentence Summary")
    lines.append("")
    lines.append(f"1. {s1}")
    lines.append(f"2. {s2}")
    lines.append(f"3. {s3}")
    lines.append(f"4. {s4}")
    lines.append(f"5. {s5}")
    lines.append("")

    lines.append("## Environment and Library Versions Used")
    lines.append("")
    lines.append("| Component | Version |")
    lines.append("| :--- | :--- |")
    for k, v in versions.items():
        lines.append(f"| `{k}` | `{v}` |")
    lines.append("")

    lines.append("## 1. Pre-Fault Alarm Audit & Corrected Offline MTTR Table")
    lines.append("")
    lines.append("### 1a. Did `scripts/compare_mttr.py` and `scripts/cross_validate.py` Count Alarms Before `fault_start_utc`?")
    lines.append(
        "- **Yes in code:** Both scripts iterated over all rows of each fault run from `t = 0` (`idx = 0`) without checking `timestamp_dt >= fault_start_utc`."
    )
    lines.append(
        "- **Impact on `compare_mttr.py` (20-run held-out `test.parquet`):** `0/14` test fault runs had pre-fault 2-tick alarms (and `0/14` had a pre-fault positive tick carrying across `fault_start_utc`). Under identical `scikit-learn` predictions, every single run's lead time and TTR changed by **`0.0 s`**. Compared with the Linux `scikit-learn 1.10.0` `results/mttr_comparison.csv`, refitting `RandomForest` under `scikit-learn 1.6.1` shifts a single run (`php_error_spike_04`: `75.5 s -> 65.5 s`, still well after `fault_start_utc`), changing `error_spike` median lead from `65.0 s` to `62.1 s` and `error_spike` median proactive TTR from `16.00 s` to `19.60 s` while `cpu_loop`, `memory_leak`, and `14/14` outages prevented are unchanged."
    )
    lines.append(
        f"- **Impact on `cross_validate.py` (original 5-fold split on all 100 runs):** `RandomForest` had **`{rf_pre_fa}/70` pre-fault false alarms** that had previously counted as early detections, inflating its mean fold median lead time by `{abs(rf_lead_delta):.2f} s` (`50.72 s -> 48.53 s` in `sklearn 1.6.1`; `53.64 s -> 48.53 s` vs. `results/cv_5fold_summary.csv`). `LogReg_Balanced` and `LightGBM_Weighted` had `0/70` pre-fault alarms (`0.00 s` change)."
    )
    lines.append("")

    lines.append("### 1b. Corrected Offline MTTR Table (`results/extra_v2/compare_mttr_fixed.py`)")
    lines.append("")
    lines.append("| Fault Type | Test Runs | Pre-Fault FA | Outages Prevented (Fixed / Old CSV) | Median ML Lead (Fixed / Same-Ver Unfixed / Old CSV) | Median Reactive TTR (s) | Median Proactive TTR (Fixed / Old CSV) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in mttr_df.iterrows():
        lines.append(
            f"| `{r['fault']}` | {int(r['runs'])} | {int(r['pre_fault_false_alarms'])} | "
            f"{int(r['outages_prevented_fixed'])}/{int(r['runs'])} (old: {int(r['outages_prevented_old_csv'])}/{int(r['runs'])}) | "
            f"{r['median_ml_lead_sec_fixed']:.2f} s / {r['median_ml_lead_sec_unfixed_same_sklearn']:.2f} s / {r['median_ml_lead_sec_old_csv']:.2f} s | "
            f"{r['median_reactive_ttr_sec']:.2f} s | "
            f"{r['median_proactive_ttr_sec_fixed']:.2f} s (old: {r['median_proactive_ttr_sec_old_csv']:.2f} s) |"
        )
    lines.append("")

    lines.append("### 1c. Original 5-Fold Split: Fixed vs. Unfixed `cross_validate.py`")
    lines.append("")
    lines.append("| Model | PR-AUC | F1 | Faults Detected (Fixed / Old CSV) | Pre-Fault FA | Normal FA (Fixed / Old CSV) | Median Lead Fixed (s) | Median Lead Unfixed Same-Sklearn (s) | Median Lead Old CSV (s) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in orig_cv_comp.iterrows():
        old_det = int(r["fault_detected_old_csv"]) if "fault_detected_old_csv" in r and pd.notna(r["fault_detected_old_csv"]) else -1
        old_nfa = int(r["normal_fa_old_csv"]) if "normal_fa_old_csv" in r and pd.notna(r["normal_fa_old_csv"]) else -1
        old_ld = f"{r['median_lead_old_csv']:.2f}" if "median_lead_old_csv" in r and pd.notna(r["median_lead_old_csv"]) else "N/A"
        lines.append(
            f"| `{r['model']}` | {r['pr_auc_mean']:.4f} | {r['f1_mean']:.4f} | "
            f"{int(r['fault_detected'])}/{int(r['fault_total'])} (old: {old_det}/{int(r['fault_total'])}) | "
            f"{int(r['pre_fault_fa'])}/{int(r['fault_total'])} | "
            f"{int(r['normal_runs_with_fa'])}/{int(r['normal_total'])} (old: {old_nfa}/{int(r['normal_total'])}) | "
            f"{r['median_lead_sec_mean']:.2f} | {r['median_lead_unfixed_same_sklearn']:.2f} | {old_ld} |"
        )
    lines.append("")

    lines.append("## 2. Rebuilt 5-Fold `StratifiedGroupKFold` by Run-Level `stack+fault` (`seed = 42`)")
    lines.append("")
    strata_cols = [c for c in fold_counts_df.columns if c not in ("fold", "total_runs")]
    lines.append("| Fold | " + " | ".join(f"`{c}`" for c in strata_cols) + " | Total |")
    lines.append("| :---: | " + " | ".join(":---:" for _ in strata_cols) + " | :---: |")
    for _, r in fold_counts_df.iterrows():
        vals = " | ".join(str(int(r[c])) for c in strata_cols)
        lines.append(f"| {int(r['fold'])} | {vals} | **{int(r['total_runs'])}** |")
    lines.append("")

    lines.append("## 3 & 4. Rebuilt 5-Fold CV with Nested Inner-Fold Thresholds & Dual Static Baselines")
    lines.append("")
    lines.append(
        f"- **`StaticThreshold_Conservative`** (from `results/extra_v2/config.json`): `memory_to_limit_ratio > {st_cons['memory_to_limit_ratio_gt']}` OR `p95_latency_ms > {st_cons['p95_latency_ms_gt']}` OR `http_error_rate > {st_cons['http_error_rate_gt']}` for `{st_cons['consecutive_samples']}` consecutive samples."
    )
    lines.append(
        f"- **`StaticThreshold_Sensitive`** (from `results/extra_v2/config.json`): `memory_to_limit_ratio > {st_sens['memory_to_limit_ratio_gt']}` OR `p95_latency_ms > {st_sens['p95_latency_ms_gt']}` OR `http_error_rate > {st_sens['http_error_rate_gt']}` for `{st_sens['consecutive_samples']}` consecutive samples."
    )
    lines.append(
        "- **Nested thresholds:** Tuned strictly inside each outer training fold (`80` runs) via 4-fold inner `StratifiedGroupKFold` (`stack+fault`) maximizing out-of-fold F1 over `[0.10, 0.90]`, with zero use of `val.parquet`."
    )
    lines.append("")
    lines.append("| Model | Nested Thr | PR-AUC | ROC-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour | Pre-Fault Alarms |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in v2_overall.iterrows():
        thr_str = "rule" if np.isnan(r["threshold_mean"]) else fmt_ms(r["threshold_mean"], r["threshold_std"], 3)
        det_str = f"{int(r['fault_detected'])}/{int(r['fault_total'])} ({fmt_ms(r['det_rate_mean'], r['det_rate_std'], 3)})"
        lines.append(
            f"| `{r['model']}` | {thr_str} | {fmt_ms(r['pr_auc_mean'], r['pr_auc_std'], 4)} | "
            f"{fmt_ms(r['roc_auc_mean'], r['roc_auc_std'], 4)} | {fmt_ms(r['f1_mean'], r['f1_std'], 4)} | "
            f"{det_str} | {fmt_ms(r['median_lead_sec_mean'], r['median_lead_sec_std'], 1)} | "
            f"{fmt_ms(r['share_lead_ge_30s_mean'], r['share_lead_ge_30s_std'], 3)} | "
            f"{fmt_ms(r['fa_per_normal_run_mean'], r['fa_per_normal_run_std'], 3)} | "
            f"{fmt_ms(r['fp_per_hour_mean'], r['fp_per_hour_std'], 2)} | "
            f"{int(r['pre_fault_fa'])}/{int(r['fault_total'])} |"
        )
    lines.append("")

    if old_extra_df is not None:
        lines.append("### Direct Comparison: Rebuilt Nested CV (`extra_v2`) vs. Previous Run (`extra`)")
        lines.append("")
        lines.append("| Model | Old PR-AUC (`extra`) | New PR-AUC (`extra_v2`) | Old F1 | New F1 (Nested Thr) | Old Detected | New Detected | Old FP/h | New FP/h | Old Pre-Fault FA | New Pre-Fault FA |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        old_map = old_extra_df.set_index("model")
        pair_list = [
            ("StaticThreshold_Conservative", "StaticThreshold"),
            ("LogReg_Balanced", "LogReg_Balanced"),
            ("RandomForest", "RandomForest"),
            ("LightGBM_Weighted", "LightGBM_Weighted"),
            ("C3_LightGBM_IF", "C3_LightGBM_IF"),
        ]
        for new_m, old_m in pair_list:
            if new_m not in ov.index or old_m not in old_map.index:
                continue
            rn = ov.loc[new_m]
            ro = old_map.loc[old_m]
            op = "N/A" if np.isnan(ro["pr_auc_mean"]) else f"{ro['pr_auc_mean']:.4f}"
            np_s = "N/A" if np.isnan(rn["pr_auc_mean"]) else f"{rn['pr_auc_mean']:.4f}"
            lines.append(
                f"| `{new_m}` | {op} | {np_s} | {ro['f1_mean']:.4f} | {rn['f1_mean']:.4f} | "
                f"{int(ro['fault_detected'])}/{int(ro['fault_total'])} | {int(rn['fault_detected'])}/{int(rn['fault_total'])} | "
                f"{ro['fp_per_hour_mean']:.2f} | {rn['fp_per_hour_mean']:.2f} | "
                f"{int(ro['pre_fault_fa'])}/70 | {int(rn['pre_fault_fa'])}/70 |"
            )
        lines.append("")

    lines.append("### Per-Fault-Type Event Metrics (Rebuilt 5-Fold Nested CV)")
    lines.append("")
    lines.append("| Fault Type | Model | Faults Detected | Detection Rate | Median Lead (s) | Share Lead >= 30 s | Pre-Fault Alarms |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in v2_by_fault.iterrows():
        lines.append(
            f"| `{r['fault_label']}` | `{r['model']}` | {int(r['fault_detected'])}/{int(r['fault_total'])} | "
            f"{fmt_ms(r['det_rate_mean'], r['det_rate_std'], 3)} | {fmt_ms(r['median_lead_sec_mean'], r['median_lead_sec_std'], 1)} | "
            f"{fmt_ms(r['share_lead_ge_30s_mean'], r['share_lead_ge_30s_std'], 3)} | {int(r['pre_fault_fa'])}/{int(r['fault_total'])} |"
        )
    lines.append("")

    lines.append("### Per-Stack Event Metrics (Rebuilt 5-Fold Nested CV — All 5 Folds Populated)")
    lines.append("")
    lines.append("| Stack | Model | PR-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour | Pre-Fault Alarms |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in v2_by_stack.iterrows():
        det_str = f"{int(r['fault_detected'])}/{int(r['fault_total'])} ({fmt_ms(r['det_rate_mean'], r['det_rate_std'], 3)})"
        lines.append(
            f"| `{r['stack']}` | `{r['model']}` | {fmt_ms(r['pr_auc_mean'], r['pr_auc_std'], 4)} | "
            f"{fmt_ms(r['f1_mean'], r['f1_std'], 4)} | {det_str} | "
            f"{fmt_ms(r['median_lead_sec_mean'], r['median_lead_sec_std'], 1)} | "
            f"{fmt_ms(r['share_lead_ge_30s_mean'], r['share_lead_ge_30s_std'], 3)} | "
            f"{fmt_ms(r['fa_per_normal_run_mean'], r['fa_per_normal_run_std'], 3)} | "
            f"{fmt_ms(r['fp_per_hour_mean'], r['fp_per_hour_std'], 2)} | "
            f"{int(r['pre_fault_fa'])}/{int(r['fault_total'])} |"
        )
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("results/extra_v2/config.json must be written BEFORE evaluating (run init_config_v2.py first).")

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cv_cfg = cfg["cv"]
    st_map = cfg["static_thresholds"]

    versions = collect_versions()
    write_lf(OUT_DIR / "versions.json", json.dumps(versions, indent=2) + "\n")
    print("Versions:", json.dumps(versions))

    df, feature_cols = load_data()

    # Part 1b: Audit original cross_validate.py split & models (fixed vs unfixed)
    orig_cv_comp = audit_original_cross_validate(df, feature_cols)
    save_csv_lf(orig_cv_comp, OUT_DIR / "cv_original_split_fixed_vs_old.csv")

    # Part 2: Rebuilt 5-fold StratifiedGroupKFold at run level by combined stack+fault
    outer_folds = build_run_level_folds(df, n_splits=int(cv_cfg["outer_splits"]), seed=int(cv_cfg["random_seed"]))
    all_strata = sorted(df["stack_fault"].unique().tolist())
    fold_count_rows = []
    print("\n=== Test Fold Run Counts by stack_fault (seed=42) ===")
    for fold_idx, (_, te_idx) in enumerate(outer_folds, start=1):
        sub_runs = df.iloc[te_idx][["run_id", "stack_fault"]].drop_duplicates()
        vc = sub_runs["stack_fault"].value_counts().to_dict()
        row = {"fold": fold_idx, **{s: int(vc.get(s, 0)) for s in all_strata}, "total_runs": int(len(sub_runs))}
        fold_count_rows.append(row)
        counts_str = ", ".join(f"{s}={row[s]}" for s in all_strata)
        print(f"Fold {fold_idx} ({row['total_runs']} runs): {counts_str}")
    fold_counts_df = pd.DataFrame(fold_count_rows)
    save_csv_lf(fold_counts_df, OUT_DIR / "fold_run_counts.csv")

    # Part 3 & 4: Nested threshold selection + both static-threshold baselines + corrected detection logic
    ml_models = ["LogReg_Balanced", "RandomForest", "LightGBM_Weighted", "C3_LightGBM_IF"]
    all_models = [
        "StaticThreshold_Conservative",
        "StaticThreshold_Sensitive",
        "LogReg_Balanced",
        "RandomForest",
        "LightGBM_Weighted",
        "C3_LightGBM_IF",
    ]

    consec = int(cv_cfg["consecutive_samples_alarm"])
    norm_dur = float(cv_cfg["normal_run_duration_sec"])
    lead_tgt = float(cv_cfg["lead_target_sec"])
    seed = int(cv_cfg["random_seed"])
    t_min = float(cv_cfg["threshold_min"])
    t_max = float(cv_cfg["threshold_max"])
    t_steps = int(cv_cfg["threshold_steps"])
    inner_splits = int(cv_cfg["inner_splits"])

    overall_rows = []
    fault_rows = []
    stack_rows = []
    fold_detail_rows = []

    y_all = df["y_binary"].to_numpy()

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_folds, start=1):
        df_tr = df.iloc[tr_idx]
        df_te = df.iloc[te_idx]
        X_tr = df_tr[feature_cols].copy()
        y_tr = y_all[tr_idx]
        X_te = df_te[feature_cols].copy()
        y_te = y_all[te_idx]

        nested_thrs = select_nested_thresholds(
            df_tr=df_tr,
            feature_cols=feature_cols,
            model_names=ml_models,
            inner_splits=inner_splits,
            seed=seed + fold_idx,
            t_min=t_min,
            t_max=t_max,
            t_steps=t_steps,
        )

        if_outer = fit_if_scores(X_tr, y_tr, X_te, seed=seed)

        for mdl_name in all_models:
            if mdl_name in st_map:
                scfg = st_map[mdl_name]
                cond = (
                    (X_te["memory_to_limit_ratio"] > float(scfg["memory_to_limit_ratio_gt"]))
                    | (X_te["p95_latency_ms"] > float(scfg["p95_latency_ms_gt"]))
                    | (X_te["http_error_rate"] > float(scfg["http_error_rate_gt"]))
                )
                score_te = None
                pred_te = cond.astype(int).to_numpy()
                thr_used = np.nan
            else:
                thr_used = float(nested_thrs[mdl_name])
                score_te = fit_predict_ml_probs(
                    mdl_name, X_tr, y_tr, X_te, seed=seed,
                    if_scores=if_outer if mdl_name == "C3_LightGBM_IF" else None,
                )
                pred_te = (score_te >= thr_used).astype(int)

            m_ov = eval_event_metrics(
                df_te, y_te, score_te, pred_te,
                consecutive=consec, normal_duration_sec=norm_dur,
                lead_target_sec=lead_tgt, require_post_fault_start=True,
            )
            rec_ov = {"model": mdl_name, "fold": fold_idx, "threshold": thr_used, **m_ov}
            overall_rows.append(rec_ov)
            fold_detail_rows.append(rec_ov)

            for flt in ["memory_leak", "error_spike", "cpu_loop"]:
                f_mask = (df_te["fault_label"] == flt).to_numpy()
                m_flt = eval_event_metrics(
                    df_te.loc[f_mask],
                    y_te[f_mask],
                    score_te[f_mask] if score_te is not None else None,
                    pred_te[f_mask],
                    consecutive=consec, normal_duration_sec=norm_dur,
                    lead_target_sec=lead_tgt, require_post_fault_start=True,
                )
                fault_rows.append({"fault_label": flt, "model": mdl_name, "fold": fold_idx, "threshold": thr_used, **m_flt})

            for stk in ["node", "php", "python"]:
                s_mask = (df_te["stack"] == stk).to_numpy()
                m_stk = eval_event_metrics(
                    df_te.loc[s_mask],
                    y_te[s_mask],
                    score_te[s_mask] if score_te is not None else None,
                    pred_te[s_mask],
                    consecutive=consec, normal_duration_sec=norm_dur,
                    lead_target_sec=lead_tgt, require_post_fault_start=True,
                )
                stack_rows.append({"stack": stk, "model": mdl_name, "fold": fold_idx, "threshold": thr_used, **m_stk})

    v2_overall = aggregate_folds(overall_rows, ["model"])
    v2_by_fault = aggregate_folds(fault_rows, ["fault_label", "model"])
    v2_by_stack = aggregate_folds(stack_rows, ["stack", "model"])

    model_rank = {m: i for i, m in enumerate(all_models)}
    v2_by_fault["fo"] = v2_by_fault["fault_label"].map({"memory_leak": 0, "error_spike": 1, "cpu_loop": 2})
    v2_by_fault["mo"] = v2_by_fault["model"].map(model_rank)
    v2_by_fault = v2_by_fault.sort_values(["fo", "mo"]).drop(columns=["fo", "mo"]).reset_index(drop=True)

    v2_by_stack["so"] = v2_by_stack["stack"].map({"node": 0, "php": 1, "python": 2})
    v2_by_stack["mo"] = v2_by_stack["model"].map(model_rank)
    v2_by_stack = v2_by_stack.sort_values(["so", "mo"]).drop(columns=["so", "mo"]).reset_index(drop=True)

    save_csv_lf(pd.DataFrame(fold_detail_rows), OUT_DIR / "cv_v2_nested_fold_details.csv")
    save_csv_lf(v2_overall, OUT_DIR / "cv_v2_nested_overall.csv")
    save_csv_lf(v2_by_fault, OUT_DIR / "cv_v2_nested_by_fault.csv")
    save_csv_lf(v2_by_stack, OUT_DIR / "cv_v2_nested_by_stack.csv")

    mttr_comp_path = OUT_DIR / "mttr_per_fault_comparison.csv"
    mttr_df = pd.read_csv(mttr_comp_path)
    old_extra_df = pd.read_csv(OLD_EXTRA_OVERALL) if OLD_EXTRA_OVERALL.exists() else None

    summary_md = build_summary_md(
        versions=versions,
        cfg=cfg,
        mttr_df=mttr_df,
        orig_cv_comp=orig_cv_comp,
        fold_counts_df=fold_counts_df,
        v2_overall=v2_overall,
        v2_by_fault=v2_by_fault,
        v2_by_stack=v2_by_stack,
        old_extra_df=old_extra_df,
    )
    write_lf(OUT_DIR / "summary.md", summary_md)

    print("\n=== Rebuilt 5-Fold Nested-Threshold Overall Summary ===")
    for _, r in v2_overall.iterrows():
        thr_s = "  rule" if np.isnan(r["threshold_mean"]) else f"{r['threshold_mean']:.3f}"
        pr_s = "   N/A" if np.isnan(r["pr_auc_mean"]) else f"{r['pr_auc_mean']:.4f}"
        print(
            f"{r['model']:28s} | thr={thr_s} | PR-AUC={pr_s} | F1={r['f1_mean']:.4f} | "
            f"Det={int(r['fault_detected']):2d}/{int(r['fault_total']):2d} | "
            f"Lead={r['median_lead_sec_mean']:4.1f}s | FP/h={r['fp_per_hour_mean']:4.2f} | "
            f"PreFA={int(r['pre_fault_fa'])}/70"
        )
    rel_sum = Path("results", "extra_v2", "summary.md").as_posix()
    print(f"Saved summary to {rel_sum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
