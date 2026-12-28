# Corrected ML & MTTR Analysis (`results/extra_v2/summary.md`)

## Five-Sentence Summary

1. Both `scripts/compare_mttr.py` and `scripts/cross_validate.py` originally scanned fault runs from `t = 0` without checking `fault_start_utc`: on the 20-run held-out test set (`compare_mttr.py`), `0/14` fault runs triggered pre-fault so same-version MTTR lead times changed by `0.0 s` (only `php_error_spike_04` shifted `75.5 -> 65.5 s` between `scikit-learn 1.10.0` and `1.6.1`), whereas in original 5-fold `cross_validate.py` `RandomForest` had `3/70` pre-fault false alarms whose removal lowered its mean fold median lead time by `2.20 s` (`50.72 -> 48.53 s`; `0/70` pre-fault alarms for `LightGBM_Weighted` and `LogReg_Balanced`).
2. Rebuilding the 5-fold `StratifiedGroupKFold` at run level on combined `stack+fault` (`seed = 42`) placed exactly `2` runs of each of the `10` `(stack, fault)` strata into every test fold (`20` runs per fold), eliminating the empty `node` fault cell in Fold 2 of the original split.
3. Tuning decision thresholds inside each training fold via 4-fold inner grouped CV (instead of reusing `0.17`/`0.40` from `val.parquet`) raised mean thresholds to `0.528` (`LogReg_Balanced`), `0.336` (`RandomForest`), `0.246` (`LightGBM_Weighted`), and `0.220` (`C3_LightGBM_IF`), eliminating normal-run false alarms for `LogReg_Balanced` and `RandomForest` (`0.00` FP/h) while `RandomForest` still had `3/70` pre-fault startup alarms (`0/70` for all other models).
4. Two conclusions from the first run changed clearly: `LogReg_Balanced` (`0.9482` PR-AUC, `0.9110` F1, `70/70` detected, `50.6 s` lead, `0.00` FP/h, `0/70` pre-fault alarms) now strictly dominates every tree model including `LightGBM_Weighted` (`0.9334` PR-AUC, `68/70`, `0.00` FP/h), and proposed `C3_LightGBM_IF` loses its previous `70/70` zero-false-alarm edge (`0.9376` PR-AUC, `69/70` detected, `0.20` FP/h).
5. A third conclusion also shifted: the more sensitive static baseline (`0.70 / 300 ms / 0.10`) jumped from `46/70` to `68/70` detections while maintaining `0.00` FP/h, showing that ML's real value over tuned static rules is doubling advance warning time (`50.6 s` vs. `24.7 s` median lead, and `40.9 s` vs. `7.6 s` on `memory_leak`, with `0.943` vs. `0.429` of faults warned >= 30 s ahead) rather than raw detection count alone.

## Environment and Library Versions Used

| Component | Version |
| :--- | :--- |
| `python` | `3.12.10` |
| `platform` | `Windows-11-10.0.26300-SP0` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.2` |
| `pyarrow` | `26.0.1` |
| `scikit-learn` | `1.6.1` |
| `scipy` | `1.18.1` |
| `lightgbm` | `4.7.0` |
| `imbalanced-learn` | `0.13.0` |

## 1. Pre-Fault Alarm Audit & Corrected Offline MTTR Table

### 1a. Did `scripts/compare_mttr.py` and `scripts/cross_validate.py` Count Alarms Before `fault_start_utc`?
- **Yes in code:** Both scripts iterated over all rows of each fault run from `t = 0` (`idx = 0`) without checking `timestamp_dt >= fault_start_utc`.
- **Impact on `compare_mttr.py` (20-run held-out `test.parquet`):** `0/14` test fault runs had pre-fault 2-tick alarms (and `0/14` had a pre-fault positive tick carrying across `fault_start_utc`). Under identical `scikit-learn` predictions, every single run's lead time and TTR changed by **`0.0 s`**. Compared with the Linux `scikit-learn 1.10.0` `results/mttr_comparison.csv`, refitting `RandomForest` under `scikit-learn 1.6.1` shifts a single run (`php_error_spike_04`: `75.5 s -> 65.5 s`, still well after `fault_start_utc`), changing `error_spike` median lead from `65.0 s` to `62.1 s` and `error_spike` median proactive TTR from `16.00 s` to `19.60 s` while `cpu_loop`, `memory_leak`, and `14/14` outages prevented are unchanged.
- **Impact on `cross_validate.py` (original 5-fold split on all 100 runs):** `RandomForest` had **`3/70` pre-fault false alarms** that had previously counted as early detections, inflating its mean fold median lead time by `2.20 s` (`50.72 s -> 48.53 s` in `sklearn 1.6.1`; `53.64 s -> 48.53 s` vs. `results/cv_5fold_summary.csv`). `LogReg_Balanced` and `LightGBM_Weighted` had `0/70` pre-fault alarms (`0.00 s` change).

### 1b. Corrected Offline MTTR Table (`results/extra_v2/compare_mttr_fixed.py`)

| Fault Type | Test Runs | Pre-Fault FA | Outages Prevented (Fixed / Old CSV) | Median ML Lead (Fixed / Same-Ver Unfixed / Old CSV) | Median Reactive TTR (s) | Median Proactive TTR (Fixed / Old CSV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_loop` | 2 | 0 | 2/2 (old: 2/2) | 71.50 s / 71.50 s / 71.50 s | 86.05 s | 14.55 s (old: 14.55 s) |
| `error_spike` | 6 | 0 | 6/6 (old: 6/6) | 62.10 s / 62.10 s / 65.00 s | 86.50 s | 19.70 s (old: 16.00 s) |
| `memory_leak` | 6 | 0 | 6/6 (old: 6/6) | 49.45 s / 49.45 s / 49.45 s | 65.00 s | 15.95 s (old: 15.95 s) |
| `ALL_FAULTS` | 14 | 0 | 14/14 (old: 14/14) | 57.95 s / 57.95 s / 57.95 s | 78.05 s | 16.00 s (old: 15.75 s) |

### 1c. Original 5-Fold Split: Fixed vs. Unfixed `cross_validate.py`

| Model | PR-AUC | F1 | Faults Detected (Fixed / Old CSV) | Pre-Fault FA | Normal FA (Fixed / Old CSV) | Median Lead Fixed (s) | Median Lead Unfixed Same-Sklearn (s) | Median Lead Old CSV (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogReg_Balanced` | 0.9428 | 0.9027 | 70/70 (old: 70/70) | 0/70 | 1/30 (old: 1/30) | 46.44 | 46.44 | 46.44 |
| `RandomForest` | 0.9316 | 0.8937 | 70/70 (old: 70/70) | 3/70 | 1/30 (old: 4/30) | 48.53 | 50.72 | 53.64 |
| `LightGBM_Weighted` | 0.9352 | 0.8896 | 69/70 (old: 69/70) | 0/70 | 0/30 (old: 0/30) | 46.89 | 46.89 | 46.89 |

## 2. Rebuilt 5-Fold `StratifiedGroupKFold` by Run-Level `stack+fault` (`seed = 42`)

| Fold | `node_error_spike` | `node_memory_leak` | `node_normal` | `php_error_spike` | `php_memory_leak` | `php_normal` | `python_cpu_loop` | `python_error_spike` | `python_memory_leak` | `python_normal` | Total |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **20** |
| 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **20** |
| 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **20** |
| 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **20** |
| 5 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **20** |

## 3 & 4. Rebuilt 5-Fold CV with Nested Inner-Fold Thresholds & Dual Static Baselines

- **`StaticThreshold_Conservative`** (from `results/extra_v2/config.json`): `memory_to_limit_ratio > 0.85` OR `p95_latency_ms > 500.0` OR `http_error_rate > 0.2` for `2` consecutive samples.
- **`StaticThreshold_Sensitive`** (from `results/extra_v2/config.json`): `memory_to_limit_ratio > 0.7` OR `p95_latency_ms > 300.0` OR `http_error_rate > 0.1` for `2` consecutive samples.
- **Nested thresholds:** Tuned strictly inside each outer training fold (`80` runs) via 4-fold inner `StratifiedGroupKFold` (`stack+fault`) maximizing out-of-fold F1 over `[0.10, 0.90]`, with zero use of `val.parquet`.

| Model | Nested Thr | PR-AUC | ROC-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour | Pre-Fault Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `StaticThreshold_Conservative` | rule | N/A | N/A | 0.5237 ± 0.0324 | 46/70 (0.657 ± 0.032) | 19.5 ± 5.1 | 0.186 ± 0.096 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `StaticThreshold_Sensitive` | rule | N/A | N/A | 0.7110 ± 0.0206 | 68/70 (0.971 ± 0.039) | 24.7 ± 4.8 | 0.429 ± 0.071 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `LogReg_Balanced` | 0.528 ± 0.120 | 0.9482 ± 0.0123 | 0.9805 ± 0.0046 | 0.9110 ± 0.0162 | 70/70 (1.000 ± 0.000) | 50.6 ± 4.2 | 0.943 ± 0.060 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `RandomForest` | 0.336 ± 0.110 | 0.9374 ± 0.0296 | 0.9755 ± 0.0057 | 0.9000 ± 0.0206 | 70/70 (1.000 ± 0.000) | 49.8 ± 6.3 | 0.900 ± 0.096 | 0.000 ± 0.000 | 0.00 ± 0.00 | 3/70 |
| `LightGBM_Weighted` | 0.246 ± 0.293 | 0.9334 ± 0.0300 | 0.9756 ± 0.0070 | 0.8843 ± 0.0483 | 68/70 (0.971 ± 0.039) | 49.5 ± 8.7 | 0.857 ± 0.182 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `C3_LightGBM_IF` | 0.220 ± 0.208 | 0.9376 ± 0.0364 | 0.9765 ± 0.0046 | 0.8809 ± 0.0394 | 69/70 (0.986 ± 0.032) | 49.1 ± 5.9 | 0.857 ± 0.182 | 0.033 ± 0.075 | 0.20 ± 0.45 | 0/70 |

### Direct Comparison: Rebuilt Nested CV (`extra_v2`) vs. Previous Run (`extra`)

| Model | Old PR-AUC (`extra`) | New PR-AUC (`extra_v2`) | Old F1 | New F1 (Nested Thr) | Old Detected | New Detected | Old FP/h | New FP/h | Old Pre-Fault FA | New Pre-Fault FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `StaticThreshold_Conservative` | N/A | N/A | 0.5234 | 0.5237 | 46/70 | 46/70 | 0.00 | 0.00 | 0/70 | 0/70 |
| `LogReg_Balanced` | 0.9428 | 0.9482 | 0.9027 | 0.9110 | 70/70 | 70/70 | 0.20 | 0.00 | 0/70 | 0/70 |
| `RandomForest` | 0.9316 | 0.9374 | 0.8937 | 0.9000 | 70/70 | 70/70 | 0.20 | 0.00 | 3/70 | 3/70 |
| `LightGBM_Weighted` | 0.9352 | 0.9334 | 0.8896 | 0.8843 | 69/70 | 68/70 | 0.00 | 0.00 | 0/70 | 0/70 |
| `C3_LightGBM_IF` | 0.9317 | 0.9376 | 0.8877 | 0.8809 | 70/70 | 69/70 | 0.00 | 0.20 | 0/70 | 0/70 |

### Per-Fault-Type Event Metrics (Rebuilt 5-Fold Nested CV)

| Fault Type | Model | Faults Detected | Detection Rate | Median Lead (s) | Share Lead >= 30 s | Pre-Fault Alarms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `memory_leak` | `StaticThreshold_Conservative` | 6/30 | 0.200 ± 0.075 | 2.3 ± 2.9 | 0.000 ± 0.000 | 0/30 |
| `memory_leak` | `StaticThreshold_Sensitive` | 28/30 | 0.933 ± 0.091 | 7.6 ± 1.6 | 0.000 ± 0.000 | 0/30 |
| `memory_leak` | `LogReg_Balanced` | 30/30 | 1.000 ± 0.000 | 40.9 ± 2.2 | 0.900 ± 0.091 | 0/30 |
| `memory_leak` | `RandomForest` | 30/30 | 1.000 ± 0.000 | 40.9 ± 2.2 | 0.900 ± 0.091 | 1/30 |
| `memory_leak` | `LightGBM_Weighted` | 30/30 | 1.000 ± 0.000 | 39.9 ± 2.4 | 0.867 ± 0.139 | 0/30 |
| `memory_leak` | `C3_LightGBM_IF` | 30/30 | 1.000 ± 0.000 | 40.6 ± 1.5 | 0.867 ± 0.139 | 0/30 |
| `error_spike` | `StaticThreshold_Conservative` | 30/30 | 1.000 ± 0.000 | 21.8 ± 2.5 | 0.300 ± 0.139 | 0/30 |
| `error_spike` | `StaticThreshold_Sensitive` | 30/30 | 1.000 ± 0.000 | 42.7 ± 3.3 | 0.733 ± 0.091 | 0/30 |
| `error_spike` | `LogReg_Balanced` | 30/30 | 1.000 ± 0.000 | 58.1 ± 9.7 | 0.967 ± 0.075 | 0/30 |
| `error_spike` | `RandomForest` | 30/30 | 1.000 ± 0.000 | 59.0 ± 8.6 | 0.933 ± 0.091 | 2/30 |
| `error_spike` | `LightGBM_Weighted` | 30/30 | 1.000 ± 0.000 | 57.2 ± 11.7 | 0.867 ± 0.217 | 0/30 |
| `error_spike` | `C3_LightGBM_IF` | 30/30 | 1.000 ± 0.000 | 56.8 ± 11.7 | 0.867 ± 0.217 | 0/30 |
| `cpu_loop` | `StaticThreshold_Conservative` | 10/10 | 1.000 ± 0.000 | 24.6 ± 14.9 | 0.400 ± 0.418 | 0/10 |
| `cpu_loop` | `StaticThreshold_Sensitive` | 10/10 | 1.000 ± 0.000 | 43.6 ± 15.7 | 0.800 ± 0.274 | 0/10 |
| `cpu_loop` | `LogReg_Balanced` | 10/10 | 1.000 ± 0.000 | 67.1 ± 15.9 | 1.000 ± 0.000 | 0/10 |
| `cpu_loop` | `RandomForest` | 10/10 | 1.000 ± 0.000 | 59.6 ± 23.5 | 0.800 ± 0.274 | 0/10 |
| `cpu_loop` | `LightGBM_Weighted` | 8/10 | 0.800 ± 0.274 | 65.3 ± 21.7 | 0.800 ± 0.274 | 0/10 |
| `cpu_loop` | `C3_LightGBM_IF` | 9/10 | 0.900 ± 0.224 | 69.5 ± 22.1 | 0.800 ± 0.274 | 0/10 |

### Per-Stack Event Metrics (Rebuilt 5-Fold Nested CV — All 5 Folds Populated)

| Stack | Model | PR-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour | Pre-Fault Alarms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `node` | `StaticThreshold_Conservative` | N/A | 0.5069 ± 0.0902 | 11/20 (0.550 ± 0.112) | 21.7 ± 13.4 | 0.200 ± 0.112 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `node` | `StaticThreshold_Sensitive` | N/A | 0.7059 ± 0.0400 | 18/20 (0.900 ± 0.137) | 28.7 ± 14.3 | 0.400 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `node` | `LogReg_Balanced` | 0.9583 ± 0.0275 | 0.9120 ± 0.0197 | 20/20 (1.000 ± 0.000) | 49.9 ± 6.5 | 0.900 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `node` | `RandomForest` | 0.9606 ± 0.0227 | 0.9025 ± 0.0385 | 20/20 (1.000 ± 0.000) | 48.5 ± 3.9 | 0.900 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 3/20 |
| `node` | `LightGBM_Weighted` | 0.9592 ± 0.0252 | 0.9208 ± 0.0125 | 20/20 (1.000 ± 0.000) | 49.9 ± 7.0 | 0.900 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `node` | `C3_LightGBM_IF` | 0.9657 ± 0.0165 | 0.9239 ± 0.0218 | 20/20 (1.000 ± 0.000) | 49.4 ± 4.5 | 0.900 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `StaticThreshold_Conservative` | N/A | 0.4430 ± 0.0779 | 11/20 (0.550 ± 0.112) | 16.2 ± 9.9 | 0.150 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `StaticThreshold_Sensitive` | N/A | 0.6554 ± 0.0624 | 20/20 (1.000 ± 0.000) | 18.7 ± 10.1 | 0.350 ± 0.137 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `LogReg_Balanced` | 0.9518 ± 0.0219 | 0.9255 ± 0.0135 | 20/20 (1.000 ± 0.000) | 48.5 ± 7.6 | 0.950 ± 0.112 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `RandomForest` | 0.9534 ± 0.0241 | 0.9146 ± 0.0234 | 20/20 (1.000 ± 0.000) | 49.3 ± 11.7 | 0.950 ± 0.112 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `LightGBM_Weighted` | 0.9529 ± 0.0245 | 0.8940 ± 0.0479 | 20/20 (1.000 ± 0.000) | 47.4 ± 14.2 | 0.850 ± 0.224 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/20 |
| `php` | `C3_LightGBM_IF` | 0.9510 ± 0.0284 | 0.9074 ± 0.0293 | 20/20 (1.000 ± 0.000) | 46.9 ± 10.8 | 0.850 ± 0.224 | 0.100 ± 0.224 | 0.60 ± 1.34 | 0/20 |
| `python` | `StaticThreshold_Conservative` | N/A | 0.5794 ± 0.0301 | 24/30 (0.800 ± 0.075) | 18.4 ± 2.9 | 0.200 ± 0.139 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |
| `python` | `StaticThreshold_Sensitive` | N/A | 0.7466 ± 0.0329 | 30/30 (1.000 ± 0.000) | 29.2 ± 6.7 | 0.500 ± 0.167 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |
| `python` | `LogReg_Balanced` | 0.9451 ± 0.0241 | 0.9002 ± 0.0355 | 30/30 (1.000 ± 0.000) | 48.6 ± 7.4 | 0.967 ± 0.075 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |
| `python` | `RandomForest` | 0.9116 ± 0.0660 | 0.8887 ± 0.0170 | 30/30 (1.000 ± 0.000) | 50.5 ± 8.7 | 0.867 ± 0.139 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |
| `python` | `LightGBM_Weighted` | 0.9066 ± 0.0603 | 0.8507 ± 0.0868 | 28/30 (0.933 ± 0.091) | 49.2 ± 9.9 | 0.833 ± 0.204 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |
| `python` | `C3_LightGBM_IF` | 0.9141 ± 0.0696 | 0.8319 ± 0.0863 | 29/30 (0.967 ± 0.075) | 48.4 ± 11.0 | 0.833 ± 0.204 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/30 |

