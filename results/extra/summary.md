# Extra ML Analysis Summary (`results/extra/summary.md`)

## Five-Sentence Summary: What Worked and What Did Not

1. Proposed model C3 (`LightGBM_Weighted` plus the training-fold Isolation Forest score) is not better than the baselines on 5-fold sample-level metrics (0.9317 PR-AUC vs. 0.9352 for `LightGBM_Weighted` and 0.9428 for `LogReg_Balanced`), although under the 2-sample guardrail it detected 70/70 fault runs at 0.00 false positives per hour versus 69/70 for `LightGBM_Weighted`.
2. Unsupervised `IsolationForest` alone performed poorly (0.4490 PR-AUC, 6.60 false positives per hour, and 70/70 pre-fault startup false triggers), while the static-threshold baseline had 0.00 false positives per hour but detected only 46/70 faults (6/30 memory leaks) with an 18.3 s median lead time.
3. In one-change-at-a-time ablations, removing the 36 HTTP-log features caused the largest degradation (PR-AUC fell to 0.7847-0.7884, 10 faults were missed, and false alarms jumped to 5.40-6.20 per hour) and shortening the horizon to H = 30 s cut median lead time to 25.9-27.1 s, whereas 30 s rolling windows alone (0.9405-0.9423 PR-AUC) matched or slightly beat the full feature set.
4. In leave-one-stack-out tests, `LightGBM_Weighted` transferred cleanly to unseen Node.js and PHP (0.9510 and 0.9374 PR-AUC, 20/20 detected, 0.00 FP/h) and dropping `stack_*` indicators had near-zero effect, whereas C3 suffered 25.80-27.60 FP/h on held-out Node.js because the Isolation Forest treated an unseen runtime baseline as anomalous.
5. Leave-one-fault-type-out failed for `LightGBM_Weighted` (1/30 memory leak, 0/30 error spike, 0/10 CPU loop detected) and failed on unseen `error_spike` for C3 (0/30), though C3 recovered 10/10 unseen Python `cpu_loop` and 18/30 `memory_leak` runs (cross-stack `cpu_loop` transfer cannot be tested because `node` has no `cpu_loop` and `php` `cpu_loop` runs are excluded), while tree models showed mild memorisation (1.0000 train vs. ~0.932-0.935 test PR-AUC) that stabilised by 50% (40 runs) of training data.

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

## 1 & 2 & 3. Overall 5-Fold CV Comparison (Sample-Level & Event-Level Metrics)

- **CV protocol:** 5-fold `StratifiedGroupKFold` grouped by `run_id` across all `100` `OK` runs (`70` fault, `30` normal; `8,014` rows; `103` causal features). Scalers, `SMOTE`, and `IsolationForest` (trained on `y_binary == 0` rows only) are fit strictly inside each training fold.
- **Static-threshold baseline** (loaded from `results/extra/config.json`, written before evaluation): alarm when `memory_to_limit_ratio > 0.85` OR `p95_latency_ms > 500.0` OR `http_error_rate > 0.2` for `2` consecutive samples.
- **Event definitions:** All models use the same 2-consecutive-sample trigger. Valid fault detections and lead times (`failure_time_utc - trigger_time_utc`) are measured at or after `fault_start_utc` (pre-injection false triggers on fault runs are tracked separately as `Pre-Fault FA`). Normal runs last `600 s` (`1/6 h`) each, so `FP/h = 6 × (FA episodes per normal run)`.

| Model | PR-AUC | ROC-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour | Pre-Fault FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `StaticThreshold` | N/A | N/A | 0.5234 ± 0.0472 | 46/70 (0.657 ± 0.060) | 18.3 ± 9.6 | 0.186 ± 0.108 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `IsolationForest` | 0.4490 ± 0.0259 | 0.9029 ± 0.0061 | 0.5770 ± 0.0330 | 69/70 (0.986 ± 0.032) | 47.4 ± 4.7 | 0.900 ± 0.081 | 1.100 ± 0.091 | 6.60 ± 0.55 | 70/70 |
| `LogReg_Balanced` | 0.9428 ± 0.0191 | 0.9773 ± 0.0105 | 0.9027 ± 0.0166 | 70/70 (1.000 ± 0.000) | 46.4 ± 5.4 | 0.943 ± 0.060 | 0.033 ± 0.075 | 0.20 ± 0.45 | 0/70 |
| `RandomForest` | 0.9316 ± 0.0433 | 0.9740 ± 0.0079 | 0.8937 ± 0.0340 | 70/70 (1.000 ± 0.000) | 48.5 ± 6.0 | 0.957 ± 0.064 | 0.033 ± 0.075 | 0.20 ± 0.45 | 3/70 |
| `LightGBM_Weighted` | 0.9352 ± 0.0260 | 0.9744 ± 0.0099 | 0.8896 ± 0.0232 | 69/70 (0.986 ± 0.032) | 46.9 ± 7.1 | 0.886 ± 0.108 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |
| `C3_LightGBM_IF` | 0.9317 ± 0.0394 | 0.9745 ± 0.0114 | 0.8877 ± 0.0197 | 70/70 (1.000 ± 0.000) | 46.7 ± 6.9 | 0.900 ± 0.081 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0/70 |

### 3b. Event-Level Metrics Per Fault Type (Mean ± Std Across 5 Folds)

| Fault Type | Model | Faults Detected | Detection Rate | Median Lead (s) | Share Lead >= 30 s |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `memory_leak` | `StaticThreshold` | 6/30 | 0.197 ± 0.129 | 1.6 ± 1.7 | 0.000 ± 0.000 |
| `memory_leak` | `IsolationForest` | 29/30 | 0.967 ± 0.075 | 35.4 ± 4.4 | 0.770 ± 0.183 |
| `memory_leak` | `LogReg_Balanced` | 30/30 | 1.000 ± 0.000 | 40.9 ± 5.5 | 0.910 ± 0.131 |
| `memory_leak` | `RandomForest` | 30/30 | 1.000 ± 0.000 | 41.0 ± 5.7 | 0.910 ± 0.131 |
| `memory_leak` | `LightGBM_Weighted` | 30/30 | 1.000 ± 0.000 | 41.0 ± 5.7 | 0.910 ± 0.131 |
| `memory_leak` | `C3_LightGBM_IF` | 30/30 | 1.000 ± 0.000 | 40.9 ± 5.5 | 0.910 ± 0.131 |
| `error_spike` | `StaticThreshold` | 30/30 | 1.000 ± 0.000 | 21.8 ± 7.5 | 0.308 ± 0.199 |
| `error_spike` | `IsolationForest` | 30/30 | 1.000 ± 0.000 | 59.8 ± 13.2 | 1.000 ± 0.000 |
| `error_spike` | `LogReg_Balanced` | 30/30 | 1.000 ± 0.000 | 58.5 ± 12.7 | 0.971 ± 0.064 |
| `error_spike` | `RandomForest` | 30/30 | 1.000 ± 0.000 | 61.0 ± 11.5 | 1.000 ± 0.000 |
| `error_spike` | `LightGBM_Weighted` | 30/30 | 1.000 ± 0.000 | 56.1 ± 16.4 | 0.870 ± 0.127 |
| `error_spike` | `C3_LightGBM_IF` | 30/30 | 1.000 ± 0.000 | 57.5 ± 17.2 | 0.903 ± 0.136 |
| `cpu_loop` | `StaticThreshold` | 10/10 | 1.000 ± 0.000 | 23.5 ± 10.3 | 0.333 ± 0.312 |
| `cpu_loop` | `IsolationForest` | 10/10 | 1.000 ± 0.000 | 68.5 ± 5.4 | 1.000 ± 0.000 |
| `cpu_loop` | `LogReg_Balanced` | 10/10 | 1.000 ± 0.000 | 65.0 ± 4.5 | 1.000 ± 0.000 |
| `cpu_loop` | `RandomForest` | 10/10 | 1.000 ± 0.000 | 67.5 ± 5.6 | 1.000 ± 0.000 |
| `cpu_loop` | `LightGBM_Weighted` | 9/10 | 0.900 ± 0.224 | 65.9 ± 10.9 | 0.900 ± 0.224 |
| `cpu_loop` | `C3_LightGBM_IF` | 10/10 | 1.000 ± 0.000 | 67.0 ± 5.8 | 0.933 ± 0.149 |

### 3c. Event-Level Metrics Per Stack (Mean ± Std Across Folds)

*Note:* `StratifiedGroupKFold` on binary `y_binary` places 0 `node` fault runs (and 2 `node` normal runs) in Fold 2; `node` fault metrics are therefore averaged across the 4 folds containing `node` fault runs, while normal-run false-alarm metrics cover all 5 folds.

| Stack | Model | PR-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | Share Lead >= 30 s | FA / Normal Run | FP / Hour |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `node` | `StaticThreshold` | N/A | 0.5002 ± 0.1050 | 11/20 (0.516 ± 0.198) | 29.3 ± 5.5 | 0.211 ± 0.051 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `node` | `IsolationForest` | 0.3452 ± 0.0404 | 0.5675 ± 0.0460 | 20/20 (1.000 ± 0.000) | 48.3 ± 3.6 | 0.902 ± 0.122 | 1.300 ± 0.274 | 7.80 ± 1.64 |
| `node` | `LogReg_Balanced` | 0.9581 ± 0.0238 | 0.9004 ± 0.0287 | 20/20 (1.000 ± 0.000) | 46.5 ± 12.3 | 0.902 ± 0.122 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `node` | `RandomForest` | 0.9618 ± 0.0210 | 0.8767 ± 0.0791 | 20/20 (1.000 ± 0.000) | 50.1 ± 10.0 | 0.902 ± 0.122 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `node` | `LightGBM_Weighted` | 0.9605 ± 0.0296 | 0.9008 ± 0.0159 | 20/20 (1.000 ± 0.000) | 48.9 ± 11.8 | 0.866 ± 0.155 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `node` | `C3_LightGBM_IF` | 0.9677 ± 0.0241 | 0.9146 ± 0.0102 | 20/20 (1.000 ± 0.000) | 49.9 ± 9.5 | 0.902 ± 0.122 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `php` | `StaticThreshold` | N/A | 0.4486 ± 0.0353 | 11/20 (0.550 ± 0.112) | 16.4 ± 11.4 | 0.133 ± 0.126 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `php` | `IsolationForest` | 0.4032 ± 0.0495 | 0.5922 ± 0.0470 | 20/20 (1.000 ± 0.000) | 49.2 ± 9.4 | 1.000 ± 0.000 | 1.000 ± 0.000 | 6.00 ± 0.00 |
| `php` | `LogReg_Balanced` | 0.9531 ± 0.0179 | 0.9157 ± 0.0304 | 20/20 (1.000 ± 0.000) | 49.4 ± 9.4 | 0.967 ± 0.075 | 0.100 ± 0.224 | 0.60 ± 1.34 |
| `php` | `RandomForest` | 0.9528 ± 0.0287 | 0.9167 ± 0.0182 | 20/20 (1.000 ± 0.000) | 49.9 ± 9.6 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `php` | `LightGBM_Weighted` | 0.9536 ± 0.0298 | 0.9083 ± 0.0276 | 20/20 (1.000 ± 0.000) | 48.8 ± 10.8 | 0.917 ± 0.118 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `php` | `C3_LightGBM_IF` | 0.9568 ± 0.0271 | 0.9122 ± 0.0108 | 20/20 (1.000 ± 0.000) | 48.8 ± 10.8 | 0.917 ± 0.118 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `python` | `StaticThreshold` | N/A | 0.5702 ± 0.0737 | 24/30 (0.795 ± 0.162) | 18.9 ± 10.5 | 0.213 ± 0.180 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `python` | `IsolationForest` | 0.5527 ± 0.0418 | 0.5803 ± 0.0458 | 29/30 (0.967 ± 0.075) | 50.4 ± 13.4 | 0.828 ± 0.145 | 1.000 ± 0.000 | 6.00 ± 0.00 |
| `python` | `LogReg_Balanced` | 0.9484 ± 0.0225 | 0.8996 ± 0.0261 | 30/30 (1.000 ± 0.000) | 48.8 ± 7.2 | 0.967 ± 0.075 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `python` | `RandomForest` | 0.9144 ± 0.0774 | 0.8865 ± 0.0291 | 30/30 (1.000 ± 0.000) | 53.5 ± 7.6 | 0.967 ± 0.075 | 0.100 ± 0.224 | 0.60 ± 1.34 |
| `python` | `LightGBM_Weighted` | 0.9205 ± 0.0441 | 0.8721 ± 0.0421 | 29/30 (0.960 ± 0.089) | 48.8 ± 6.5 | 0.902 ± 0.094 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| `python` | `C3_LightGBM_IF` | 0.9149 ± 0.0607 | 0.8554 ± 0.0560 | 30/30 (1.000 ± 0.000) | 49.0 ± 8.3 | 0.908 ± 0.085 | 0.000 ± 0.000 | 0.00 ± 0.00 |

## 4. Ablation Study (One Change at a Time)

### 4a. One-Change-at-a-Time Ablations Anchored on Proposed C3 (`LightGBM_Weighted + IF`)

| Configuration | Features | PR-AUC | F1 | Detection Rate | Median Lead (s) | FP / Hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C3_Full (103 feats + IF, H=60s, weights) | 104 | 0.9317 ± 0.0394 | 0.8877 ± 0.0197 | 70/70 (1.000 ± 0.000) | 46.7 ± 6.9 | 0.00 ± 0.00 |
| Without IF score (= LightGBM_Weighted) | 103 | 0.9352 ± 0.0260 | 0.8896 ± 0.0232 | 69/70 (0.986 ± 0.032) | 46.9 ± 7.1 | 0.00 ± 0.00 |
| Without HTTP features (67 container feats + IF) | 68 | 0.7884 ± 0.0462 | 0.6874 ± 0.0649 | 60/70 (0.857 ± 0.087) | 43.6 ± 7.4 | 6.20 ± 4.15 |
| Without delta/slope features (87 feats + IF) | 88 | 0.9367 ± 0.0264 | 0.8899 ± 0.0203 | 69/70 (0.986 ± 0.032) | 45.5 ± 7.4 | 0.20 ± 0.45 |
| SMOTE instead of class weights (train-fold SMOTE + IF) | 104 | 0.9345 ± 0.0452 | 0.9031 ± 0.0154 | 70/70 (1.000 ± 0.000) | 48.2 ± 6.0 | 0.40 ± 0.55 |
| Window: 15 s rolling only (39 feats + IF) | 40 | 0.9370 ± 0.0239 | 0.8971 ± 0.0214 | 70/70 (1.000 ± 0.000) | 47.6 ± 5.0 | 0.00 ± 0.00 |
| Window: 30 s rolling only (39 feats + IF) | 40 | 0.9423 ± 0.0176 | 0.8890 ± 0.0203 | 70/70 (1.000 ± 0.000) | 45.1 ± 7.2 | 0.00 ± 0.00 |
| Window: 60 s rolling only (39 feats + IF) | 40 | 0.9319 ± 0.0249 | 0.8907 ± 0.0191 | 69/70 (0.986 ± 0.032) | 45.9 ± 6.1 | 0.60 ± 0.55 |
| Horizon H = 30 s (103 feats + IF, H=30s) | 104 | 0.9245 ± 0.0321 | 0.8235 ± 0.0245 | 69/70 (0.986 ± 0.032) | 25.9 ± 4.7 | 0.00 ± 0.00 |

### 4b. Same One-Change-at-a-Time Ablations Anchored on `LightGBM_Weighted` (No IF)

| Configuration | Features | PR-AUC | F1 | Detection Rate | Median Lead (s) | FP / Hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM_Weighted (103 feats, H=60s, weights) | 103 | 0.9352 ± 0.0260 | 0.8896 ± 0.0232 | 69/70 (0.986 ± 0.032) | 46.9 ± 7.1 | 0.00 ± 0.00 |
| With IF score (= Proposed C3) | 104 | 0.9317 ± 0.0394 | 0.8877 ± 0.0197 | 70/70 (1.000 ± 0.000) | 46.7 ± 6.9 | 0.00 ± 0.00 |
| Without HTTP features (67 container feats) | 67 | 0.7847 ± 0.0510 | 0.6901 ± 0.0593 | 60/70 (0.857 ± 0.087) | 44.4 ± 7.2 | 5.40 ± 2.19 |
| Without delta/slope features (87 feats) | 87 | 0.9361 ± 0.0259 | 0.8882 ± 0.0258 | 69/70 (0.986 ± 0.032) | 45.6 ± 6.4 | 0.00 ± 0.00 |
| SMOTE instead of class weights (train-fold SMOTE) | 103 | 0.9370 ± 0.0329 | 0.9002 ± 0.0123 | 70/70 (1.000 ± 0.000) | 48.8 ± 5.5 | 0.00 ± 0.00 |
| Window: 15 s rolling only (39 feats) | 39 | 0.9376 ± 0.0247 | 0.8963 ± 0.0162 | 70/70 (1.000 ± 0.000) | 47.5 ± 6.8 | 0.20 ± 0.45 |
| Window: 30 s rolling only (39 feats) | 39 | 0.9405 ± 0.0129 | 0.8903 ± 0.0216 | 70/70 (1.000 ± 0.000) | 45.7 ± 7.1 | 0.20 ± 0.45 |
| Window: 60 s rolling only (39 feats) | 39 | 0.9302 ± 0.0248 | 0.8877 ± 0.0168 | 69/70 (0.986 ± 0.032) | 45.7 ± 6.8 | 0.20 ± 0.45 |
| Horizon H = 30 s (103 feats, H=30s) | 103 | 0.9271 ± 0.0377 | 0.8093 ± 0.0302 | 67/70 (0.957 ± 0.064) | 27.1 ± 3.8 | 0.00 ± 0.00 |

## 5. Generalisation Across Stacks and Fault Types

### Untestable Cases (Stated Honestly)
- **`node` `cpu_loop`:** Cannot be tested (`0` runs exist in `data/runs` / `manifest.csv` because 100 ms event-loop slices in Node.js never breached the `>1000 ms` `/work` p95 latency failure threshold).
- **`php` `cpu_loop`:** Cannot be tested (`10` collected runs `php_cpu_loop_01..10` are marked `CHECK` in `manifest.csv` with no `failure_time_utc` and excluded from the `100` `OK` runs because background PHP worker processes saturated CPU without pushing the CLI HTTP server's p95 latency past `1000 ms`).
- **Consequence for Leave-One-Stack-Out & Leave-One-Fault-Type-Out:** Cross-stack `cpu_loop` transfer cannot be tested in either direction. When `python` is held out in leave-one-stack-out, the training set (`node + php`) contains `0` `cpu_loop` runs, so Python's `10` `cpu_loop` runs simultaneously represent an unseen fault type; both `all_runs` (`40` runs) and `shared_faults_excl_cpu_loop` (`30` runs) are reported below.

### 5a. Leave-One-Stack-Out (With vs. Without `stack_*` Indicator Features)

| Held-Out Stack | Test Subset | `stack_*` Features | Model | PR-AUC | F1 | Faults Detected | Median Lead (s) | FP / Hour |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `node` | `all_runs` | with_stack_ indicators (103) | `LightGBM_Weighted` | 0.9510 | 0.9128 | 20/20 (1.000) | 47.2 | 0.00 |
| `node` | `all_runs` | with_stack_ indicators (103) | `C3_LightGBM_IF` | 0.9110 | 0.4584 | 20/20 (1.000) | 53.2 | 27.60 |
| `node` | `all_runs` | without_stack_ indicators (100) | `LightGBM_Weighted` | 0.9510 | 0.9128 | 20/20 (1.000) | 47.2 | 0.00 |
| `node` | `all_runs` | without_stack_ indicators (100) | `C3_LightGBM_IF` | 0.9153 | 0.5025 | 20/20 (1.000) | 49.2 | 25.80 |
| `php` | `all_runs` | with_stack_ indicators (103) | `LightGBM_Weighted` | 0.9374 | 0.9065 | 20/20 (1.000) | 42.5 | 0.00 |
| `php` | `all_runs` | with_stack_ indicators (103) | `C3_LightGBM_IF` | 0.9149 | 0.8320 | 20/20 (1.000) | 33.6 | 0.00 |
| `php` | `all_runs` | without_stack_ indicators (100) | `LightGBM_Weighted` | 0.9374 | 0.9065 | 20/20 (1.000) | 42.5 | 0.00 |
| `php` | `all_runs` | without_stack_ indicators (100) | `C3_LightGBM_IF` | 0.8582 | 0.8098 | 20/20 (1.000) | 37.3 | 0.60 |
| `python` | `all_runs` | with_stack_ indicators (103) | `LightGBM_Weighted` | 0.7519 | 0.6113 | 26/30 (0.867) | 49.2 | 5.40 |
| `python` | `shared_faults_excl_cpu_loop` | with_stack_ indicators (103) | `LightGBM_Weighted` | 0.8889 | 0.7477 | 20/20 (1.000) | 41.9 | 5.40 |
| `python` | `all_runs` | with_stack_ indicators (103) | `C3_LightGBM_IF` | 0.8915 | 0.8235 | 30/30 (1.000) | 42.0 | 0.00 |
| `python` | `shared_faults_excl_cpu_loop` | with_stack_ indicators (103) | `C3_LightGBM_IF` | 0.9419 | 0.8905 | 20/20 (1.000) | 39.5 | 0.00 |
| `python` | `all_runs` | without_stack_ indicators (100) | `LightGBM_Weighted` | 0.7519 | 0.6113 | 26/30 (0.867) | 49.2 | 5.40 |
| `python` | `shared_faults_excl_cpu_loop` | without_stack_ indicators (100) | `LightGBM_Weighted` | 0.8889 | 0.7477 | 20/20 (1.000) | 41.9 | 5.40 |
| `python` | `all_runs` | without_stack_ indicators (100) | `C3_LightGBM_IF` | 0.8764 | 0.7985 | 30/30 (1.000) | 54.6 | 3.00 |
| `python` | `shared_faults_excl_cpu_loop` | without_stack_ indicators (100) | `C3_LightGBM_IF` | 0.9420 | 0.8141 | 20/20 (1.000) | 42.2 | 3.00 |

### 5b. Effect of Dropping `stack_*` Indicator Features in 5-Fold CV

| Model | Feature Set | PR-AUC | F1 | Faults Detected | Median Lead (s) | FP / Hour |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `LogReg_Balanced` | with_stack_ (103) | 0.9428 ± 0.0191 | 0.9027 ± 0.0166 | 70/70 | 46.4 ± 5.4 | 0.20 ± 0.45 |
| `LightGBM_Weighted` | with_stack_ (103) | 0.9352 ± 0.0260 | 0.8896 ± 0.0232 | 69/70 | 46.9 ± 7.1 | 0.00 ± 0.00 |
| `C3_LightGBM_IF` | with_stack_ (103) | 0.9317 ± 0.0394 | 0.8877 ± 0.0197 | 70/70 | 46.7 ± 6.9 | 0.00 ± 0.00 |
| `LogReg_Balanced` | without_stack_ (100) | 0.9424 ± 0.0196 | 0.9045 ± 0.0192 | 70/70 | 46.4 ± 5.4 | 0.20 ± 0.45 |
| `LightGBM_Weighted` | without_stack_ (100) | 0.9351 ± 0.0260 | 0.8896 ± 0.0232 | 69/70 | 46.9 ± 7.1 | 0.00 ± 0.00 |
| `C3_LightGBM_IF` | without_stack_ (100) | 0.9334 ± 0.0342 | 0.8853 ± 0.0211 | 69/70 | 45.5 ± 7.5 | 0.20 ± 0.45 |

### 5c. Leave-One-Fault-Type-Out (Evaluated Out-of-Fold Against Unseen Normal Runs)

| Held-Out Fault Type | Model | PR-AUC | F1 | Faults Detected (Rate) | Median Lead (s) | FP / Hour |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `memory_leak` | `LightGBM_Weighted` | 0.6985 ± 0.2129 | 0.0258 ± 0.0577 | 1/30 (0.033 ± 0.075) | 30.4 ± 0.0 | 0.00 ± 0.00 |
| `memory_leak` | `C3_LightGBM_IF` | 0.8971 ± 0.0381 | 0.4862 ± 0.2385 | 18/30 (0.592 ± 0.381) | 29.5 ± 7.1 | 0.00 ± 0.00 |
| `error_spike` | `LightGBM_Weighted` | 0.0667 ± 0.0147 | 0.0000 ± 0.0000 | 0/30 (0.000 ± 0.000) | N/A | 0.00 ± 0.00 |
| `error_spike` | `C3_LightGBM_IF` | 0.0660 ± 0.0135 | 0.0000 ± 0.0000 | 0/30 (0.000 ± 0.000) | N/A | 0.00 ± 0.00 |
| `cpu_loop` | `LightGBM_Weighted` | 0.4058 ± 0.1874 | 0.0000 ± 0.0000 | 0/10 (0.000 ± 0.000) | N/A | 0.00 ± 0.00 |
| `cpu_loop` | `C3_LightGBM_IF` | 0.6256 ± 0.0815 | 0.6878 ± 0.1001 | 10/10 (1.000 ± 0.000) | 70.0 ± 5.9 | 0.20 ± 0.45 |

## 6. Overfitting Diagnostics and Learning Curve

### 6a. Train vs. Test PR-AUC Per Model (5-Fold CV)

| Model | Train PR-AUC | Test PR-AUC | Generalisation Gap (Train - Test) |
| :--- | :---: | :---: | :---: |
| `IsolationForest` | 0.4496 ± 0.0138 | 0.4490 ± 0.0259 | 0.0006 ± 0.0301 |
| `LogReg_Balanced` | 0.9623 ± 0.0044 | 0.9428 ± 0.0191 | 0.0194 ± 0.0233 |
| `RandomForest` | 0.9996 ± 0.0003 | 0.9316 ± 0.0433 | 0.0681 ± 0.0434 |
| `LightGBM_Weighted` | 1.0000 ± 0.0000 | 0.9352 ± 0.0260 | 0.0648 ± 0.0260 |
| `LightGBM_SMOTE` | 1.0000 ± 0.0000 | 0.9370 ± 0.0329 | 0.0630 ± 0.0329 |
| `C3_LightGBM_IF` | 1.0000 ± 0.0000 | 0.9317 ± 0.0394 | 0.0683 ± 0.0394 |

### 6b. Learning Curve (25%, 50%, 75%, 100% of Training Runs Per Fold)

| Model | Train Runs (%) | Runs / Fold | Train PR-AUC | Test PR-AUC | Test F1 | Faults Detected | Median Lead (s) | FP / Hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogReg_Balanced` | 25% | 20 | 0.9760 ± 0.0074 | 0.8871 ± 0.0966 | 0.8714 ± 0.0532 | 70/70 | 44.9 ± 5.2 | 1.20 ± 0.84 |
| `LightGBM_Weighted` | 25% | 20 | 1.0000 ± 0.0000 | 0.9025 ± 0.0285 | 0.8198 ± 0.0614 | 62/70 | 42.4 ± 6.1 | 0.60 ± 1.34 |
| `C3_LightGBM_IF` | 25% | 20 | 1.0000 ± 0.0000 | 0.9170 ± 0.0254 | 0.8886 ± 0.0279 | 69/70 | 43.0 ± 6.2 | 0.20 ± 0.45 |
| `LogReg_Balanced` | 50% | 40 | 0.9661 ± 0.0062 | 0.9272 ± 0.0278 | 0.8951 ± 0.0258 | 70/70 | 45.5 ± 4.6 | 0.80 ± 1.30 |
| `LightGBM_Weighted` | 50% | 40 | 1.0000 ± 0.0000 | 0.9270 ± 0.0224 | 0.8815 ± 0.0228 | 69/70 | 43.1 ± 6.9 | 0.00 ± 0.00 |
| `C3_LightGBM_IF` | 50% | 40 | 1.0000 ± 0.0000 | 0.9253 ± 0.0218 | 0.8897 ± 0.0177 | 70/70 | 44.1 ± 6.2 | 0.00 ± 0.00 |
| `LogReg_Balanced` | 75% | 60 | 0.9655 ± 0.0038 | 0.9342 ± 0.0261 | 0.9000 ± 0.0266 | 70/70 | 46.7 ± 6.2 | 0.60 ± 0.89 |
| `LightGBM_Weighted` | 75% | 60 | 1.0000 ± 0.0000 | 0.9222 ± 0.0434 | 0.8749 ± 0.0305 | 69/70 | 44.4 ± 6.5 | 0.00 ± 0.00 |
| `C3_LightGBM_IF` | 75% | 60 | 1.0000 ± 0.0000 | 0.9322 ± 0.0279 | 0.8765 ± 0.0356 | 70/70 | 44.8 ± 6.5 | 0.40 ± 0.55 |
| `LogReg_Balanced` | 100% | 80 | 0.9623 ± 0.0044 | 0.9428 ± 0.0191 | 0.9027 ± 0.0166 | 70/70 | 46.4 ± 5.4 | 0.20 ± 0.45 |
| `LightGBM_Weighted` | 100% | 80 | 1.0000 ± 0.0000 | 0.9352 ± 0.0260 | 0.8896 ± 0.0232 | 69/70 | 46.9 ± 7.1 | 0.00 ± 0.00 |
| `C3_LightGBM_IF` | 100% | 80 | 1.0000 ± 0.0000 | 0.9317 ± 0.0394 | 0.8877 ± 0.0197 | 70/70 | 46.7 ± 6.9 | 0.00 ± 0.00 |

