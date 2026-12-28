"""Write static-threshold baseline and CV settings to results/extra/config.json before evaluation."""

import json
from pathlib import Path


def write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized.encode("utf-8"))


def main() -> int:
    extra_dir = Path(__file__).resolve().parent
    cfg_path = extra_dir / "config.json"

    config = {
        "static_threshold_baseline": {
            "memory_to_limit_ratio_gt": 0.85,
            "p95_latency_ms_gt": 500.0,
            "http_error_rate_gt": 0.20,
            "logic": "OR",
            "consecutive_samples": 2,
        },
        "evaluation": {
            "n_splits": 5,
            "cv_strategy": "StratifiedGroupKFold_by_run_id",
            "consecutive_samples_alarm": 2,
            "normal_run_duration_sec": 600.0,
            "lead_target_sec": 30.0,
            "default_horizon_sec": 60,
            "ablation_horizon_sec": 30,
            "lgbm_threshold": 0.17,
            "rf_threshold": 0.17,
            "logreg_threshold": 0.40,
            "random_state": 42,
        },
    }

    rel_display = Path("results", "extra", "config.json").as_posix()
    write_lf(cfg_path, json.dumps(config, indent=2) + "\n")
    print(f"Wrote static thresholds to {rel_display}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
