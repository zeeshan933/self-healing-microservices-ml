"""Write conservative and sensitive static thresholds plus nested CV config to results/extra_v2/config.json before evaluation."""

import json
from pathlib import Path


def write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalized.encode("utf-8"))


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    cfg_path = out_dir / "config.json"

    config = {
        "static_thresholds": {
            "StaticThreshold_Conservative": {
                "memory_to_limit_ratio_gt": 0.85,
                "p95_latency_ms_gt": 500.0,
                "http_error_rate_gt": 0.20,
                "logic": "OR",
                "consecutive_samples": 2,
            },
            "StaticThreshold_Sensitive": {
                "memory_to_limit_ratio_gt": 0.70,
                "p95_latency_ms_gt": 300.0,
                "http_error_rate_gt": 0.10,
                "logic": "OR",
                "consecutive_samples": 2,
            },
        },
        "cv": {
            "outer_splits": 5,
            "inner_splits": 4,
            "random_seed": 42,
            "threshold_min": 0.10,
            "threshold_max": 0.90,
            "threshold_steps": 81,
            "consecutive_samples_alarm": 2,
            "normal_run_duration_sec": 600.0,
            "lead_target_sec": 30.0,
            "restart_recovery_sec": 5.0,
        },
    }

    write_lf(cfg_path, json.dumps(config, indent=2) + "\n")
    rel_display = Path("results", "extra_v2", "config.json").as_posix()
    print(f"Wrote static threshold baselines and CV settings to {rel_display}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
