"""Orchestrate results/extra_v2 pipeline via sys.executable."""

import subprocess
import sys
from pathlib import Path


def main() -> int:
    v2_dir = Path(__file__).resolve().parent
    scripts = [
        v2_dir / "init_config_v2.py",
        v2_dir / "compare_mttr_fixed.py",
        v2_dir / "cross_validate_fixed.py",
    ]
    for script in scripts:
        subprocess.run([sys.executable, str(script)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
