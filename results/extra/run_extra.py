"""Orchestrate extra ML paper analyses using sys.executable."""

import subprocess
import sys
from pathlib import Path


def main() -> int:
    extra_dir = Path(__file__).resolve().parent
    steps = [
        extra_dir / "init_config.py",
        extra_dir / "evaluate_extra.py",
    ]
    for script in steps:
        subprocess.run([sys.executable, str(script)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
