"""Reproducible evaluation entry point for Restormer RAW DNG Debanding."""

import argparse
import subprocess
import sys
from src.utils.reproducibility import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Restormer RAW DNG Debanding.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args, unknown = parser.parse_known_args()

    set_seed(args.seed)
    cmd = [sys.executable, "scripts/evaluate_debanding_suite.py", *unknown]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
