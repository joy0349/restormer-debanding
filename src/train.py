"""Reproducible training entry point for Restormer RAW DNG Debanding."""

import argparse
import subprocess
import sys
from src.utils.reproducibility import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Restormer RAW DNG Debanding model.")
    parser.add_argument(
        "-opt",
        type=str,
        default="Options/Debanding_Restormer_RAW_Stage3b_Extended.yml",
        help="Path to YAML training configuration file.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args, unknown = parser.parse_known_args()

    set_seed(args.seed)
    cmd = [sys.executable, "basicsr/train.py", "-opt", args.opt, *unknown]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
