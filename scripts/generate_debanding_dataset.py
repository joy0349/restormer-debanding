"""
Utility to generate paired clean and banded RAW DNG datasets for Restormer training.

Takes a directory of clean RAW DNG files (or creates synthetic ones) and applies
physically parameterized synthetic rolling shutter banding (sine, square, PWM, chromatic)
to generate corresponding LQ files.

Example:
    python generate_debanding_dataset.py --input_dir ./Datasets/clean_dng/ --output_dir ./Datasets/train/DNG/
"""

import argparse
import os
import glob
import random
from tqdm import tqdm

from synthetic_banding import (
    BandingConfig,
    apply_banding_to_dng,
    create_synthetic_dng
)


def generate_pairs(
    input_dir: str,
    output_dir: str,
    num_synthetic_samples: int = 10,
    shape: tuple = (512, 512)
):
    gt_dir = os.path.join(output_dir, 'clean')
    lq_dir = os.path.join(output_dir, 'banded')
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(lq_dir, exist_ok=True)

    input_files = []
    if os.path.isdir(input_dir):
        input_files = sorted(glob.glob(os.path.join(input_dir, '*.dng')) +
                             glob.glob(os.path.join(input_dir, '*.DNG')))

    if not input_files:
        print(f"No existing DNG files found in {input_dir}. Generating {num_synthetic_samples} synthetic DNGs...")
        for i in range(num_synthetic_samples):
            fname = f"sample_{i:04d}.dng"
            dst_gt = os.path.join(gt_dir, fname)
            create_synthetic_dng(
                dst_gt,
                shape=shape,
                pattern=random.choice(['RGGB', 'BGGR', 'GRBG']),
                black_level=512.0,
                white_level=16383.0,
                scene_type=random.choice(['gradient', 'patches', 'uniform'])
            )
            input_files.append(dst_gt)
    else:
        # Copy or symlink to clean folder
        for src in input_files:
            dst_gt = os.path.join(gt_dir, os.path.basename(src))
            if not os.path.exists(dst_gt):
                import shutil
                shutil.copy2(src, dst_gt)

    print(f"Generating banded counterparts for {len(input_files)} DNG files...")
    for gt_path in tqdm(input_files):
        fname = os.path.basename(gt_path)
        out_lq_path = os.path.join(lq_dir, fname)

        # Randomize rolling shutter flicker parameters
        waveform = random.choice(['sine', 'square', 'smoothed_square'])
        freq = random.uniform(3.0, 24.0)
        amp = random.uniform(0.15, 0.45)
        shift = random.uniform(0.0, 6.28)
        duty = random.uniform(0.35, 0.65)

        # 30% chance of chromatic phosphor/flicker shift
        if random.random() < 0.3:
            chrom_shifts = (0.0, random.uniform(0.2, 0.8), random.uniform(0.2, 0.8), 0.0)
            amp_tuple = (amp * 1.2, amp * 0.8, amp * 0.8, amp * 1.2)
        else:
            chrom_shifts = None
            amp_tuple = amp

        cfg = BandingConfig(
            waveform=waveform,
            frequency=freq,
            amplitude=amp_tuple,
            shift=shift,
            duty_cycle=duty,
            orientation='horizontal',
            chromatic_shifts=chrom_shifts
        )

        apply_banding_to_dng(gt_path, out_lq_path, cfg)

    print(f"Done! Clean DNGs: {gt_dir}")
    print(f"      Banded DNGs: {lq_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate paired clean/banded RAW DNG dataset.")
    parser.add_argument("--input_dir", type=str, default="./Datasets/raw_input", help="Directory of source clean DNG files.")
    parser.add_argument("--output_dir", type=str, default="./Datasets/train/DNG", help="Destination paired dataset folder.")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of synthetic samples to generate if input_dir is empty.")
    args = parser.parse_args()

    generate_pairs(args.input_dir, args.output_dir, num_synthetic_samples=args.num_samples)


if __name__ == "__main__":
    main()
