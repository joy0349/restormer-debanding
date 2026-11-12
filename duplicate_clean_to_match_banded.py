"""
Duplicate/Link clean DNG reference shots to match corresponding banded filenames 1:1.
Supports both hard links (zero extra disk space) and full copies.
"""

import os
import glob
import shutil
import argparse
from typing import List, Tuple, Dict


def extract_id(filename: str) -> int:
    stem = os.path.splitext(os.path.basename(filename))[0]
    digits = ''.join(c for c in stem if c.isdigit())
    return int(digits) if digits else 0


def duplicate_clean_for_dir(clean_dir: str, banded_dir: str, use_copy: bool = False):
    clean_files = sorted(glob.glob(os.path.join(clean_dir, '*.DNG')) + glob.glob(os.path.join(clean_dir, '*.dng')))
    banded_files = sorted(glob.glob(os.path.join(banded_dir, '*.DNG')) + glob.glob(os.path.join(banded_dir, '*.dng')))

    if not clean_files or not banded_files:
        print(f"Skipping {clean_dir}: clean={len(clean_files)}, banded={len(banded_files)}")
        return

    clean_items = [(extract_id(f), f) for f in clean_files]
    clean_items.sort(key=lambda x: x[0])

    print(f"\nProcessing {clean_dir} ({len(clean_files)} clean reference scenes, {len(banded_files)} banded files):")
    created_count = 0
    already_exists = 0

    for b_path in banded_files:
        b_name = os.path.basename(b_path)
        b_id = extract_id(b_name)
        target_clean_path = os.path.join(clean_dir, b_name)

        if os.path.exists(target_clean_path):
            already_exists += 1
            continue

        # Find closest clean reference scene with id <= b_id
        cand = [c for c in clean_items if c[0] <= b_id]
        clean_src = cand[-1][1] if cand else clean_items[0][1]

        if use_copy:
            shutil.copy2(clean_src, target_clean_path)
        else:
            try:
                os.link(clean_src, target_clean_path)
            except OSError:
                shutil.copy2(clean_src, target_clean_path)

        created_count += 1

    print(f"  Created: {created_count} matching clean files ({'copies' if use_copy else 'hard links'})")
    print(f"  Already existed: {already_exists}")
    print(f"  Total clean files in folder: {len(glob.glob(os.path.join(clean_dir, '*.DNG')))}")


def main():
    parser = argparse.ArgumentParser(description="Duplicate clean DNGs to match banded files 1:1.")
    parser.add_argument('--use_copy', action='store_true', help="Make full copies instead of hard links.")
    args = parser.parse_args()

    duplicate_clean_for_dir(
        clean_dir='./Datasets/train/DNG/paired/clean',
        banded_dir='./Datasets/train/DNG/paired/banded',
        use_copy=args.use_copy
    )
    duplicate_clean_for_dir(
        clean_dir='./Datasets/val/DNG/clean',
        banded_dir='./Datasets/val/DNG/banded',
        use_copy=args.use_copy
    )


if __name__ == '__main__':
    main()
