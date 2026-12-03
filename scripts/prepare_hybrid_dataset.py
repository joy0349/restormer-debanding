"""
Prepare hybrid dataset: stratified scene-cluster split for Bayer RAW DNG debanding.
Organizes clean and banded RAW DNG files into Train and Validation sets without scene leakage.
"""

import os
import shutil
import glob
import json
from typing import List, Tuple, Dict


def extract_id(filename: str) -> int:
    stem = os.path.splitext(os.path.basename(filename))[0]
    digits = ''.join(c for c in stem if c.isdigit())
    return int(digits) if digits else 0


def group_scenes(clean_dir: str, banded_dir: str) -> Dict[str, Dict]:
    clean_files = sorted(glob.glob(os.path.join(clean_dir, '*.DNG')) + glob.glob(os.path.join(clean_dir, '*.dng')))
    banded_files = sorted(glob.glob(os.path.join(banded_dir, '*.DNG')) + glob.glob(os.path.join(banded_dir, '*.dng')))

    clean_items = [(extract_id(f), f) for f in clean_files]
    clean_items.sort(key=lambda x: x[0])

    banded_items = [(extract_id(f), f) for f in banded_files]
    banded_items.sort(key=lambda x: x[0])

    scenes = {}
    for c_id, c_path in clean_items:
        stem = os.path.splitext(os.path.basename(c_path))[0]
        scenes[stem] = {
            'clean_id': c_id,
            'clean_path': c_path,
            'clean_name': os.path.basename(c_path),
            'banded_files': []
        }

    for b_id, b_path in banded_items:
        # Find closest preceding clean scene
        cand = [c for c in clean_items if c[0] <= b_id]
        if cand:
            closest_clean = cand[-1]
            c_stem = os.path.splitext(os.path.basename(closest_clean[1]))[0]
            scenes[c_stem]['banded_files'].append(b_path)
        else:
            first_stem = os.path.splitext(os.path.basename(clean_items[0][1]))[0]
            scenes[first_stem]['banded_files'].append(b_path)

    return scenes


def split_scenes(
    scenes: Dict[str, Dict],
    val_scene_stems: List[str],
    train_clean_dir: str,
    train_banded_dir: str,
    val_clean_dir: str,
    val_banded_dir: str
):
    os.makedirs(train_clean_dir, exist_ok=True)
    os.makedirs(train_banded_dir, exist_ok=True)
    os.makedirs(val_clean_dir, exist_ok=True)
    os.makedirs(val_banded_dir, exist_ok=True)

    train_pairs = []
    val_pairs = []

    for stem, data in scenes.items():
        is_val = stem in val_scene_stems
        target_clean_dir = val_clean_dir if is_val else train_clean_dir
        target_banded_dir = val_banded_dir if is_val else train_banded_dir

        c_src = data['clean_path']
        c_dst = os.path.join(target_clean_dir, data['clean_name'])
        if os.path.abspath(c_src) != os.path.abspath(c_dst):
            shutil.move(c_src, c_dst)
            data['clean_path'] = c_dst

        for b_src in data['banded_files']:
            b_name = os.path.basename(b_src)
            b_dst = os.path.join(target_banded_dir, b_name)
            if os.path.abspath(b_src) != os.path.abspath(b_dst):
                shutil.move(b_src, b_dst)
            pair_entry = {'banded': b_dst, 'clean': c_dst}
            if is_val:
                val_pairs.append(pair_entry)
            else:
                train_pairs.append(pair_entry)

    print(f"Split complete:")
    print(f"  Train: {len(scenes) - len(val_scene_stems)} scenes, {len(train_pairs)} pairs")
    print(f"  Val:   {len(val_scene_stems)} scenes, {len(val_pairs)} pairs")

    return train_pairs, val_pairs


if __name__ == '__main__':
    train_clean = './Datasets/train/DNG/paired/clean'
    train_banded = './Datasets/train/DNG/paired/banded'
    val_clean = './Datasets/val/DNG/clean'
    val_banded = './Datasets/val/DNG/banded'

    # Check existing files in both train and val in case some are already moved
    current_clean_files = glob.glob(os.path.join(train_clean, '*.DNG')) + glob.glob(os.path.join(val_clean, '*.DNG'))
    current_banded_files = glob.glob(os.path.join(train_banded, '*.DNG')) + glob.glob(os.path.join(val_banded, '*.DNG'))

    all_scenes = group_scenes(
        clean_dir=train_clean if glob.glob(os.path.join(train_clean, '*.DNG')) else val_clean,
        banded_dir=train_banded if glob.glob(os.path.join(train_banded, '*.DNG')) else val_banded
    )

    # 3 diverse validation scenes:
    val_candidates = ['SDIM2622', 'SDIM2675', 'SDIM2714']
    # Filter to only candidates that exist in all_scenes
    val_scenes = [s for s in val_candidates if s in all_scenes]
    if not val_scenes:
        val_scenes = list(all_scenes.keys())[-2:]

    print(f"Selecting validation scenes: {val_scenes}")
    split_scenes(all_scenes, val_scenes, train_clean, train_banded, val_clean, val_banded)
