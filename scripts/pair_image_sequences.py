#!/usr/bin/env python3
"""
pair_image_sequences.py: Utility to pair and duplicate clean image sequences for Restormer debanding.

Uses f-stop metadata, exposure time, and sequential numbering to match single clean photos
to multiple banded photos in a sequence, then duplicates/renames the clean photos so that
each banded photo has an identically named 1:1 ground-truth counterpart.

Compatible with:
- Datasets/train/DNG/paired (or Datasets/train/paired)
- Pre-separated clean/ & banded/ subdirectories
- Flat/mixed sequence directories
"""

import os
import re
import sys
import shutil
import argparse
from typing import Dict, List, Optional, Tuple, Any

# Image metadata readers
try:
    from PIL import Image
    from PIL.ExifTags import TAGS, IFD
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import tifffile
    TIFFFILE_AVAILABLE = True
except ImportError:
    TIFFFILE_AVAILABLE = False


def extract_seq_num(filename: str) -> int:
    """Extract trailing numeric sequence number from filename (e.g. 'SDIM2591.DNG' -> 2591)."""
    base = os.path.basename(filename)
    stem, _ = os.path.splitext(base)
    matches = re.findall(r'\d+', stem)
    if matches:
        return int(matches[-1])
    return -1


def get_image_metadata(path: str) -> Dict[str, Any]:
    """Extract f-stop (aperture), exposure time, ISO, and timestamp from image EXIF."""
    meta = {
        'fstop': None,
        'exposure_time': None,
        'iso': None,
        'datetime': None,
        'width': None,
        'height': None
    }

    if PIL_AVAILABLE:
        try:
            with Image.open(path) as img:
                meta['width'], meta['height'] = img.size
                exif = img.getexif()
                if exif:
                    # Date from main IFD
                    meta['datetime'] = exif.get(306, None)

                    # Sub-IFD: Exif
                    exif_ifd = exif.get_ifd(IFD.Exif)
                    if exif_ifd:
                        # 33437 = FNumber
                        fnum = exif_ifd.get(33437, None)
                        if fnum is not None:
                            try:
                                meta['fstop'] = float(fnum)
                            except (ValueError, TypeError):
                                pass
                        # 37378 = ApertureValue (APEX: aperture = 2^(val/2))
                        if meta['fstop'] is None:
                            apex_ap = exif_ifd.get(37378, None)
                            if apex_ap is not None:
                                try:
                                    meta['fstop'] = round(float(2 ** (float(apex_ap) / 2.0)), 1)
                                except (ValueError, TypeError):
                                    pass

                        # 33434 = ExposureTime
                        exp = exif_ifd.get(33434, None)
                        if exp is not None:
                            try:
                                meta['exposure_time'] = float(exp)
                            except (ValueError, TypeError):
                                pass

                        # 34855 = ISOSpeedRatings / PhotographicSensitivity
                        iso = exif_ifd.get(34855, None)
                        if iso is not None:
                            try:
                                meta['iso'] = int(iso)
                            except (ValueError, TypeError):
                                pass

                        if not meta['datetime']:
                            meta['datetime'] = exif_ifd.get(36867, None)

            if meta['fstop'] is not None or meta['exposure_time'] is not None:
                return meta
        except Exception:
            pass

    # Fallback to tifffile
    if TIFFFILE_AVAILABLE and meta['fstop'] is None:
        try:
            with tifffile.TiffFile(path) as tif:
                for page in tif.pages:
                    for tag in page.tags.values():
                        tag_name = tag.name.lower()
                        if 'fnumber' in tag_name and meta['fstop'] is None:
                            v = tag.value
                            meta['fstop'] = float(v[0] / v[1]) if isinstance(v, (list, tuple)) else float(v)
                        elif 'exposuretime' in tag_name and meta['exposure_time'] is None:
                            v = tag.value
                            meta['exposure_time'] = float(v[0] / v[1]) if isinstance(v, (list, tuple)) else float(v)
                        elif 'isospeed' in tag_name and meta['iso'] is None:
                            v = tag.value
                            meta['iso'] = int(v[0] if isinstance(v, (list, tuple)) else v)
        except Exception:
            pass

    return meta


def format_exp(exp: Optional[float]) -> str:
    """Format exposure time in human-readable shutter speed (e.g. 1/160s or 0.1s)."""
    if exp is None:
        return "N/A"
    if exp >= 0.5:
        return f"{exp:.2f}s"
    reciprocal = round(1.0 / exp)
    return f"1/{reciprocal}s"


def format_fstop(fstop: Optional[float]) -> str:
    """Format f-stop value."""
    if fstop is None:
        return "f/?"
    return f"f/{fstop:.1f}"


def find_dataset_dir(target_dir: str) -> str:
    """Resolve target directory, handling 'Datasets/train/paired' vs 'Datasets/train/DNG/paired'."""
    if os.path.isdir(target_dir):
        return target_dir

    # Common alternates
    alternates = [
        os.path.join(os.path.dirname(target_dir), "DNG", os.path.basename(target_dir)),
        target_dir.replace("paired", "DNG/paired"),
        "./Datasets/train/DNG/paired",
        "./Datasets/train/paired",
    ]
    for alt in alternates:
        if os.path.isdir(alt):
            print(f"[Info] Target '{target_dir}' not found directly, resolved to: {alt}")
            return alt

    raise FileNotFoundError(f"Could not find valid dataset directory for: {target_dir}")


def pair_from_subdirs(
    clean_dir: str,
    banded_dir: str
) -> List[Dict[str, Any]]:
    """Pair sequences when images are already in separate clean/ and banded/ subfolders."""
    raw_exts = ('.dng', '.DNG', '.cr2', '.CR2', '.arw', '.ARW', '.nef', '.NEF', '.tiff', '.TIFF', '.png', '.jpg')
    clean_files = [
        os.path.join(clean_dir, f) for f in sorted(os.listdir(clean_dir))
        if f.endswith(raw_exts) and os.path.isfile(os.path.join(clean_dir, f))
    ]
    banded_files = [
        os.path.join(banded_dir, f) for f in sorted(os.listdir(banded_dir))
        if f.endswith(raw_exts) and os.path.isfile(os.path.join(banded_dir, f))
    ]

    clean_files.sort(key=extract_seq_num)
    banded_files.sort(key=extract_seq_num)

    clean_nums = [extract_seq_num(f) for f in clean_files]
    sequences = []

    for i, c_file in enumerate(clean_files):
        c_num = clean_nums[i]
        next_c_num = clean_nums[i + 1] if i + 1 < len(clean_files) else float('inf')

        # Banded files belonging to this clean photo
        matched_banded = [
            b for b in banded_files
            if c_num < extract_seq_num(b) < next_c_num
        ]

        c_meta = get_image_metadata(c_file)
        b_meta_list = [(b, get_image_metadata(b)) for b in matched_banded]

        sequences.append({
            'clean_path': c_file,
            'clean_num': c_num,
            'clean_meta': c_meta,
            'banded_items': b_meta_list,
        })

    return sequences


def pair_from_flat_dir(flat_dir: str) -> List[Dict[str, Any]]:
    """
    Detect sequences and determine clean vs banded photos in a flat directory using
    lowest f-stop, exposure time (longest shutter speed), and sequential numbering.
    """
    raw_exts = ('.dng', '.DNG', '.cr2', '.CR2', '.arw', '.ARW', '.nef', '.NEF', '.tiff', '.TIFF', '.png', '.jpg')
    all_files = [
        os.path.join(flat_dir, f) for f in sorted(os.listdir(flat_dir))
        if f.endswith(raw_exts) and os.path.isfile(os.path.join(flat_dir, f))
    ]
    all_files.sort(key=extract_seq_num)

    if not all_files:
        return []

    # Read metadata for all files
    items = []
    for f in all_files:
        items.append({
            'path': f,
            'num': extract_seq_num(f),
            'meta': get_image_metadata(f)
        })

    # Cluster into bursts / sequences based on sequential numbering and exposure shifts
    sequences = []
    current_cluster = [items[0]]

    for it in items[1:]:
        prev = current_cluster[-1]
        # Check sequence gap or burst boundary
        num_gap = it['num'] - prev['num']
        
        # New sequence triggers:
        # 1. Number gap > 10
        # 2. Strong increase in exposure time (indicating a reset to long-exposure baseline)
        prev_exp = prev['meta']['exposure_time'] or 0.0
        curr_exp = it['meta']['exposure_time'] or 0.0
        is_exposure_reset = (curr_exp >= 0.05 and prev_exp < 0.02)

        if num_gap > 10 or is_exposure_reset:
            sequences.append(current_cluster)
            current_cluster = [it]
        else:
            current_cluster.append(it)
    if current_cluster:
        sequences.append(current_cluster)

    # Within each sequence, identify the clean image:
    # 1. Lowest f-stop
    # 2. Longest exposure time (lowest shutter speed)
    # 3. Lowest ISO
    # 4. Earliest sequence number in the cluster
    result = []
    for cluster in sequences:
        def clean_score(item):
            f = item['meta']['fstop'] or 99.0
            exp = -(item['meta']['exposure_time'] or 0.0) # Longest exposure first
            iso = item['meta']['iso'] or 99999
            num = item['num']
            return (f, exp, iso, num)

        sorted_cluster = sorted(cluster, key=clean_score)
        clean_item = sorted_cluster[0]
        banded_items = [
            (it['path'], it['meta'])
            for it in cluster
            if it['path'] != clean_item['path']
        ]

        result.append({
            'clean_path': clean_item['path'],
            'clean_num': clean_item['num'],
            'clean_meta': clean_item['meta'],
            'banded_items': banded_items
        })

    return result


def duplicate_file(src: str, dst: str, method: str = 'copy'):
    """Duplicate file using copy, hardlink, or symlink."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)

    if method == 'hardlink':
        os.link(src, dst)
    elif method == 'symlink':
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def run_pairing(
    dataset_dir: str,
    method: str = 'copy',
    archive_originals: bool = True,
    dry_run: bool = False
):
    target_dir = find_dataset_dir(dataset_dir)
    clean_subdir = os.path.join(target_dir, 'clean')
    banded_subdir = os.path.join(target_dir, 'banded')

    if os.path.isdir(clean_subdir) and os.path.isdir(banded_subdir):
        print(f"[Mode] Detected pre-split clean/ and banded/ directories in: {target_dir}")
        sequences = pair_from_subdirs(clean_subdir, banded_subdir)
    else:
        print(f"[Mode] Processing flat directory: {target_dir}")
        sequences = pair_from_flat_dir(target_dir)
        clean_subdir = os.path.join(target_dir, 'clean')
        banded_subdir = os.path.join(target_dir, 'banded')

    total_clean = len(sequences)
    total_banded = sum(len(s['banded_items']) for s in sequences)

    print("=" * 80)
    print(f"IMAGE SEQUENCE PAIRING REPORT ({'DRY RUN' if dry_run else 'EXECUTION'})")
    print(f"Dataset root:     {target_dir}")
    print(f"Duplication mode: {method.upper()}")
    print(f"Archive clean:    {archive_originals}")
    print(f"Found sequences:  {total_clean} clean references -> {total_banded} banded targets")
    print("=" * 80)

    # Detailed sequence preview
    for idx, seq in enumerate(sequences, 1):
        c_name = os.path.basename(seq['clean_path'])
        c_fstop = format_fstop(seq['clean_meta']['fstop'])
        c_exp = format_exp(seq['clean_meta']['exposure_time'])
        c_iso = f"ISO {seq['clean_meta']['iso']}" if seq['clean_meta']['iso'] else "ISO N/A"
        banded_count = len(seq['banded_items'])

        print(f"\n[Sequence #{idx:02d}] Clean: {c_name} ({c_fstop}, {c_exp}, {c_iso}) -> {banded_count} banded:")
        for b_path, b_meta in seq['banded_items']:
            b_name = os.path.basename(b_path)
            b_fstop = format_fstop(b_meta['fstop'])
            b_exp = format_exp(b_meta['exposure_time'])
            b_iso = f"ISO {b_meta['iso']}" if b_meta['iso'] else "ISO N/A"
            dest_name = b_name  # Identical 1:1 match for Restormer
            print(f"  └── Banded: {b_name} ({b_fstop}, {b_exp}, {b_iso})")
            print(f"      GT Copy: clean/{dest_name} <== (from {c_name})")

    print("\n" + "=" * 80)

    if dry_run:
        print(f"[Dry Run Complete] No files were modified. Run without --dry-run to apply changes.")
        return

    # Perform actual operations
    print(f"[Execution] Duplicating {total_banded} clean GT files matching banded photos...")
    created_count = 0
    originals_to_archive = set()

    for seq in sequences:
        c_src = seq['clean_path']
        originals_to_archive.add(c_src)

        for b_path, _ in seq['banded_items']:
            b_name = os.path.basename(b_path)
            dest_gt = os.path.join(clean_subdir, b_name)

            duplicate_file(c_src, dest_gt, method=method)
            created_count += 1

    print(f"[Success] Created {created_count} clean GT paired duplicates in '{clean_subdir}'.")

    # Handle original clean files
    if archive_originals:
        archive_dir = os.path.join(clean_subdir, 'originals')
        os.makedirs(archive_dir, exist_ok=True)
        archived_count = 0
        for orig in originals_to_archive:
            if os.path.exists(orig):
                orig_name = os.path.basename(orig)
                dst = os.path.join(archive_dir, orig_name)
                # If orig is already in clean_subdir and not a destination itself
                if os.path.abspath(orig) != os.path.abspath(dst):
                    shutil.move(orig, dst)
                    archived_count += 1
        print(f"[Success] Moved {archived_count} original reference clean files to '{archive_dir}'.")
        print(f"[Ready] 'clean/' now contains exactly {created_count} files matching 1:1 with 'banded/'.")


def main():
    parser = argparse.ArgumentParser(
        description="Automatically match, rename, and duplicate image sequences for Restormer debanding."
    )
    parser.add_argument(
        '--dataset-dir', '-d',
        type=str,
        default='Datasets/train/DNG/paired',
        help="Path to paired dataset root (default: Datasets/train/DNG/paired)."
    )
    parser.add_argument(
        '--method', '-m',
        choices=['copy', 'hardlink', 'symlink'],
        default='copy',
        help="Duplication method: 'copy' (default), 'hardlink' (0 disk space, instant), 'symlink'."
    )
    parser.add_argument(
        '--keep-clean-in-place',
        action='store_true',
        help="Keep original clean single files directly in clean/ rather than moving to clean/originals/."
    )
    parser.add_argument(
        '--dry-run', '-n',
        action='store_true',
        help="Preview all matches and actions without making any disk modifications."
    )

    args = parser.parse_args()

    run_pairing(
        dataset_dir=args.dataset_dir,
        method=args.method,
        archive_originals=(not args.keep_clean_in_place),
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()
