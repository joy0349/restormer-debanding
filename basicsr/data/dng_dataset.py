"""
RAW DNG Paired Dataset for Restormer Electronic Rolling Shutter Debanding.

Loads Bayer CFA RAW data from .dng files, extracts Black/White level pedestals,
normalizes into linear [0, 1] photon space, and unpacks the 2D Bayer mosaic into a
4-channel representation (R, Gr, Gb, B).

Supports 8:1 vertical aspect ratio patch cropping (e.g. 256x32 or 512x64) and on-the-fly
synthetic rolling shutter banding generation using synthetic_banding.py.
"""

import os
import random
import glob
from typing import Tuple, List, Dict, Any, Optional, Union

import numpy as np
import tifffile
import torch
from torch.utils import data as data

from synthetic_banding import (
    BandingConfig,
    generate_banding_profile,
    generate_2d_illumination_mask,
    apply_banding_to_raw,
    get_cfa_channel_mask
)


def unpack_bayer_to_4ch(raw_cfa: np.ndarray, pattern: str = 'RGGB') -> np.ndarray:
    """Unpack a 2D Bayer CFA array (H, W) into a 4-channel array (H/2, W/2, 4).

    Order of channels: [R, Gr, Gb, B].
    """
    h, w = raw_cfa.shape[:2]
    h2, w2 = h // 2, w // 2

    # Crop to even dimensions if odd
    cfa = raw_cfa[:h2 * 2, :w2 * 2]

    pattern = pattern.upper()
    if pattern == 'RGGB':
        r  = cfa[0::2, 0::2]
        gr = cfa[0::2, 1::2]
        gb = cfa[1::2, 0::2]
        b  = cfa[1::2, 1::2]
    elif pattern == 'BGGR':
        b  = cfa[0::2, 0::2]
        gb = cfa[0::2, 1::2]
        gr = cfa[1::2, 0::2]
        r  = cfa[1::2, 1::2]
    elif pattern == 'GRBG':
        gr = cfa[0::2, 0::2]
        r  = cfa[0::2, 1::2]
        b  = cfa[1::2, 0::2]
        gb = cfa[1::2, 1::2]
    elif pattern == 'GBRG':
        gb = cfa[0::2, 0::2]
        b  = cfa[0::2, 1::2]
        r  = cfa[1::2, 0::2]
        gr = cfa[1::2, 1::2]
    else:
        # Default RGGB layout
        r  = cfa[0::2, 0::2]
        gr = cfa[0::2, 1::2]
        gb = cfa[1::2, 0::2]
        b  = cfa[1::2, 1::2]

    return np.stack([r, gr, gb, b], axis=-1)


def pack_4ch_to_bayer(unpacked: np.ndarray, pattern: str = 'RGGB') -> np.ndarray:
    """Repack a 4-channel array (H/2, W/2, 4) back into a 2D Bayer CFA array (H, W)."""
    h2, w2, _ = unpacked.shape
    h, w = h2 * 2, w2 * 2
    bayer = np.zeros((h, w), dtype=unpacked.dtype)

    r  = unpacked[:, :, 0]
    gr = unpacked[:, :, 1]
    gb = unpacked[:, :, 2]
    b  = unpacked[:, :, 3]

    pattern = pattern.upper()
    if pattern == 'RGGB':
        bayer[0::2, 0::2] = r
        bayer[0::2, 1::2] = gr
        bayer[1::2, 0::2] = gb
        bayer[1::2, 1::2] = b
    elif pattern == 'BGGR':
        bayer[0::2, 0::2] = b
        bayer[0::2, 1::2] = gb
        bayer[1::2, 0::2] = gr
        bayer[1::2, 1::2] = r
    elif pattern == 'GRBG':
        bayer[0::2, 0::2] = gr
        bayer[0::2, 1::2] = r
        bayer[1::2, 0::2] = b
        bayer[1::2, 1::2] = gb
    elif pattern == 'GBRG':
        bayer[0::2, 0::2] = gb
        bayer[0::2, 1::2] = b
        bayer[1::2, 0::2] = r
        bayer[1::2, 1::2] = gr

    return bayer


def rotate_cfa_90cw(cfa: np.ndarray, pattern: str = 'RGGB') -> Tuple[np.ndarray, str]:
    """Rotate a 2D Bayer CFA array 90 degrees clockwise and transform the CFA pattern string.

    Bayer CFA rotation transformations (90 deg CW):
        RGGB -> GRBG
        BGGR -> GBRG
        GRBG -> BGGR
        GBRG -> RGGB

    Args:
        cfa: 2D (H, W) Bayer mosaic array.
        pattern: Bayer CFA pattern string ('RGGB', 'BGGR', 'GRBG', 'GBRG').

    Returns:
        rotated_cfa: 2D (W, H) rotated array.
        new_pattern: Updated Bayer CFA pattern string.
    """
    h, w = cfa.shape[:2]
    # Crop to even dimensions if odd before rotating
    cfa_even = cfa[:(h // 2) * 2, :(w // 2) * 2]
    rotated = np.rot90(cfa_even, k=-1)

    cw_map = {
        'RGGB': 'GRBG',
        'BGGR': 'GBRG',
        'GRBG': 'BGGR',
        'GBRG': 'RGGB',
    }
    pattern_upper = pattern.upper()
    new_pattern = cw_map.get(pattern_upper, pattern_upper)
    return np.ascontiguousarray(rotated), new_pattern


def smooth_1d_vertical(profile_2d: np.ndarray, window: int = 129) -> np.ndarray:
    """Reflection-padded 1D vertical moving average filter along axis 0.

    Args:
        profile_2d: Array of shape (H, C).
        window: Odd smoothing window length in unpacked rows.
    Returns:
        Smoothed array of shape (H, C).
    """
    h, c = profile_2d.shape
    if h <= 3:
        return np.mean(profile_2d, axis=0, keepdims=True).repeat(h, axis=0)
    win = min(int(window), h if h % 2 == 1 else h - 1)
    if win < 3:
        win = 3
    if win % 2 == 0:
        win -= 1
    pad = win // 2
    padded = np.pad(profile_2d, ((pad, pad), (0, 0)), mode='reflect')
    # Cumulative sum for O(H) exact box filtering
    csum = np.cumsum(np.vstack([np.zeros((1, c), dtype=np.float64), padded.astype(np.float64)]), axis=0)
    smoothed = (csum[win:win + h, :] - csum[:h, :]) / float(win)
    return smoothed.astype(np.float32)


def compute_bayer_row_means_4ch(
    raw_cfa: np.ndarray,
    pattern: str = 'RGGB',
    trim_ratio: float = 0.0,
    edge_thresh: float = 0.035,
    highlight_thresh: float = 0.65
) -> np.ndarray:
    """Compute full-width horizontal row means for each of the 4 Bayer channels
    with 2D edge and highlight masking.

    Rejects pixels with (grad_x + grad_y >= edge_thresh) and (sub >= highlight_thresh).
    Interpolates any fully masked rows from adjacent valid rows to eliminate window ringing.

    Args:
        raw_cfa: 2D (H, W) Bayer mosaic array.
        pattern: Bayer pattern string.
        trim_ratio: Optional fraction of columns to trim from each tail (e.g. 0.15) to
            further reject localized outliers.
        edge_thresh: Gradient magnitude threshold for 2D edge rejection (default 0.035).
        highlight_thresh: Highlight threshold for specular/window rejection (default 0.65).
    Returns:
        row_means: (H//2, 4) float32 array in [R, Gr, Gb, B] order.
    """
    h, w = raw_cfa.shape[:2]
    h2, w2 = h // 2, w // 2
    cfa = raw_cfa[:h2 * 2, :w2 * 2]

    def _calc_masked_sub(sub):
        if edge_thresh is not None and edge_thresh > 0.0:
            grad_x = np.abs(sub[:, 1:] - sub[:, :-1])
            grad_x = np.pad(grad_x, ((0, 0), (0, 1)), mode='edge')
            grad_y = np.abs(sub[1:, :] - sub[:-1, :])
            grad_y = np.pad(grad_y, ((0, 1), (0, 0)), mode='edge')
            grad_mag = grad_x + grad_y
            valid_edge = (grad_mag < edge_thresh)
        else:
            valid_edge = np.ones_like(sub, dtype=bool)

        if highlight_thresh is not None and highlight_thresh > 0.0:
            valid_hl = (sub < highlight_thresh)
        else:
            valid_hl = np.ones_like(sub, dtype=bool)

        valid = valid_edge & valid_hl & (sub > 0.001)

        row_means = np.zeros(h2, dtype=np.float32)
        valid_rows = np.zeros(h2, dtype=bool)
        min_pixels = max(1, min(w2, max(4, int(w2 * 0.05))))

        for y in range(h2):
            v = valid[y]
            cnt = int(np.sum(v))
            if cnt >= min_pixels:
                row_pixels = sub[y, v]
                if trim_ratio > 0.0 and cnt >= 16:
                    t = int(cnt * trim_ratio)
                    if cnt - 2 * t >= 1:
                        sorted_p = np.sort(row_pixels)
                        row_means[y] = np.mean(sorted_p[t:cnt - t], dtype=np.float64)
                    else:
                        row_means[y] = np.mean(row_pixels, dtype=np.float64)
                else:
                    row_means[y] = np.mean(row_pixels, dtype=np.float64)
                valid_rows[y] = True

        if np.any(valid_rows):
            all_y = np.arange(h2)
            valid_y = all_y[valid_rows]
            if len(valid_y) < h2:
                row_means[~valid_rows] = np.interp(all_y[~valid_rows], valid_y, row_means[valid_rows])
        else:
            # Fallback if no valid pixels across entire sub-array
            if trim_ratio > 0.0 and w2 > 8:
                t = int(w2 * trim_ratio)
                arr_sort = np.sort(sub, axis=1)
                row_means = np.mean(arr_sort[:, t:w2 - t], axis=1, dtype=np.float64).astype(np.float32)
            else:
                row_means = np.mean(sub, axis=1, dtype=np.float64).astype(np.float32)

        return row_means.astype(np.float32)

    c00 = _calc_masked_sub(cfa[0::2, 0::2])
    c01 = _calc_masked_sub(cfa[0::2, 1::2])
    c10 = _calc_masked_sub(cfa[1::2, 0::2])
    c11 = _calc_masked_sub(cfa[1::2, 1::2])

    pattern = pattern.upper()
    if pattern == 'RGGB':
        return np.stack([c00, c01, c10, c11], axis=-1)
    elif pattern == 'BGGR':
        return np.stack([c11, c10, c01, c00], axis=-1)
    elif pattern == 'GRBG':
        return np.stack([c01, c00, c11, c10], axis=-1)
    elif pattern == 'GBRG':
        return np.stack([c10, c11, c00, c01], axis=-1)
    return np.stack([c00, c01, c10, c11], axis=-1)


def compute_regional_row_osc_4ch(
    raw_cfa: np.ndarray,
    left_2d: int,
    crop_w_2d: int,
    pattern: str = 'RGGB',
    region_expand: int = 8,
    trend_window: int = 129,
    trim_ratio: float = 0.15,
    edge_thresh: float = 0.035,
    highlight_thresh: float = 0.65
) -> np.ndarray:
    """Compute regional horizontal row oscillation around [left_2d, left_2d + crop_w_2d].

    By averaging over a regional column band with 2D edge and highlight masking and
    trimmed mean (trim_ratio=0.15), localized light sources (windows, lamps) are rejected,
    completely decoupling 2D window illuminance from 1D row profile features.
    """
    h, w = raw_cfa.shape[:2]
    reg_w = min(w, max(crop_w_2d * region_expand, 256))
    reg_w = (reg_w // 2) * 2
    center_x = left_2d + crop_w_2d // 2
    x1 = max(0, min(w - reg_w, center_x - reg_w // 2))
    x1 = (x1 // 2) * 2
    x2 = min(w, x1 + reg_w)

    regional_strip = raw_cfa[:, x1:x2]
    reg_means = compute_bayer_row_means_4ch(
        regional_strip, pattern=pattern, trim_ratio=trim_ratio,
        edge_thresh=edge_thresh, highlight_thresh=highlight_thresh
    )
    reg_trend = smooth_1d_vertical(reg_means, window=trend_window)
    return (reg_means - reg_trend).astype(np.float32)


def compute_row_coherence_profile(
    lq_4ch: np.ndarray,
    reg_osc_slice: np.ndarray,
    trend_window: int = 513
) -> np.ndarray:
    """Compute per-row local-to-regional banding coherence score in [0, 1] of shape (H_p, 1).

    Measures whether the local patch rows actually oscillate in phase with the regional
    scanline profile (high on illuminated banded regions, near zero on unbanded regions).
    """
    patch_row_mean = np.mean(lq_4ch, axis=1).astype(np.float32)
    patch_row_trend = smooth_1d_vertical(patch_row_mean, window=min(trend_window, lq_4ch.shape[0]))
    patch_osc = patch_row_mean - patch_row_trend

    # Smooth sliding vertical dot-product correlation between patch_osc and reg_osc_slice
    prod = np.mean(patch_osc * reg_osc_slice, axis=-1, keepdims=True)
    norm_p = np.mean(patch_osc ** 2, axis=-1, keepdims=True)
    norm_r = np.mean(reg_osc_slice ** 2, axis=-1, keepdims=True)

    prod_s = smooth_1d_vertical(prod, window=17)
    denom = np.sqrt(smooth_1d_vertical(norm_p, window=17) * smooth_1d_vertical(norm_r, window=17) + 1e-7)
    corr = np.clip(prod_s / denom, 0.0, 1.0)
    # Gate by regional amplitude so pure noise doesn't trigger high coherence
    amp_gate = np.clip(np.sqrt(smooth_1d_vertical(norm_r, window=17)) / 0.003, 0.0, 1.0)
    return (corr * amp_gate).astype(np.float32)


def align_bayer_exposure(
    lq_bayer: np.ndarray,
    gt_bayer: np.ndarray,
    pattern: str = 'RGGB'
) -> np.ndarray:
    """Align global per-channel exposure of real paired LQ to GT using non-saturated pixels.

    Locks Gr and Gb to share an identical green scalar gain g_ratio, and clamps
    R and B gains within [0.99 * g_ratio, 1.01 * g_ratio] to strictly preserve chromaticity.
    """
    h, w = min(lq_bayer.shape[0], gt_bayer.shape[0]), min(lq_bayer.shape[1], gt_bayer.shape[1])
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    lq_aligned = lq_bayer[:h2, :w2].copy()
    gt_ref = gt_bayer[:h2, :w2]

    pat = pattern.upper()
    if pat == 'RGGB':
        ch_map = {(0, 0): 'R', (0, 1): 'Gr', (1, 0): 'Gb', (1, 1): 'B'}
    elif pat == 'BGGR':
        ch_map = {(0, 0): 'B', (0, 1): 'Gb', (1, 0): 'Gr', (1, 1): 'R'}
    elif pat == 'GRBG':
        ch_map = {(0, 0): 'Gr', (0, 1): 'R', (1, 0): 'B', (1, 1): 'Gb'}
    elif pat == 'GBRG':
        ch_map = {(0, 0): 'Gb', (0, 1): 'B', (1, 0): 'R', (1, 1): 'Gr'}
    else:
        ch_map = {(0, 0): 'R', (0, 1): 'Gr', (1, 0): 'Gb', (1, 1): 'B'}

    raw_ratios = {}
    for (dy, dx), ch in ch_map.items():
        lq_sub = lq_aligned[dy::2, dx::2]
        gt_sub = gt_ref[dy::2, dx::2]
        valid = (lq_sub > 0.005) & (lq_sub < 0.95) & (gt_sub > 0.005) & (gt_sub < 0.95)
        if np.any(valid):
            lq_mean = float(np.mean(lq_sub[valid]))
            gt_mean = float(np.mean(gt_sub[valid]))
        else:
            lq_mean = float(np.mean(lq_sub))
            gt_mean = float(np.mean(gt_sub))
        raw_ratios[ch] = float(np.clip(gt_mean / lq_mean, 0.25, 4.0)) if lq_mean > 1e-4 else 1.0

    # Shared green scalar gain
    g_ratio = 0.5 * (raw_ratios['Gr'] + raw_ratios['Gb'])
    final_ratios = {
        'Gr': g_ratio,
        'Gb': g_ratio,
        'R': float(np.clip(raw_ratios['R'], 0.99 * g_ratio, 1.01 * g_ratio)),
        'B': float(np.clip(raw_ratios['B'], 0.99 * g_ratio, 1.01 * g_ratio)),
    }

    for (dy, dx), ch in ch_map.items():
        lq_sub = lq_aligned[dy::2, dx::2]
        lq_aligned[dy::2, dx::2] = np.clip(lq_sub * final_ratios[ch], 0.0, 1.0)
    return lq_aligned


def build_global_context_patch(
    lq_4ch: np.ndarray,
    row_osc_slice: np.ndarray,
    y_coord_slice: np.ndarray
) -> np.ndarray:
    """Pack 4-channel local Bayer patch with 4-channel full-width row oscillation profile and vertical coordinate.

    Args:
        lq_4ch: (H_p, W_p, 4) unpacked Bayer patch.
        row_osc_slice: (H_p, 4) full-width horizontal row oscillation profile (delta_row).
        y_coord_slice: (H_p, 1) normalized vertical scanline coordinate in [0, 1].
    Returns:
        context_9ch: (H_p, W_p, 9) float32 array.
    """
    hp, wp, _ = lq_4ch.shape
    row_osc_map = np.broadcast_to(row_osc_slice[:, np.newaxis, :], (hp, wp, 4))
    y_map = np.broadcast_to(y_coord_slice[:, np.newaxis, :], (hp, wp, 1)).astype(np.float32)
    return np.concatenate([lq_4ch, row_osc_map, y_map], axis=-1)


def find_dng_raw_page(tif: tifffile.TiffFile):
    """Find the full-resolution Bayer CFA RAW page in a DNG using tif.series and tif.pages."""
    # 1. Collect all pages across all image series and top-level pages
    all_pages = []
    if hasattr(tif, 'series') and tif.series:
        for s in tif.series:
            for p in s.pages:
                all_pages.append(p)
    for p in tif.pages:
        if p not in all_pages:
            all_pages.append(p)

    # 2. Prefer candidate with CFAPattern tag 33422
    for p in all_pages:
        if 33422 in p.tags:
            return p

    # 3. Prefer candidate with CFA photometric interpretation
    for p in all_pages:
        pm = getattr(p, 'photometric', None)
        if pm in (32803, 'CFA', 'cfa'):
            return p

    # 4. Look for 2D array with uint16/uint32 dtype (typical RAW sensor)
    for p in all_pages:
        if len(p.shape) == 2 and p.dtype in (np.uint16, np.uint32, np.float32):
            return p

    # 5. Fall back to candidate with the largest 2D pixel area
    return max(all_pages, key=lambda p: (p.shape[0] * p.shape[1] if len(p.shape) >= 2 else 0))


def _parse_dng_tag_float(val, default: float = 0.0) -> float:
    """Safely parse DNG rational (numerator, denominator) or scalar tag into a float."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, (tuple, list, np.ndarray)):
        # Flat list of TIFF RATIONAL pairs: (num0, den0, num1, den1, ...)
        if len(val) >= 2 and isinstance(val[0], (int, np.integer, float)) and isinstance(val[1], (int, np.integer, float)):
            den = float(val[1])
            if den > 0:
                return float(val[0]) / den
        first = val[0]
        if isinstance(first, (tuple, list)):
            if len(first) >= 2 and float(first[1]) > 0:
                return float(first[0]) / float(first[1])
            return float(first[0])
        return float(first)
    if hasattr(val, 'numerator') and hasattr(val, 'denominator'):
        den = float(val.denominator)
        return float(val.numerator) / den if den != 0 else float(val.numerator)
    try:
        return float(val)
    except Exception:
        return default


def read_dng_orientation(dng_path: str) -> int:
    """Read EXIF Orientation tag (tag 274) from a DNG file.

    Returns:
        orientation: 1 (0 deg), 3 (180 deg), 6 (90 deg CW), 8 (270 deg CW / 90 deg CCW). Default: 1.
    """
    with tifffile.TiffFile(dng_path) as tif:
        for p in tif.pages:
            if 274 in p.tags:
                return int(p.tags[274].value)
            if 'Orientation' in p.tags:
                return int(p.tags['Orientation'].value)
    return 1


def read_dng_linear(
    dng_path: str,
    auto_rotate_horizontal: bool = True,
    return_orientation: bool = False
) -> Union[Tuple[np.ndarray, float, float, str], Tuple[np.ndarray, float, float, str, int]]:
    """Read a DNG file and return normalized linear [0, 1] 2D float32 array, black/white levels, and pattern.

    Args:
        dng_path: Path to the .dng file.
        auto_rotate_horizontal: If True, autodetects portrait orientation (height > width)
            and rotates the 2D Bayer CFA array 90 degrees clockwise to horizontal landscape
            (width >= height), updating the Bayer CFA pattern accordingly.
        return_orientation: If True, also returns the EXIF Orientation integer tag (274).

    Returns:
        linear: 2D float32 array in linear photon space [0, 1].
        black_level: Sensor black pedestal.
        white_level: Sensor white saturation level.
        pattern: Bayer CFA pattern string ('RGGB', 'BGGR', 'GRBG', 'GBRG').
        (Optional) orientation: EXIF Orientation tag.
    """
    with tifffile.TiffFile(dng_path) as tif:
        page = find_dng_raw_page(tif)
        raw_data = page.asarray().astype(np.float32)
        if raw_data.ndim == 3 and raw_data.shape[2] == 1:
            raw_data = raw_data[:, :, 0]

        # Combine tags from primary IFD and raw page for complete tag coverage
        combined_tags = dict(tif.pages[0].tags)
        combined_tags.update(page.tags)

        # Orientation tag: 274
        orientation = 1
        if 274 in combined_tags:
            orientation = int(combined_tags[274].value)
        elif 'Orientation' in combined_tags:
            orientation = int(combined_tags['Orientation'].value)

        # Black level tag: 50714 (often stored as RATIONAL numerator/denominator)
        if 50714 in combined_tags:
            black_level = _parse_dng_tag_float(combined_tags[50714].value, default=512.0)
        else:
            black_level = 512.0

        # White level tag: 50717
        if 50717 in combined_tags:
            white_level = _parse_dng_tag_float(combined_tags[50717].value, default=16383.0)
        else:
            white_level = float(np.iinfo(np.uint16).max)

        # CFAPattern tag: 33422
        pattern = 'RGGB'
        if 33422 in combined_tags:
            val = list(combined_tags[33422].value)
            num_to_char = {0: 'R', 1: 'G', 2: 'B'}
            if len(val) == 4:
                pattern = ''.join(num_to_char.get(v, 'G') for v in val)

    # Normalize to [0, 1] linear photon domain
    denom = max(white_level - black_level, 1.0)
    linear = np.clip((raw_data - black_level) / denom, 0.0, 1.0)

    # Autodetect portrait orientation and rotate to horizontal (W >= H)
    if auto_rotate_horizontal:
        h, w = linear.shape[:2]
        if h > w:
            linear, pattern = rotate_cfa_90cw(linear, pattern)

    if return_orientation:
        return linear, black_level, white_level, pattern, orientation
    return linear, black_level, white_level, pattern


def save_dng_raw(
    output_dng_path: str,
    raw_cfa_uint16: np.ndarray,
    reference_dng_path: Optional[str] = None,
    black_level: float = 1024.0,
    white_level: float = 16383.0,
    cfa_pattern: str = 'RGGB',
    orientation: Optional[int] = None
) -> None:
    """Save a 2D uint16 Bayer CFA array as a DNG file, strictly preserving camera metadata.

    Args:
        output_dng_path: Destination file path.
        raw_cfa_uint16: 2D uint16 Bayer CFA array.
        reference_dng_path: Path to original source DNG to copy EXIF/TIFF tags from.
        black_level: Sensor black pedestal level (Tag 50714).
        white_level: Sensor white saturation level (Tag 50717).
        cfa_pattern: CFA pattern string ('RGGB', 'BGGR', 'GRBG', 'GBRG') (Tag 33422).
        orientation: EXIF orientation (Tag 274).
    """
    extratags = []
    skip_tags = {
        254, 256, 257, 258, 259, 262, 270, 273, 277, 278, 279,
        282, 283, 284, 296, 305, 322, 323, 324, 325, 330, 34665
    }
    if reference_dng_path and os.path.exists(reference_dng_path):
        with tifffile.TiffFile(reference_dng_path) as tif:
            page = find_dng_raw_page(tif)
            tags_dict = dict(tif.pages[0].tags)
            tags_dict.update(page.tags)
            for code, tag in tags_dict.items():
                if code not in skip_tags:
                    try:
                        val = tag.value
                        extratags.append((tag.code, tag.dtype, tag.count, val, False))
                    except Exception:
                        pass

    # Ensure orientation tag 274 is preserved or set
    if orientation is not None:
        extratags = [t for t in extratags if t[0] != 274]
        extratags.append((274, 'H', 1, int(orientation), False))

    # Calibration pedestals: Tag 50714 BlackLevel, Tag 50717 WhiteLevel
    extratags = [t for t in extratags if t[0] != 50714]
    extratags.append((50714, 'I', 1, int(round(black_level)), False))

    extratags = [t for t in extratags if t[0] != 50717]
    extratags.append((50717, 'I', 1, int(round(white_level)), False))

    # Tag 33422 CFAPattern
    pattern_map = {
        'RGGB': b'\x00\x01\x01\x02',
        'BGGR': b'\x02\x01\x01\x00',
        'GRBG': b'\x01\x00\x02\x01',
        'GBRG': b'\x01\x02\x00\x01'
    }
    cfa_bytes = pattern_map.get(cfa_pattern.upper(), b'\x00\x01\x01\x02')
    extratags = [t for t in extratags if t[0] != 33422]
    extratags.append((33422, 'B', 4, cfa_bytes, False))

    os.makedirs(os.path.dirname(os.path.abspath(output_dng_path)), exist_ok=True)
    tifffile.imwrite(output_dng_path, raw_cfa_uint16, photometric='cfa', extratags=extratags)


def normalize_stem(filename: str) -> str:
    """Normalize file stem by stripping common clean/banded suffixes for flexible pairing."""
    stem = os.path.splitext(filename)[0]
    for sfx in ['_clean', '_gt', '_target', '_banded', '_lq', '_input', '-clean', '-gt', '-banded', '-lq']:
        if stem.lower().endswith(sfx):
            return stem[:-len(sfx)]
    return stem


class Dataset_DNG_Paired(data.Dataset):
    """Paired DNG RAW dataset for Restormer debanding.

    Supports:
    1. Paired Mode: Loads clean GT and corresponding banded LQ files from disk.
       Matches by exact basename, normalized stem, or sequential ID scene clustering.
    2. Synthetic Mode: Generates freshly randomized rolling shutter banding on-the-fly from clean DNGs.
    3. Hybrid Mode: Controlled via 'synthetic_ratio' (e.g. 0.5 = 50% paired from disk, 50% synthetic on-the-fly).
       Can blend real paired images in dataroot_lq/dataroot_gt with a large unpaired clean corpus in dataroot_unpaired.

    Args:
        opt (dict):
            dataroot_gt (str): Directory containing ground-truth (clean) .dng files.
            dataroot_lq (str, optional): Directory containing low-quality (banded) .dng files.
            dataroot_unpaired (str, optional): Directory containing clean DNGs for synthetic injection.
            synthetic_ratio (float, optional): 0.0 for pure paired, 1.0 for pure synthetic, (0, 1) for mix.
            gt_size (list | tuple | int): Patch size in unpacked Bayer space. Default: [256, 32].
            geometric_augs (bool): Use horizontal/vertical flips. Default: True.
            intensity_aug (bool): Use linear intensity scaling. Default: True.
            phase (str): 'train' or 'val'.
    """

    def __init__(self, opt: Dict[str, Any]):
        super(Dataset_DNG_Paired, self).__init__()
        self.opt = opt
        self.phase = opt.get('phase', 'train')
        self.geometric_augs = opt.get('geometric_augs', True) if self.phase == 'train' else False
        self.intensity_aug = opt.get('intensity_aug', True) if self.phase == 'train' else False
        self.auto_rotate_horizontal = opt.get('auto_rotate_horizontal', True)
        self.use_global_context = bool(opt.get('use_global_context', False))
        self.align_paired_exposure = bool(opt.get('align_paired_exposure', True))
        self.trend_window = int(opt.get('trend_window', 129))
        self.patch_overlap = float(opt.get('patch_overlap', 0.15))
        self.allow_vflip = bool(opt.get('allow_vflip', True))
        self.allow_rot180 = bool(opt.get('allow_rot180', True))

        # Patch size: default to 8:1 vertical aspect ratio [256, 32]
        raw_gt_size = opt.get('gt_size', [256, 32])
        if isinstance(raw_gt_size, (list, tuple)):
            self.gt_h, self.gt_w = int(raw_gt_size[0]), int(raw_gt_size[1])
        else:
            self.gt_h = int(raw_gt_size)
            self.gt_w = max(int(raw_gt_size) // 8, 8)

        self.gt_folder = opt.get('dataroot_gt', None)
        self.lq_folder = opt.get('dataroot_lq', None)
        self.unpaired_folder = opt.get('dataroot_unpaired', None)

        self.gt_paths = []
        if self.gt_folder and os.path.isdir(self.gt_folder):
            self.gt_paths = sorted(glob.glob(os.path.join(self.gt_folder, '*.dng')) +
                                   glob.glob(os.path.join(self.gt_folder, '*.DNG')))

        self.unpaired_paths = []
        if self.unpaired_folder and os.path.isdir(self.unpaired_folder):
            self.unpaired_paths = sorted(glob.glob(os.path.join(self.unpaired_folder, '*.dng')) +
                                         glob.glob(os.path.join(self.unpaired_folder, '*.DNG')))

        # Build real (LQ, GT) paired items
        self.paired_items: List[Tuple[str, str]] = []
        if self.lq_folder and os.path.isdir(self.lq_folder) and self.gt_paths:
            lq_files = sorted(glob.glob(os.path.join(self.lq_folder, '*.dng')) +
                              glob.glob(os.path.join(self.lq_folder, '*.DNG')))
            
            # 1. Map GT by exact basename and normalized stem
            gt_name_map = {os.path.basename(p): p for p in self.gt_paths}
            gt_stem_map = {normalize_stem(os.path.basename(p)): p for p in self.gt_paths}

            # 2. Map GT by numerical ID for scene clustering
            gt_num_list = []
            for p in self.gt_paths:
                stem = os.path.splitext(os.path.basename(p))[0]
                num_str = ''.join(c for c in stem if c.isdigit())
                if num_str:
                    gt_num_list.append((int(num_str), p))
            gt_num_list.sort(key=lambda x: x[0])

            for lq_p in lq_files:
                bname = os.path.basename(lq_p)
                stem = os.path.splitext(bname)[0]
                matched_gt = None

                if bname in gt_name_map:
                    matched_gt = gt_name_map[bname]
                elif normalize_stem(bname) in gt_stem_map:
                    matched_gt = gt_stem_map[normalize_stem(bname)]
                elif gt_num_list:
                    # Scene cluster fallback: find closest preceding clean ID
                    num_str = ''.join(c for c in stem if c.isdigit())
                    if num_str:
                        lq_num = int(num_str)
                        cand = [c for c in gt_num_list if c[0] <= lq_num]
                        matched_gt = cand[-1][1] if cand else gt_num_list[0][1]

                if matched_gt:
                    self.paired_items.append((lq_p, matched_gt))

        # Synthetic mixing ratio
        if not self.paired_items:
            self.synthetic_ratio = 1.0
        else:
            self.synthetic_ratio = float(opt.get('synthetic_ratio', 0.0))

        # Synthetic banding parameter distributions
        self.synth_opts = opt.get('synthetic_banding_opts', {})
        self.synth_waveforms = self.synth_opts.get('waveforms', ['sine', 'square', 'smoothed_square'])
        self.synth_freq_range = tuple(self.synth_opts.get('freq_range', (8.0, 96.0)))
        self.synth_amp_range = tuple(self.synth_opts.get('amp_range', (0.0, 0.96)))
        self.synth_duty_range = tuple(self.synth_opts.get('duty_range', (0.3, 0.7)))
        self.synth_chromatic_prob = float(self.synth_opts.get('chromatic_prob', 0.0))
        self.synth_num_harmonics_range = tuple(self.synth_opts.get('num_harmonics_range', (1, 1)))
        self.synth_harmonic_decay = float(self.synth_opts.get('harmonic_decay', 0.5))
        self.synth_row_noise_range = tuple(self.synth_opts.get('row_noise_sigma_range', (0.0, 0.005)))
        self.synth_gain_dependent_prob = float(self.synth_opts.get('gain_dependent_prob', 0.3))
        self.synth_gain_floor = float(self.synth_opts.get('gain_floor', 0.05))
        self.synth_multi_freq_probs = tuple(self.synth_opts.get('multi_freq_probs', (0.85, 0.10, 0.05)))
        # Clean-to-clean identity probability (default: 20% to prevent non-banded exposure shift)
        self.synth_identity_prob = float(self.synth_opts.get('identity_prob', 0.20))
        self.synth_localized_prob = float(self.synth_opts.get('localized_prob', 0.60))

    def __len__(self) -> int:
        if self.phase == 'train':
            candidates = []
            if self.paired_items:
                candidates.append(len(self.paired_items))
            if self.unpaired_paths:
                candidates.append(len(self.unpaired_paths))
            if self.gt_paths:
                candidates.append(len(self.gt_paths))
            return max(candidates) if candidates else 0
        else:
            # In validation, evaluate all real paired items if available
            if self.paired_items:
                return len(self.paired_items)
            return len(self.gt_paths)

    def _sample_banding_config(
        self,
        target_height: int,
        full_height: Optional[int] = None
    ) -> Optional[BandingConfig]:
        """Sample a randomized BandingConfig for synthetic rolling shutter injection."""
        if self.phase == 'train' and random.random() < self.synth_identity_prob:
            return None

        waveform = random.choice(self.synth_waveforms)
        duty_cycle = random.uniform(self.synth_duty_range[0], self.synth_duty_range[1])

        rnd_mode = random.random()
        p1 = self.synth_multi_freq_probs[0]
        p2 = self.synth_multi_freq_probs[0] + self.synth_multi_freq_probs[1]
        if rnd_mode < p1:
            num_freqs = 1
        elif rnd_mode < p2:
            num_freqs = 2
        else:
            num_freqs = 3

        scale_factor = (float(target_height) / float(full_height)) if (full_height is not None and full_height > target_height) else 1.0

        freqs = []
        shifts = []
        weights = []
        for i in range(num_freqs):
            f = random.uniform(self.synth_freq_range[0], self.synth_freq_range[1]) * scale_factor
            s = random.uniform(0.0, 2.0 * np.pi)
            if i == 0:
                w = 1.0
            elif i == 1:
                w = random.uniform(0.3, 0.6)
            else:
                w = random.uniform(0.2, 0.4)
            freqs.append(f)
            shifts.append(s)
            weights.append(w)

        amplitude = random.uniform(self.synth_amp_range[0], self.synth_amp_range[1])
        if amplitude <= 1e-5:
            return None

        chrom_shifts = None
        amp_tuple = amplitude

        row_noise_sigma = random.uniform(self.synth_row_noise_range[0], self.synth_row_noise_range[1])
        gain_dependent = (random.random() < self.synth_gain_dependent_prob)
        min_floor = random.uniform(0.03, 0.08)
        num_harmonics = random.randint(int(self.synth_num_harmonics_range[0]), int(self.synth_num_harmonics_range[1]))
        harmonic_decay = float(self.synth_harmonic_decay)

        # Sample 2D spatial illumination mask mode for localized light sources
        spatial_mask_mode = 'full'
        spatial_mask_params = None
        if self.phase == 'train' and random.random() < self.synth_localized_prob:
            spatial_mask_mode = random.choice(['horizontal_gradient', 'gaussian_spot', 'luma_keyed'])
            if spatial_mask_mode == 'horizontal_gradient':
                spatial_mask_params = {
                    'x0': random.uniform(0.2, 0.8),
                    'sharpness': random.uniform(5.0, 16.0),
                    'invert': random.random() < 0.5
                }
            elif spatial_mask_mode == 'gaussian_spot':
                spatial_mask_params = {
                    'cx': random.uniform(0.15, 0.85),
                    'cy': random.uniform(0.15, 0.85),
                    'sigma_x': random.uniform(0.15, 0.45),
                    'sigma_y': random.uniform(0.20, 0.50)
                }
            elif spatial_mask_mode == 'luma_keyed':
                spatial_mask_params = {'invert': random.random() < 0.25}

        return BandingConfig(
            waveform=waveform,
            frequency=freqs[0],
            amplitude=amp_tuple,
            shift=shifts[0],
            duty_cycle=duty_cycle,
            orientation='horizontal',
            chromatic_shifts=chrom_shifts,
            num_harmonics=num_harmonics,
            harmonic_decay=harmonic_decay,
            row_noise_sigma=row_noise_sigma,
            gain_dependent=gain_dependent,
            gain_floor=self.synth_gain_floor,
            frequencies=freqs,
            frequency_weights=weights,
            frequency_shifts=shifts,
            min_trough_floor=min_floor,
            preserve_mean=True,
            spatial_mask_mode=spatial_mask_mode,
            spatial_mask_params=spatial_mask_params
        )

    def _generate_on_the_fly_lq(
        self,
        gt_bayer: np.ndarray,
        pattern: str,
        full_height: Optional[int] = None
    ) -> np.ndarray:
        """Inject random synthetic rolling shutter banding onto a clean [0, 1] linear Bayer array."""
        cfg = self._sample_banding_config(gt_bayer.shape[0], full_height=full_height)
        if cfg is None:
            return gt_bayer.copy()
        banded = apply_banding_to_raw(gt_bayer, cfg, black_level=0.0, white_level=1.0, cfa_pattern=pattern)
        return banded

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # Determine whether to use on-the-fly synthetic banding or load paired disk file
        use_synthetic = False
        if self.phase == 'train':
            if self.synthetic_ratio >= 1.0 or not self.paired_items:
                use_synthetic = True
            elif self.synthetic_ratio <= 0.0:
                use_synthetic = False
            else:
                use_synthetic = (random.random() < self.synthetic_ratio)
        else:
            use_synthetic = (len(self.paired_items) == 0)

        if use_synthetic:
            # Draw from unpaired corpus or gt_paths
            candidates = self.unpaired_paths if self.unpaired_paths else self.gt_paths
            if not candidates:
                raise IndexError("Dataset is empty. Please place .dng files in dataroot_gt or dataroot_unpaired.")
            gt_path = candidates[index % len(candidates)]
            lq_path = gt_path
            linear_gt, bl, wl, pattern = read_dng_linear(gt_path, auto_rotate_horizontal=self.auto_rotate_horizontal)
            linear_lq = None
        else:
            # Draw real paired files
            lq_path, gt_path = self.paired_items[index % len(self.paired_items)]
            linear_gt, bl, wl, pattern = read_dng_linear(gt_path, auto_rotate_horizontal=self.auto_rotate_horizontal)
            linear_lq, _, _, _ = read_dng_linear(lq_path, auto_rotate_horizontal=self.auto_rotate_horizontal)
            if self.align_paired_exposure:
                linear_lq = align_bayer_exposure(linear_lq, linear_gt, pattern=pattern)
                linear_gt = linear_gt[:linear_lq.shape[0], :linear_lq.shape[1]]

        full_h, full_w = linear_gt.shape[:2]
        crop_h = self.gt_h * 2
        crop_w = self.gt_w * 2

        if self.phase == 'train':
            # Padding if image is smaller than target patch size
            h_pad = max(0, crop_h - full_h)
            w_pad = max(0, crop_w - full_w)
            if h_pad > 0 or w_pad > 0:
                linear_gt = np.pad(linear_gt, ((0, h_pad), (0, w_pad)), mode='reflect')
                if not use_synthetic and linear_lq is not None:
                    linear_lq = np.pad(linear_lq, ((0, h_pad), (0, w_pad)), mode='reflect')
                full_h, full_w = linear_gt.shape[:2]

            # Even boundary sampling with optional overlapping anchor grid
            if self.patch_overlap > 0:
                stride_h = max(2, int(crop_h * (1.0 - self.patch_overlap)) // 2 * 2)
                stride_w = max(2, int(crop_w * (1.0 - self.patch_overlap)) // 2 * 2)
                y_anchors = list(range(0, max(1, full_h - crop_h + 1), stride_h))
                if y_anchors[-1] < full_h - crop_h:
                    y_anchors.append(full_h - crop_h)
                x_anchors = list(range(0, max(1, full_w - crop_w + 1), stride_w))
                if x_anchors[-1] < full_w - crop_w:
                    x_anchors.append(full_w - crop_w)

                anchor_y = random.choice(y_anchors)
                anchor_x = random.choice(x_anchors)

                # Add slight random jitter (up to half of overlap region) on even Bayer boundary
                jitter_max_y = max(0, (crop_h - stride_h) // 4)
                jitter_max_x = max(0, (crop_w - stride_w) // 4)
                jit_y = (random.randint(-jitter_max_y, jitter_max_y) * 2) if jitter_max_y > 0 else 0
                jit_x = (random.randint(-jitter_max_x, jitter_max_x) * 2) if jitter_max_x > 0 else 0

                top = max(0, min(full_h - crop_h, anchor_y + jit_y))
                left = max(0, min(full_w - crop_w, anchor_x + jit_x))
                top = (top // 2) * 2
                left = (left // 2) * 2
            else:
                max_top = max(0, (full_h - crop_h) // 2)
                max_left = max(0, (full_w - crop_w) // 2)
                top = (random.randint(0, max_top) * 2) if max_top > 0 else 0
                left = (random.randint(0, max_left) * 2) if max_left > 0 else 0

            # 2D Bayer patch slicing
            gt_crop = linear_gt[top:top + crop_h, left:left + crop_w]
            top_4ch = top // 2
            full_h_4ch = full_h // 2

            if use_synthetic:
                # Sample full-frame banding config and apply over the regional column strip around `left`
                cfg = self._sample_banding_config(full_h, full_height=full_h)
                reg_w = min(full_w, max(crop_w * 8, 256))
                reg_w = (reg_w // 2) * 2
                reg_x1 = max(0, min(full_w - reg_w, (left + crop_w // 2) - reg_w // 2))
                reg_x1 = (reg_x1 // 2) * 2
                reg_x2 = min(full_w, reg_x1 + reg_w)
                rel_left = left - reg_x1

                if cfg is None:
                    lq_crop = gt_crop.copy()
                    if self.use_global_context:
                        reg_means = compute_bayer_row_means_4ch(linear_gt[:, reg_x1:reg_x2], pattern)
                        reg_trend = smooth_1d_vertical(reg_means, window=self.trend_window)
                        full_row_osc = reg_means - reg_trend
                else:
                    reg_gt = linear_gt[:, reg_x1:reg_x2]
                    reg_lq = apply_banding_to_raw(reg_gt, cfg, black_level=0.0, white_level=1.0, cfa_pattern=pattern)
                    lq_crop = reg_lq[top:top + crop_h, rel_left:rel_left + crop_w]
                    if self.use_global_context:
                        reg_means = compute_bayer_row_means_4ch(reg_lq, pattern)
                        reg_trend = smooth_1d_vertical(reg_means, window=self.trend_window)
                        full_row_osc = reg_means - reg_trend
            else:
                lq_crop = linear_lq[top:top + crop_h, left:left + crop_w]
                if self.use_global_context:
                    full_row_osc = compute_regional_row_osc_4ch(
                        linear_lq, left, crop_w, pattern=pattern,
                        region_expand=8, trend_window=self.trend_window
                    )

            # Linear intensity scaling augmentation (simulates ISO / exposure variations)
            if self.intensity_aug and random.random() < 0.5:
                scale = random.uniform(0.8, 1.2)
                gt_crop = np.clip(gt_crop * scale, 0.0, 1.0)
                lq_crop = np.clip(lq_crop * scale, 0.0, 1.0)
                if self.use_global_context:
                    full_row_osc = full_row_osc * scale

            # Unpack to 4-channel Bayer space (gt_h, gt_w, 4)
            gt_4ch = unpack_bayer_to_4ch(gt_crop, pattern)
            lq_4ch = unpack_bayer_to_4ch(lq_crop, pattern)

            if self.use_global_context:
                row_osc_slice = full_row_osc[top_4ch:top_4ch + self.gt_h, :]
                coherence_slice = compute_row_coherence_profile(lq_4ch, row_osc_slice)

            # Geometric augmentations (horizontal mirroring, vertical mirroring, and 180-degree rotation)
            if self.geometric_augs:
                # Allowed transforms preserving horizontal rolling shutter line geometry:
                # 'none': identity, 'hflip': horizontal flip, 'vflip': vertical mirror, 'rot180': 180° rotation
                allowed_transforms = ['none', 'hflip']
                if self.allow_vflip:
                    allowed_transforms.append('vflip')
                if self.allow_rot180:
                    allowed_transforms.append('rot180')

                aug_choice = random.choice(allowed_transforms)
                if aug_choice in ('hflip', 'rot180'):
                    gt_4ch = np.fliplr(gt_4ch)
                    lq_4ch = np.fliplr(lq_4ch)
                if aug_choice in ('vflip', 'rot180'):
                    gt_4ch = np.flipud(gt_4ch)
                    lq_4ch = np.flipud(lq_4ch)
                    if self.use_global_context:
                        row_osc_slice = np.flipud(row_osc_slice)
                        coherence_slice = np.flipud(coherence_slice)

            if self.use_global_context:
                lq_4ch = build_global_context_patch(lq_4ch, row_osc_slice, coherence_slice)
        else:
            # Validation: unpack and crop center validation patch
            if use_synthetic:
                linear_lq = self._generate_on_the_fly_lq(linear_gt, pattern, full_height=full_h)
            gt_4ch = unpack_bayer_to_4ch(linear_gt, pattern)
            lq_4ch = unpack_bayer_to_4ch(linear_lq, pattern)
            h, w = gt_4ch.shape[:2]
            top = max(0, (h - self.gt_h) // 2)
            left = max(0, (w - self.gt_w) // 2)

            if self.use_global_context:
                reg_w = min(w, max(self.gt_w * 8, 128))
                rx1 = max(0, min(w - reg_w, left + self.gt_w // 2 - reg_w // 2))
                reg_means = np.mean(lq_4ch[:, rx1:rx1 + reg_w, :], axis=1).astype(np.float32)
                reg_trend = smooth_1d_vertical(reg_means, window=self.trend_window)
                full_row_osc = reg_means - reg_trend
                row_osc_slice = full_row_osc[top:top + self.gt_h, :]

            gt_4ch = gt_4ch[top:top + self.gt_h, left:left + self.gt_w, :]
            lq_4ch = lq_4ch[top:top + self.gt_h, left:left + self.gt_w, :]
            if self.use_global_context:
                coherence_slice = compute_row_coherence_profile(lq_4ch, row_osc_slice)
                lq_4ch = build_global_context_patch(lq_4ch, row_osc_slice, coherence_slice)

        # Transpose from (H, W, 4) to (4, H, W) and convert to float32 PyTorch tensor
        gt_tensor = torch.from_numpy(np.ascontiguousarray(gt_4ch)).permute(2, 0, 1).float()
        lq_tensor = torch.from_numpy(np.ascontiguousarray(lq_4ch)).permute(2, 0, 1).float()

        return {
            'lq': lq_tensor,
            'gt': gt_tensor,
            'lq_path': lq_path,
            'gt_path': gt_path
        }

