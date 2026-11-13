import os
import sys
import time
from typing import Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear,
    unpack_bayer_to_4ch,
    pack_4ch_to_bayer,
    rotate_cfa_90cw,
    smooth_1d_vertical,
    save_dng_raw
)

def demosaic_4ch_to_rgb(four_ch: np.ndarray) -> np.ndarray:
    """Convert unpacked 4-channel [H, W, 4] (R, Gr, Gb, B) in [0, 1] to an 8-bit RGB image."""
    r = four_ch[..., 0]
    gr = four_ch[..., 1]
    gb = four_ch[..., 2]
    b = four_ch[..., 3]
    g = 0.5 * (gr + gb)

    # Standard white balance scaling for Sigma fp L
    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)

def estimate_physical_1d_flicker_wave(unpacked_4ch: np.ndarray, trend_window: int = 385):
    """Estimate physical 1D rolling shutter modulation wave across the full sensor width.
    
    Averaging across the full sensor width (4768 Bayer columns) reduces random shot/read
    noise by sqrt(4768) = 69.1x, providing a virtually noise-free estimate of the true
    periodic AC mains (100/120 Hz) or PWM rolling shutter flicker waveform.
    """
    H, W, C = unpacked_4ch.shape
    prof = np.mean(unpacked_4ch, axis=1) # (H, 4)

    # Robust large-window trend to separate scene illumination from flicker
    trend_win = min(trend_window, H if H % 2 == 1 else H - 1)
    pad = trend_win // 2
    prof_pad = np.pad(prof, ((pad, pad), (0, 0)), mode='reflect')
    kernel = np.ones(trend_win) / trend_win
    trend = np.stack([np.convolve(prof_pad[:, c], kernel, mode='valid') for c in range(C)], axis=-1)

    # Relative multiplicative modulation: mu(y) = (prof(y) - trend(y)) / (trend(y) + eps)
    # Scaled to prevent division instability in deep darks
    trend_safe = np.maximum(trend, 1e-4)
    mu_1d = (prof - trend) / trend_safe

    # Also estimate additive pedestal wave for dark regions
    pedestal_1d = prof - trend # absolute delta (H, 4)

    return mu_1d, pedestal_1d, trend

def run_boosted_restormer_inference(
    model: torch.nn.Module,
    unp_4ch: np.ndarray,
    strip_w: int = 512,
    overlap_w: int = 96,
    trend_window: int = 129
) -> np.ndarray:
    """Run wide-strip seamless inference with raised-cosine (Hann) blending.
    
    Raised-cosine blending has continuous first derivatives (C1), eliminating all
    vertical seam discontinuities and striping boundaries.
    """
    H, W, C = unp_4ch.shape
    device = next(model.parameters()).device

    print(f"  [Global Context] Computing across full frame [{H}, {W}]...")
    t_full = torch.from_numpy(unp_4ch).permute(2, 0, 1).unsqueeze(0).float()
    win_x = min(257, W if W % 2 == 1 else W - 1)
    win_y = min(trend_window, H if H % 2 == 1 else H - 1)
    reg_mean = F.avg_pool2d(F.pad(t_full, (win_x // 2, win_x // 2, 0, 0), mode='reflect'), (1, win_x), stride=1)
    reg_trend = F.avg_pool2d(F.pad(reg_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
    reg_osc = reg_mean - reg_trend

    # SNR-adaptive coherence map that activates debanding even in low-light darks
    loc_mean = F.avg_pool2d(F.pad(t_full, (16, 16, 0, 0), mode='reflect'), (1, 33), stride=1)
    loc_trend = F.avg_pool2d(F.pad(loc_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
    loc_osc = loc_mean - loc_trend
    prod = F.avg_pool2d(F.pad((loc_osc * reg_osc).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    nl = F.avg_pool2d(F.pad((loc_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    nr = F.avg_pool2d(F.pad((reg_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    raw_corr = prod / torch.sqrt(nl * nr + 1e-8)
    # Adaptive floor ensures network does not turn off in dark regions where SNR is low
    coherence = torch.clamp(raw_corr * 1.5 + 0.25, 0.0, 1.0)

    full_inp = torch.cat([t_full, reg_osc, coherence], dim=1).squeeze(0).permute(1, 2, 0).numpy()

    # Pad to multiple of 8
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        full_inp = np.pad(full_inp, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

    H_pad, W_pad, _ = full_inp.shape
    stride_w = strip_w - overlap_w

    x_coords = []
    x = 0
    while x < W_pad:
        x1 = min(x, W_pad - strip_w)
        x_coords.append(x1)
        if x1 + strip_w >= W_pad:
            break
        x += stride_w
    x_coords = sorted(list(set(x_coords)))
    print(f"  [Seamless Inference] Processing [{H_pad}, {W_pad}] with strip_w={strip_w}, overlap={overlap_w} (Total: {len(x_coords)} strips)...")

    # Raised-cosine windowing weights: C1 continuous, zero boundary gradient
    wx = np.ones(strip_w, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(overlap_w) / overlap_w))
    wx[:overlap_w] = ramp
    wx[-overlap_w:] = ramp[::-1]
    w_strip = wx[None, :, None]

    output = np.zeros((H_pad, W_pad, 4), dtype=np.float32)
    weight = np.zeros((H_pad, W_pad, 1), dtype=np.float32)

    t0 = time.time()
    for s_idx, x1 in enumerate(x_coords):
        x2 = x1 + strip_w
        strip_inp = full_inp[:, x1:x2, :]
        inp_t = torch.from_numpy(strip_inp).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                out_t = model(inp_t)

        out_np = out_t.float().detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
        del inp_t, out_t

        cur_w = w_strip.copy()
        if x1 == 0:
            cur_w[:, :overlap_w, :] = 1.0
        if x2 >= W_pad:
            cur_w[:, -overlap_w:, :] = 1.0

        output[:, x1:x2, :] += out_np * cur_w
        weight[:, x1:x2, :] += cur_w
        if (s_idx + 1) % 4 == 0 or s_idx == len(x_coords) - 1:
            print(f"    Strip {s_idx+1}/{len(x_coords)} done ({time.time() - t0:.1f}s elapsed)")

    weight = np.maximum(weight, 1e-6)
    output = np.clip((output / weight)[:H, :W, :], 0.0, 1.0)
    print(f"  Neural inference finished in {time.time() - t0:.2f}s!")
    return output

def restore_dng_boosted(
    dng_path: str,
    model: torch.nn.Module,
    use_hybrid_wave: bool = False,
    output_dng_path: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Full-frame boosted restoration pipeline with EXIF orientation awareness."""
    # Check EXIF orientation
    orientation = 1
    with tifffile.TiffFile(dng_path) as tif:
        if 'Orientation' in tif.pages[0].tags:
            orientation = int(tif.pages[0].tags['Orientation'].value)
    print(f"Loading {dng_path} (EXIF Orientation: {orientation})...")

    # Read native linear RAW
    lin, bl, wl, pat = read_dng_linear(dng_path, auto_rotate_horizontal=False)
    unp_native = unpack_bayer_to_4ch(lin, pattern=pat)

    # In CMOS sensors, rolling shutter readout occurs along the sensor's short axis (rows).
    # If the user held the camera vertically (Orientation 8 or 6):
    # The physical rows are vertical on screen, but horizontal in sensor space.
    # We always process along the physical sensor rows!
    unp_input = unp_native.copy()

    # Step 1: Global 1D Physical Wave Neutralization (if enabled)
    if use_hybrid_wave:
        mu_1d, ped_1d, trend = estimate_physical_1d_flicker_wave(unp_input, trend_window=385)
        # Neutralize global wave
        gain = np.maximum(1.0 + mu_1d[:, None, :], 0.15)
        unp_stage1 = np.clip(unp_input / gain, 0.0, 1.0)
    else:
        unp_stage1 = unp_input

    # Step 2: Deep Restormer Refinement (Wide-Strip Seamless Inference)
    unp_restored = run_boosted_restormer_inference(model, unp_stage1, strip_w=512, overlap_w=96)

    # Optional: Save restored RAW DNG file preserving original calibration and EXIF metadata
    if output_dng_path:
        print(f"Saving restored RAW DNG to {output_dng_path}...")
        restored_bayer = pack_4ch_to_bayer(unp_restored, pattern=pat)
        denom = max(wl - bl, 1.0)
        restored_uint16 = np.clip(restored_bayer * denom + bl, 0, 65535).astype(np.uint16)
        save_dng_raw(
            output_dng_path,
            restored_uint16,
            reference_dng_path=dng_path,
            black_level=bl,
            white_level=wl,
            cfa_pattern=pat,
            orientation=orientation
        )

    # Step 3: Demosaic to RGB
    rgb_in = demosaic_4ch_to_rgb(unp_native)
    rgb_out = demosaic_4ch_to_rgb(unp_restored)

    # Step 4: Rotate to Upright Display Orientation if Portrait
    im_in = Image.fromarray(rgb_in)
    im_out = Image.fromarray(rgb_out)

    if orientation == 8: # 270 CW = 90 CCW
        im_in = im_in.rotate(90, expand=True)
        im_out = im_out.rotate(90, expand=True)
    elif orientation == 6: # 90 CW = 270 CCW
        im_in = im_in.rotate(270, expand=True)
        im_out = im_out.rotate(270, expand=True)
    elif orientation == 3: # 180
        im_in = im_in.rotate(180, expand=True)
        im_out = im_out.rotate(180, expand=True)

    return np.array(im_in), np.array(im_out), orientation
