import os
import sys
import time
import math
from typing import Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d, zoom
from PIL import Image, ImageDraw, ImageFont
import tifffile

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear,
    read_dng_orientation,
    save_dng_raw,
    unpack_bayer_to_4ch,
    pack_4ch_to_bayer,
    rotate_cfa_90cw,
    smooth_1d_vertical,
    compute_bayer_row_means_4ch,
    compute_regional_row_osc_4ch,
    compute_row_coherence_profile,
    build_global_context_patch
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


def estimate_physical_1d_flicker_wave(
    unpacked_4ch: np.ndarray,
    trend_window: int = 385,
    method: str = 'naive'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate physical 1D rolling shutter modulation wave across sensor rows.

    In 'robust' mode, uses the Robust Trimmed-Median Log-Derivative estimator
    with spatial edge gating and FFT harmonic isolation. Localized high-contrast scene
    features (windows, desk lamps) are mathematically rejected (breakdown point >= 50%)
    and will NOT project into 1D row profiles or carve artificial dark shadow bars.

    In 'naive' mode (default), uses legacy unweighted horizontal averaging.

    Returns:
        mu_1d: Relative multiplicative modulation (H, 4) where gain = 1.0 + mu_1d.
        pedestal_1d: Additive pedestal wave (H, 4).
        trend: Smooth illumination trend (H, 4).
    """
    H, W, C = unpacked_4ch.shape

    if method == 'naive':
        prof = np.mean(unpacked_4ch, axis=1)  # (H, 4)
        trend_win = min(trend_window, H if H % 2 == 1 else H - 1)
        pad = trend_win // 2
        prof_pad = np.pad(prof, ((pad, pad), (0, 0)), mode='reflect')
        kernel = np.ones(trend_win) / trend_win
        trend = np.stack([np.convolve(prof_pad[:, c], kernel, mode='valid') for c in range(C)], axis=-1)
        trend_safe = np.maximum(trend, 1e-4)
        mu_1d = (prof - trend) / trend_safe
        pedestal_1d = prof - trend
        return mu_1d, pedestal_1d, trend

    # Robust Trimmed-Median Log-Derivative Estimator with Spatial Edge Gating
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t_img = torch.from_numpy(unpacked_4ch).permute(2, 0, 1).unsqueeze(0).to(device).float()  # (1, C, H, W)

    eps = 1e-4
    log_img = torch.log(t_img + eps)

    # 1. 2D Spatial Edge Gating
    # Compute horizontal and vertical gradient magnitude to detect scene object borders
    grad_x = torch.abs(t_img[:, :, :, 1:] - t_img[:, :, :, :-1])
    grad_x = F.pad(grad_x, (1, 0, 0, 0), mode='replicate')
    grad_y = torch.abs(t_img[:, :, 1:, :] - t_img[:, :, :-1, :])
    grad_y = F.pad(grad_y, (0, 0, 1, 0), mode='replicate')
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2)
    # Filter out 2D contrast edges, clipped saturation, and deep noise pedestal
    valid = (grad_mag < 0.035) & (t_img > 5e-4) & (t_img < 0.90)
    valid_y = valid[:, :, :-1, :] & valid[:, :, 1:, :]

    # 2. Vertical Logarithmic Derivative with Active Edge Masking (Left/Right split for cross-coherence)
    diff_y = log_img[:, :, 1:, :] - log_img[:, :, :-1, :]  # (1, C, H-1, W)
    w_half = W // 2
    diff_y_l = torch.where(valid_y[:, :, :, :w_half], diff_y[:, :, :, :w_half], torch.tensor(float('nan'), device=device))
    diff_y_r = torch.where(valid_y[:, :, :, w_half:], diff_y[:, :, :, w_half:], torch.tensor(float('nan'), device=device))
    diff_y_all = torch.where(valid_y, diff_y, torch.tensor(float('nan'), device=device))

    v_l = torch.nanmedian(diff_y_l, dim=-1).values
    v_l = torch.where(torch.isnan(v_l), torch.median(diff_y[:, :, :, :w_half], dim=-1).values, v_l)
    v_r = torch.nanmedian(diff_y_r, dim=-1).values
    v_r = torch.where(torch.isnan(v_r), torch.median(diff_y[:, :, :, w_half:], dim=-1).values, v_r)
    v_all = torch.nanmedian(diff_y_all, dim=-1).values
    v_all = torch.where(torch.isnan(v_all), torch.median(diff_y, dim=-1).values, v_all)

    # 3. Cumulative Integration
    wave_l = torch.zeros((1, C, H), device=device)
    wave_r = torch.zeros((1, C, H), device=device)
    wave_all = torch.zeros((1, C, H), device=device)
    wave_l[:, :, 1:] = torch.cumsum(v_l, dim=2)
    wave_r[:, :, 1:] = torch.cumsum(v_r, dim=2)
    wave_all[:, :, 1:] = torch.cumsum(v_all, dim=2)

    # 4. Large-Window Trend Subtraction
    win = min(trend_window, H if H % 2 == 1 else H - 1)
    pad = win // 2
    padded_l = F.pad(wave_l, (pad, pad), mode='reflect')
    padded_r = F.pad(wave_r, (pad, pad), mode='reflect')
    padded_all = F.pad(wave_all, (pad, pad), mode='reflect')
    osc_l = wave_l - F.avg_pool1d(padded_l, kernel_size=win, stride=1)
    osc_r = wave_r - F.avg_pool1d(padded_r, kernel_size=win, stride=1)
    ln_osc = wave_all - F.avg_pool1d(padded_all, kernel_size=win, stride=1)
    trend_wave = wave_all - ln_osc

    # 5. FFT Harmonic Isolation with Left-Right Cross-Spectral Coherence Gating
    hann = torch.hann_window(H, device=device)[None, None, :]
    fft_l = torch.fft.rfft(osc_l * hann, dim=2).mean(dim=1).squeeze(0)
    fft_r = torch.fft.rfft(osc_r * hann, dim=2).mean(dim=1).squeeze(0)
    fft_all = torch.fft.rfft(ln_osc * hann, dim=2)
    mag = torch.abs(fft_all)
    mag_ch = mag.mean(dim=1).squeeze(0)
    n_freq = mag.shape[2]

    # Bound physical rolling shutter frequencies dynamically scaled to height H (wavelengths in [20, 2000] rows)
    k_min = max(1, H // 2000)
    k_limit = min(H // 20, n_freq - 1)
    noise_slice = mag_ch[k_limit:min(max(k_limit + 20, H // 4), n_freq)]
    if noise_slice.numel() > 0:
        noise_val = torch.median(noise_slice).item()
    else:
        noise_val = torch.median(mag_ch[k_limit:]).item() if k_limit < n_freq else 1e-4

    # Left-Right Cross-Spectral Coherence (Plane-wave validation)
    cross = torch.real(fft_l * torch.conj(fft_r))
    denom = torch.abs(fft_l) * torch.abs(fft_r) + 1e-6
    lr_coh = cross / denom

    # Two-Pass Peak-Clipped Background Baseline (SNIP algorithm)
    # Prevents dense harmonic clusters from contaminating the background floor
    k_win = 31
    pad_k = k_win // 2
    padded_mag = F.pad(mag_ch.view(1, 1, -1), (pad_k, pad_k), mode='reflect')
    base_pass1 = padded_mag.unfold(2, k_win, 1).squeeze().median(dim=-1).values
    clipped_mag = torch.minimum(mag_ch, base_pass1 * 1.3)
    padded_clipped = F.pad(clipped_mag.view(1, 1, -1), (pad_k, pad_k), mode='reflect')
    base_ch = padded_clipped.unfold(2, k_win, 1).squeeze().median(dim=-1).values

    # Strict local maximum detection
    mm_3d = mag_ch.view(1, 1, -1)
    mag_l = F.pad(mm_3d[:, :, :-1], (1, 0), mode='replicate').squeeze()
    mag_r = F.pad(mm_3d[:, :, 1:], (0, 1), mode='replicate').squeeze()
    is_peak = (mag_ch > mag_l) & (mag_ch > mag_r)
    is_peak[:k_min] = False     # Reject sub-fundamental frequencies (wavelength > 2000 rows)
    is_peak[k_limit:] = False   # Reject non-physical high frequencies (wavelength < 20 rows)

    prominence = mag_ch / (base_ch + 1e-6)
    snr = mag_ch / (noise_val + 1e-6)

    # Adaptive Prominence Gating:
    # Harmonic peaks with massive SNR (>= 40) require prominence >= 1.6x.
    # Requires LR_Coh >= 0.70 to strictly guarantee 1D sensor-wide plane waves.
    qualifying_peaks = is_peak & (snr >= 6.0) & (lr_coh >= 0.70) & (
        ((snr >= 40.0) & (prominence >= 1.6)) |
        (prominence >= 2.2)
    )
    peak_bins = torch.where(qualifying_peaks)[0].cpu().tolist()

    # Rejection Rule A: Truncate to top 8 peaks rather than discarding all
    if len(peak_bins) > 8:
        peak_bins = sorted(peak_bins, key=lambda k: mag_ch[k].item(), reverse=True)[:8]
        peak_bins = sorted(peak_bins)

    # Rejection Rule B: Energy concentration guard (>= 8% oscillatory power)
    if len(peak_bins) > 0:
        total_osc_energy = torch.sum(mag_ch[k_min:k_limit]**2).item()
        peak_energy = sum([mag_ch[k].item()**2 for k in peak_bins])
        if (peak_energy / (total_osc_energy + 1e-8)) < 0.08:
            peak_bins = []

    # If no statistically significant rolling shutter harmonics detected, output identity (gain=1.0)
    if len(peak_bins) == 0:
        mu_1d = np.zeros((H, C), dtype=np.float32)
        pedestal_1d = np.zeros((H, C), dtype=np.float32)
        trend = np.mean(unpacked_4ch, axis=1)
        return mu_1d, pedestal_1d, trend

    # Synthesize confirmed harmonic wave using narrow +/- 1 bin bandpass filtering
    harm_mask = torch.zeros_like(mag, dtype=torch.bool)
    for k in peak_bins:
        harm_mask[:, :, max(0, k-1):min(n_freq, k+2)] = True
    harm_mask[:, :, :2] = False

    # Reconstruct from unwindowed FFT to avoid edge attenuation
    fft_unwin = torch.fft.rfft(ln_osc, dim=2)
    reconstructed_ln = torch.fft.irfft(fft_unwin * harm_mask.float(), n=H, dim=2)

    gain_t = torch.exp(reconstructed_ln)
    # Couple luminance/green gain across all 4 channels to enforce zero chromatic divergence
    gain_coupled = 0.5 * (gain_t[:, 1:2, :] + gain_t[:, 2:3, :])
    gain_t = gain_coupled.repeat(1, 4, 1)
    gain_t = gain_t / gain_t.mean(dim=2, keepdim=True)

    # Rejection Rule C: Minimum physical wave amplitude threshold
    wave_amplitude = (torch.max(gain_t) - torch.min(gain_t)).item()
    if wave_amplitude < 0.015:
        mu_1d = np.zeros((H, C), dtype=np.float32)
        pedestal_1d = np.zeros((H, C), dtype=np.float32)
        trend = np.mean(unpacked_4ch, axis=1)
        return mu_1d, pedestal_1d, trend

    gain_t = torch.clamp(gain_t, 0.70, 1.30)

    gain = gain_t.squeeze(0).permute(1, 0).cpu().numpy()
    mu_1d = gain - 1.0
    pedestal_1d = np.zeros_like(mu_1d)
    trend = trend_wave.squeeze(0).permute(1, 0).cpu().numpy()

    return mu_1d, pedestal_1d, trend


def estimate_robust_flicker_wave(
    unpacked_4ch: np.ndarray,
    trend_window: int = 385
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust Trimmed-Median Log-Derivative estimator with spatial edge gating and FFT harmonic isolation.

    Localized high-contrast scene features (windows, desk lamps) are rejected by the trimmed median across columns,
    preventing spurious shadow black bars and window-bleeding streaks across the frame.
    """
    return estimate_physical_1d_flicker_wave(unpacked_4ch, trend_window=trend_window, method='robust')


def compute_strip_blending_weights(
    W_pad: int,
    strip_w: int = 512,
    overlap_w: int = 192,
    x_coords: Optional[list] = None
) -> Tuple[list, list]:
    """Compute exact C1 smooth-step partition of unity blending weights across arbitrary widths.

    Guarantees sum(weights) == 1.000000 (machine precision) for ANY stride and overlap,
    eliminating ramp overwrite collisions when stride < strip_w / 2.

    Returns:
        x_coords: List of starting column coordinates for each strip.
        normalized_weights: List of 1D arrays of size (strip_w,) that sum to 1.0 everywhere.
    """
    if W_pad <= strip_w:
        return [0], [np.ones(strip_w, dtype=np.float32)]

    if x_coords is None:
        num_strips = math.ceil((W_pad - strip_w) / (strip_w - overlap_w)) + 1
        stride_float = (W_pad - strip_w) / max(num_strips - 1, 1)
        x_coords = [int(round(i * stride_float)) for i in range(num_strips)]
    else:
        num_strips = len(x_coords)

    R = min(overlap_w, strip_w // 2)
    raw_weights = []
    accum_w = np.zeros(W_pad, dtype=np.float32)

    for s_idx, x1 in enumerate(x_coords):
        x2 = x1 + strip_w
        cur_wx = np.ones(strip_w, dtype=np.float32)
        if s_idx > 0:
            t_left = (np.arange(R, dtype=np.float32) + 0.5) / float(R)
            cur_wx[:R] = 3.0 * t_left**2 - 2.0 * t_left**3
        if s_idx < num_strips - 1:
            t_right = (np.arange(R, dtype=np.float32) + 0.5) / float(R)
            cur_wx[-R:] = 1.0 - (3.0 * t_right**2 - 2.0 * t_right**3)
        raw_weights.append(cur_wx)
        accum_w[x1:x2] += cur_wx

    accum_w = np.maximum(accum_w, 1e-6)
    normalized_weights = [raw_weights[i] / accum_w[x1:x1 + strip_w] for i, x1 in enumerate(x_coords)]
    return x_coords, normalized_weights


def run_boosted_restormer_inference(
    model: torch.nn.Module,
    unp_4ch: np.ndarray,
    strip_w: int = 512,
    overlap_w: int = 192,
    trend_window: int = 1025,
    color_anchor: Optional[np.ndarray] = None,
    raw_cfa: Optional[np.ndarray] = None,
    cfa_pattern: str = 'RGGB'
) -> np.ndarray:
    """Run wide-strip seamless inference with C1 smooth-step overlap blending and training-matched context.

    Fixes:
    1. Matches regional context window (768 columns) centered per-strip with 2D edge and highlight masking.
    2. Zeroes strip-local baseline divergence (preserves uniform full-sensor DC anchor).
    3. Uniformly spaced strip coordinates with exact pre-normalized C1 smooth-step partition of unity weights.
    4. Eliminates artificial 1D envelope multiplication, preserving physical line structures without re-injecting ripple.
    """
    H, W, C = unp_4ch.shape
    device = next(model.parameters()).device

    if raw_cfa is None:
        raw_cfa = pack_4ch_to_bayer(unp_4ch, pattern=cfa_pattern)

    # Pad image to multiple of 8
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        unp_pad = np.pad(unp_4ch, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        cfa_pad = np.pad(raw_cfa, ((0, pad_h * 2), (0, pad_w * 2)), mode='reflect')
    else:
        unp_pad = unp_4ch
        cfa_pad = raw_cfa

    H_pad, W_pad, _ = unp_pad.shape

    # Uniformly spaced strip coordinates and pre-normalized partition of unity weights
    x_coords, weights = compute_strip_blending_weights(W_pad, strip_w=strip_w, overlap_w=overlap_w)
    num_strips = len(x_coords)

    print(f"  [Seamless Inference] Processing [{H_pad}, {W_pad}] with {num_strips} strips (strip_w={strip_w}, target overlap={overlap_w})...")

    # Enable strip inference mode: do not subtract per-strip local DC offset
    model.is_strip_inference = True
    model.global_dc_anchor = None
    if hasattr(model, 'global_row_modulator'):
        model.global_row_modulator.global_row_mean = None

    output = np.zeros((H_pad, W_pad, 4), dtype=np.float32)

    t0 = time.time()
    for s_idx, (x1, cur_wx) in enumerate(zip(x_coords, weights)):
        x2 = x1 + strip_w
        strip_4ch = unp_pad[:, x1:x2, :]

        # Regional row oscillation centered on this strip (matching dng_dataset training distribution)
        center_x = (x1 + x2) // 2
        reg_w_cfa = min(cfa_pad.shape[1], max(strip_w * 2 * 3, 1536))
        rx1 = max(0, min(cfa_pad.shape[1] - reg_w_cfa, center_x * 2 - reg_w_cfa // 2))
        rx1 = (rx1 // 2) * 2
        reg_cfa = cfa_pad[:, rx1:rx1 + reg_w_cfa]

        reg_means = compute_bayer_row_means_4ch(
            reg_cfa, pattern=cfa_pattern, trim_ratio=0.15, edge_thresh=0.035, highlight_thresh=0.65
        )
        reg_trend = smooth_1d_vertical(reg_means, window=trend_window)
        reg_osc = reg_means - reg_trend

        # Local-to-regional coherence profile
        coh = compute_row_coherence_profile(strip_4ch, reg_osc, trend_window=65)

        # Build 9-channel input tensor [I_4ch, R_osc, C_coh]
        strip_inp = build_global_context_patch(strip_4ch, reg_osc, coh)
        inp_t = torch.from_numpy(strip_inp).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast('cuda'):
                    out_t = model(inp_t)
            else:
                out_t = model(inp_t)

        out_np = out_t.float().detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
        del inp_t, out_t

        cur_w = cur_wx[None, :, None]
        output[:, x1:x2, :] += out_np * cur_w

        if (s_idx + 1) % 4 == 0 or s_idx == len(x_coords) - 1:
            print(f"    Strip {s_idx+1}/{len(x_coords)} done ({time.time() - t0:.1f}s elapsed)")

    output = np.clip(output[:H, :W, :], 0.0, 1.0)

    # Post-processing: Scalar chromatic equilibrium and global exposure lock (zero spatial ripple)
    if getattr(model, 'preserve_exposure', False):
        base_orig = (color_anchor if color_anchor is not None else unp_4ch)[:H, :W, :]

        # a) Enforce exact Gr/Gb equilibrium
        gr_mean = np.mean(output[:, :, 1])
        gb_mean = np.mean(output[:, :, 2])
        if abs(gr_mean - gb_mean) > 1e-5:
            target_g = 0.5 * (gr_mean + gb_mean)
            output[:, :, 1] *= (target_g / (gr_mean + 1e-8))
            output[:, :, 2] *= (target_g / (gb_mean + 1e-8))

        # b) Enforce global R/G and B/G ratio fidelity (scalar global correction, zero spatial smearing)
        mean_r_in = np.mean(base_orig[:, :, 0])
        mean_g_in = 0.5 * (np.mean(base_orig[:, :, 1]) + np.mean(base_orig[:, :, 2]))
        mean_b_in = np.mean(base_orig[:, :, 3])

        mean_r_out = np.mean(output[:, :, 0])
        mean_g_out = 0.5 * (np.mean(output[:, :, 1]) + np.mean(output[:, :, 2]))
        mean_b_out = np.mean(output[:, :, 3])

        target_rg = mean_r_in / (mean_g_in + 1e-8)
        cur_rg = mean_r_out / (mean_g_out + 1e-8)
        output[:, :, 0] *= (target_rg / (cur_rg + 1e-8))

        target_bg = mean_b_in / (mean_g_in + 1e-8)
        cur_bg = mean_b_out / (mean_g_out + 1e-8)
        output[:, :, 3] *= (target_bg / (cur_bg + 1e-8))

        # c) Enforce exact mean luminance preservation (|E[out] - E[in]| < 0.0001)
        mean_in = np.mean(base_orig)
        mean_out = np.mean(output)
        if abs(mean_out - mean_in) > 0.0001:
            output *= (mean_in / (mean_out + 1e-8))

        output = np.clip(output, 0.0, 1.0)

    model.is_strip_inference = False
    print(f"  Neural inference finished in {time.time() - t0:.2f}s!")
    return output


def restore_dng_boosted(
    dng_path: str,
    model: torch.nn.Module,
    use_hybrid_wave: bool = False,
    output_dng_path: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Full-frame boosted restoration pipeline with EXIF orientation and Bayer CFA preservation.

    Args:
        dng_path: Path to input DNG file.
        model: Restormer neural debanding model.
        use_hybrid_wave: If True, executes Robust Trimmed-Median Log-Derivative physical pre-neutralization.
        output_dng_path: Optional path to export restored DNG with preserved metadata.

    Returns:
        rgb_in: Input preview sRGB array (H, W, 3) in display orientation.
        rgb_out: Debanded preview sRGB array (H, W, 3) in display orientation.
        orientation: EXIF Orientation tag value.
    """
    # Check EXIF orientation
    orientation = read_dng_orientation(dng_path)
    print(f"Loading {dng_path} (EXIF Orientation: {orientation})...")

    # Read native linear RAW (preserve native sensor rows along axis 0)
    lin, bl, wl, pat = read_dng_linear(dng_path, auto_rotate_horizontal=False)
    unp_native = unpack_bayer_to_4ch(lin, pattern=pat)

    # In CMOS sensors, rolling shutter readout occurs along the sensor's short axis (rows).
    # We strictly maintain physical CMOS sensor row orientation along dimension -2 during debanding.
    unp_input = unp_native.copy()

    # Step 1: Robust Physical Wave Neutralization (if enabled)
    if use_hybrid_wave:
        mu_1d, ped_1d, trend = estimate_physical_1d_flicker_wave(unp_input, trend_window=1025, method='robust')
        gain = np.maximum(1.0 + mu_1d[:, None, :], 0.15)
        unp_stage1 = np.clip(unp_input / gain, 0.0, 1.0)
    else:
        unp_stage1 = unp_input

    # Step 2: Deep Restormer Refinement (Wide-Strip Seamless Inference)
    unp_restored = run_boosted_restormer_inference(
        model, unp_stage1, strip_w=512, overlap_w=192, trend_window=1025,
        color_anchor=unp_input, raw_cfa=lin, cfa_pattern=pat
    )

    # Optional: Save restored RAW DNG file preserving original calibration and EXIF metadata
    if output_dng_path:
        print(f"Saving restored RAW DNG to {output_dng_path}...")
        denom = max(wl - bl, 1.0)
        restored_bayer = pack_4ch_to_bayer(unp_restored, pattern=pat)
        restored_uint16 = np.clip(np.round(restored_bayer * denom + bl), 0, 65535).astype(np.uint16)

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

    if orientation == 8:  # 270 CW = 90 CCW
        im_in = im_in.rotate(90, expand=True)
        im_out = im_out.rotate(90, expand=True)
    elif orientation == 6:  # 90 CW = 270 CCW
        im_in = im_in.rotate(270, expand=True)
        im_out = im_out.rotate(270, expand=True)
    elif orientation == 3:  # 180
        im_in = im_in.rotate(180, expand=True)
        im_out = im_out.rotate(180, expand=True)

    return np.array(im_in), np.array(im_out), orientation
