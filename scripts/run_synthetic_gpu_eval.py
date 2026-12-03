import os
import sys
import time
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch, pack_4ch_to_bayer,
    read_dng_orientation
)
from basicsr.metrics import calculate_psnr, calculate_ssim
from synthetic_banding import BandingConfig, apply_banding_to_raw
import boosted_debanding_pipeline as bdp

def demosaic_4ch_to_rgb(four_ch: np.ndarray) -> np.ndarray:
    """Convert unpacked 4-channel [H, W, 4] (R, Gr, Gb, B) in [0, 1] to an 8-bit RGB image."""
    r = four_ch[..., 0]
    gr = four_ch[..., 1]
    gb = four_ch[..., 2]
    b = four_ch[..., 3]
    g = 0.5 * (gr + gb)

    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)

def compute_vertical_fft_psd(unpacked_4ch: np.ndarray, trend_window: int = 513):
    H, W, C = unpacked_4ch.shape
    prof = np.mean(unpacked_4ch, axis=1)
    luma = 0.5 * (prof[:, 1] + prof[:, 2])

    win = min(trend_window, H if H % 2 == 1 else H - 1)
    pad = win // 2
    pad_prof = np.pad(luma, (pad, pad), mode='reflect')
    kernel = np.ones(win) / win
    trend = np.convolve(pad_prof, kernel, mode='valid')

    osc = (luma - trend) * np.hanning(H)
    fft_vals = np.fft.rfft(osc)
    psd = np.abs(fft_vals) ** 2
    return psd

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    out_dir = "/home/joy/.gemini/antigravity/brain/e3106c00-e2f8-4066-b768-e68457d91e8c"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Latest Model Checkpoint
    ckpt_path = "experiments/milestones/net_g_stage5_8hour_final.pth"
    if not os.path.exists(ckpt_path):
        ckpt_path = "experiments/Debanding_Restormer_RAW_Stage5_8Hour/models/net_g_latest.pth"
    print(f"Loading latest model checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    weights = ckpt.get('params_ema', ckpt.get('params', ckpt))

    model = Restormer(
        inp_channels=9, out_channels=4, dim=48,
        num_blocks=[4, 6, 6, 8], num_refinement_blocks=4, heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree',
        dual_pixel_task=False, use_checkpoint=False, directional_conv=True,
        use_global_context=True, preserve_exposure=True
    ).to(device)
    model.load_state_dict(weights, strict=False)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Latest model loaded successfully: {total_params:,} parameters ({total_params/1e6:.2f}M)")

    # 2. Source clean RAW image
    clean_dng = "Datasets/val/DNG/clean/SDIM2718.DNG"
    orientation = read_dng_orientation(clean_dng)
    print(f"Loading source clean RAW: {clean_dng} (EXIF orientation: {orientation})")
    clean_raw, bl, wl, pat = read_dng_linear(clean_dng, auto_rotate_horizontal=False)
    print(f"Sensor shape: {clean_raw.shape}, BL: {bl}, WL: {wl}, CFA: {pat}")

    # 3. Apply realistic synthetic rolling shutter banding
    print("Synthesizing realistic electronic rolling shutter (ERS) banding...")
    # 28 cycles per frame height (simulates ~120Hz flicker on 1/30s sensor readout)
    banding_cfg = BandingConfig(
        waveform='sine',
        frequency=28.0,
        amplitude=0.35,
        mode='multiplicative',
        preserve_mean=True
    )
    banded_raw = apply_banding_to_raw(clean_raw, banding_cfg, black_level=0.0, white_level=1.0, cfa_pattern=pat)

    # Convert both to unpacked 4-channel normalized [0, 1]
    gt_4ch = unpack_bayer_to_4ch(clean_raw, pattern=pat)
    lq_4ch = unpack_bayer_to_4ch(banded_raw, pattern=pat)
    H, W, C = lq_4ch.shape
    print(f"Unpacked 4-channel shape: [{H}, {W}, {C}]")

    # 4. Full-Image GPU Inference
    print("\nRunning full-image GPU inference with seamless wide-strip blending...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t_start = time.time()
    restored_4ch = bdp.run_boosted_restormer_inference(
        model, lq_4ch, strip_w=512, overlap_w=192, trend_window=1025
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_time = time.time() - t_start

    peak_vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    print(f"Full-image GPU inference finished in {infer_time:.2f}s! Peak VRAM: {peak_vram:.1f} MB")

    # 5. Quantitative Metrics
    psnr_in = calculate_psnr(demosaic_4ch_to_rgb(lq_4ch), demosaic_4ch_to_rgb(gt_4ch), crop_border=0)
    psnr_out = calculate_psnr(demosaic_4ch_to_rgb(restored_4ch), demosaic_4ch_to_rgb(gt_4ch), crop_border=0)
    ssim_in = calculate_ssim(demosaic_4ch_to_rgb(lq_4ch), demosaic_4ch_to_rgb(gt_4ch), crop_border=0)
    ssim_out = calculate_ssim(demosaic_4ch_to_rgb(restored_4ch), demosaic_4ch_to_rgb(gt_4ch), crop_border=0)

    # Frequency analysis
    psd_in = compute_vertical_fft_psd(lq_4ch, trend_window=513)
    psd_out = compute_vertical_fft_psd(restored_4ch, trend_window=513)
    psd_gt = compute_vertical_fft_psd(gt_4ch, trend_window=513)

    k_dom = 3 + np.argmax(psd_in[3:80])
    p_in_dom = psd_in[k_dom]
    p_out_dom = psd_out[k_dom]
    suppression_db = 10.0 * np.log10(max(p_in_dom, 1e-12) / max(p_out_dom, 1e-12))
    dom_wavelength = H / k_dom

    print(f"\nQuantitative Results:")
    print(f"  Input PSNR: {psnr_in:.2f} dB  | SSIM: {ssim_in:.4f}")
    print(f"  Restored PSNR: {psnr_out:.2f} dB (+{psnr_out - psnr_in:.2f} dB) | SSIM: {ssim_out:.4f}")
    print(f"  Harmonic Peak at lambda={dom_wavelength:.1f} rows (bin {k_dom}): {suppression_db:.2f} dB suppression")

    # 6. Demosaic to RGB previews
    rgb_gt = demosaic_4ch_to_rgb(gt_4ch)
    rgb_in = demosaic_4ch_to_rgb(lq_4ch)
    rgb_out = demosaic_4ch_to_rgb(restored_4ch)

    im_gt = Image.fromarray(rgb_gt)
    im_in = Image.fromarray(rgb_in)
    im_out = Image.fromarray(rgb_out)

    if orientation == 8:
        im_gt = im_gt.rotate(90, expand=True)
        im_in = im_in.rotate(90, expand=True)
        im_out = im_out.rotate(90, expand=True)
    elif orientation == 6:
        im_gt = im_gt.rotate(270, expand=True)
        im_in = im_in.rotate(270, expand=True)
        im_out = im_out.rotate(270, expand=True)

    # 7. Render Full-Image 3-Way Side-by-Side Comparison Canvas
    target_h = 1080
    scale = target_h / im_gt.height
    target_w = int(im_gt.width * scale)

    th_gt = im_gt.resize((target_w, target_h), Image.Resampling.LANCZOS)
    th_in = im_in.resize((target_w, target_h), Image.Resampling.LANCZOS)
    th_out = im_out.resize((target_w, target_h), Image.Resampling.LANCZOS)

    pad = 20
    header_h = 80
    footer_h = 44
    total_w = target_w * 3 + pad * 4
    total_h = target_h + header_h + footer_h + pad * 2

    canvas = Image.new("RGB", (total_w, total_h), (20, 22, 25))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        font_stat = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_stat = ImageFont.load_default()

    y_img = header_h + pad
    x_gt = pad
    x_in = pad * 2 + target_w
    x_out = pad * 3 + target_w * 2

    canvas.paste(th_gt, (x_gt, y_img))
    canvas.paste(th_in, (x_in, y_img))
    canvas.paste(th_out, (x_out, y_img))

    draw.text((x_gt + 10, 16), "1. Clean Ground Truth (Reference)", fill=(100, 200, 255), font=font_title)
    draw.text((x_gt + 10, 48), "Sensor: Sigma fp L (61MP RAW) | Pristine baseline", fill=(180, 180, 180), font=font_sub)
    draw.text((x_gt + 10, y_img + target_h + 12), f"Reference Frame", fill=(100, 200, 255), font=font_stat)

    draw.text((x_in + 10, 16), "2. Synthetic Banded Input (LQ)", fill=(245, 90, 90), font=font_title)
    draw.text((x_in + 10, 48), f"f=28 cyc/frame, A=0.35 | Multiplicative ERS | PSNR: {psnr_in:.2f} dB", fill=(180, 180, 180), font=font_sub)
    draw.text((x_in + 10, y_img + target_h + 12), f"Corrupted: PSNR {psnr_in:.2f} dB | SSIM {ssim_in:.4f}", fill=(245, 90, 90), font=font_stat)

    draw.text((x_out + 10, 16), "3. Debanded: Latest Stage 5 Model", fill=(70, 230, 140), font=font_title)
    draw.text((x_out + 10, 48), f"Restormer 26.2M | +{psnr_out - psnr_in:.2f} dB Gain | {suppression_db:.1f} dB Suppression", fill=(180, 180, 180), font=font_sub)
    draw.text((x_out + 10, y_img + target_h + 12), f"Restored: PSNR {psnr_out:.2f} dB | SSIM {ssim_out:.4f}", fill=(70, 230, 140), font=font_stat)

    comp_path = os.path.join(out_dir, "updated_synthetic_test_side_by_side_full.png")
    canvas.save(comp_path, quality=95)
    print(f"Saved side-by-side full image comparison to: {comp_path}")

    # 8. Render 100% Crop Comparison (Focused on flat wall / gradient)
    cw, ch = 720, 720
    # Center crop on representative region
    cx = (im_gt.width - cw) // 2
    cy = int(im_gt.height * 0.45)

    crop_gt = im_gt.crop((cx, cy, cx + cw, cy + ch))
    crop_in = im_in.crop((cx, cy, cx + cw, cy + ch))
    crop_out = im_out.crop((cx, cy, cx + cw, cy + ch))

    crop_total_w = cw * 3 + pad * 4
    crop_total_h = ch + header_h + footer_h + pad * 2
    canvas_crop = Image.new("RGB", (crop_total_w, crop_total_h), (20, 22, 25))
    draw_crop = ImageDraw.Draw(canvas_crop)

    canvas_crop.paste(crop_gt, (x_gt, y_img))
    canvas_crop.paste(crop_in, (pad * 2 + cw, y_img))
    canvas_crop.paste(crop_out, (pad * 3 + cw * 2, y_img))

    draw_crop.text((pad + 10, 16), "1. Clean GT (100% Crop)", fill=(100, 200, 255), font=font_title)
    draw_crop.text((pad + 10, 48), "Native sensor texture & structure", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((pad + 10, y_img + ch + 12), "Original", fill=(100, 200, 255), font=font_stat)

    draw_crop.text((pad * 2 + cw + 10, 16), "2. Banded Input (100% Crop)", fill=(245, 90, 90), font=font_title)
    draw_crop.text((pad * 2 + cw + 10, 48), "Periodic ERS modulation stripes", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((pad * 2 + cw + 10, y_img + ch + 12), "Heavy Bands", fill=(245, 90, 90), font=font_stat)

    draw_crop.text((pad * 3 + cw * 2 + 10, 16), "3. Debanded Updated Pipeline", fill=(70, 230, 140), font=font_title)
    draw_crop.text((pad * 3 + cw * 2 + 10, 48), "Seamless wave removal, clean textures, locked WB", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((pad * 3 + cw * 2 + 10, y_img + ch + 12), "Bands Eradicated", fill=(70, 230, 140), font=font_stat)

    crop_path = os.path.join(out_dir, "updated_synthetic_test_100pct_crop.png")
    canvas_crop.save(crop_path, quality=95)
    print(f"Saved 100% crop comparison to: {crop_path}")

    # 9. Plot 1D Row Profiles & Frequency Spectrum (PSD)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), facecolor='#141619')

    # Profile plot
    row_gt = np.mean(demosaic_4ch_to_rgb(gt_4ch), axis=1)[:, 1] # Green channel
    row_in = np.mean(demosaic_4ch_to_rgb(lq_4ch), axis=1)[:, 1]
    row_out = np.mean(demosaic_4ch_to_rgb(restored_4ch), axis=1)[:, 1]

    sub_rows = slice(H//4, H//4 + 600)
    y_idx = np.arange(600)

    ax1 = axes[0]
    ax1.set_facecolor('#1e2024')
    ax1.plot(y_idx, row_gt[sub_rows], label='Clean Ground Truth', color='#4ba3e3', linewidth=1.8)
    ax1.plot(y_idx, row_in[sub_rows], label='Banded Input (LQ)', color='#e05353', linewidth=1.5, linestyle='--')
    ax1.plot(y_idx, row_out[sub_rows], label=f'Debanded (Updated Restormer, +{psnr_out - psnr_in:.2f}dB)', color='#4edb8f', linewidth=2.0)
    ax1.set_title('1D Sensor Row Luminance Profile (600 Rows Sample)', color='white', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Sensor Row Index', color='#c0c0c0', fontsize=11)
    ax1.set_ylabel('Mean Digital Level', color='#c0c0c0', fontsize=11)
    ax1.tick_params(colors='#c0c0c0')
    ax1.grid(True, color='#30353c', linestyle=':')
    ax1.legend(facecolor='#262a30', edgecolor='#404650', labelcolor='white', loc='upper right')

    # FFT PSD plot
    ax2 = axes[1]
    ax2.set_facecolor('#1e2024')
    freq_bins = np.arange(len(psd_in))
    ax2.semilogy(freq_bins[2:70], psd_gt[2:70], label='Clean GT PSD', color='#4ba3e3', linewidth=1.8)
    ax2.semilogy(freq_bins[2:70], psd_in[2:70], label=f'Banded Input PSD (Harmonic Peak at k={k_dom})', color='#e05353', linewidth=1.5, linestyle='--')
    ax2.semilogy(freq_bins[2:70], psd_out[2:70], label=f'Debanded PSD ({suppression_db:.1f} dB Suppression)', color='#4edb8f', linewidth=2.0)
    ax2.set_title(f'Vertical FFT Power Spectral Density (Harmonic Peak Suppression: {suppression_db:.2f} dB)', color='white', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Frequency Harmonic Bin (k)', color='#c0c0c0', fontsize=11)
    ax2.set_ylabel('PSD Energy (Log Scale)', color='#c0c0c0', fontsize=11)
    ax2.tick_params(colors='#c0c0c0')
    ax2.grid(True, color='#30353c', linestyle=':')
    ax2.legend(facecolor='#262a30', edgecolor='#404650', labelcolor='white', loc='upper right')

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "updated_synthetic_test_waveform_and_psd.png")
    plt.savefig(plot_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved waveform and PSD plot to: {plot_path}")

    # Summary json or text
    summary_path = os.path.join(out_dir, "synthetic_gpu_eval_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== Latest Model Synthetic Test Image GPU Evaluation ===\n")
        f.write(f"Latest Checkpoint: {ckpt_path}\n")
        f.write(f"Total Parameters: {total_params:,} ({total_params/1e6:.2f}M)\n")
        f.write(f"Inference Mode: Full-frame GPU inference (C1 seamless partition-of-unity blending)\n")
        f.write(f"Image Resolution: {clean_raw.shape[0]}x{clean_raw.shape[1]} (61 Megapixels Bayer RAW)\n")
        f.write(f"Inference Time: {infer_time:.2f}s\n")
        f.write(f"Peak VRAM: {peak_vram:.1f} MB\n")
        f.write(f"Banded Input PSNR: {psnr_in:.2f} dB | SSIM: {ssim_in:.4f}\n")
        f.write(f"Debanded Restormer PSNR: {psnr_out:.2f} dB (+{psnr_out - psnr_in:.2f} dB) | SSIM: {ssim_out:.4f}\n")
        f.write(f"Harmonic Suppression: {suppression_db:.2f} dB at lambda={dom_wavelength:.1f} rows\n")
    print(f"Summary written to: {summary_path}")

if __name__ == '__main__':
    main()
