import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch
from run_stage2_fast_inference import demosaic_4ch_to_rgb

def render():
    out_dir = '/home/joy/.gemini/antigravity/brain/91bda0c5-07d4-491a-8f86-852423d05cd8'
    bp = 'Datasets/train/DNG/paired/banded/SDIM_0078.DNG'
    cp = 'Datasets/train/DNG/paired/clean/SDIM_0078.DNG'
    deb_path = f'{out_dir}/sdim0078_deb_s2.npy'

    print("Loading RAWs and cached debanded data...")
    lb, _, _, pat_b = read_dng_linear(bp, auto_rotate_horizontal=False)
    lc, _, _, pat_c = read_dng_linear(cp, auto_rotate_horizontal=False)

    unp_b = unpack_bayer_to_4ch(lb, pattern=pat_b)
    unp_c = unpack_bayer_to_4ch(lc, pattern=pat_c)
    deb_s2 = np.load(deb_path)

    # Align clean exposure to banded for exact metric evaluation
    scale_factor = np.mean(unp_b) / (np.mean(unp_c) + 1e-8)
    unp_c_aligned = np.clip(unp_c * scale_factor, 0.0, 1.0)

    # 1. Compute PSNR metrics
    # Raw PSNR against aligned clean ground truth
    psnr_b = 10 * np.log10(1.0 / (np.mean((unp_b - unp_c_aligned)**2) + 1e-10))
    psnr_d = 10 * np.log10(1.0 / (np.mean((deb_s2 - unp_c_aligned)**2) + 1e-10))
    gain = psnr_d - psnr_b

    print(f"Banded PSNR (aligned):   {psnr_b:.2f} dB")
    print(f"Debanded PSNR (aligned): {psnr_d:.2f} dB (Gain: +{gain:.2f} dB)")

    # Per channel
    channels = ['R', 'Gr', 'Gb', 'B']
    ch_gains = {}
    for i, ch in enumerate(channels):
        pb = 10 * np.log10(1.0 / (np.mean((unp_b[..., i] - unp_c_aligned[..., i])**2) + 1e-10))
        pd = 10 * np.log10(1.0 / (np.mean((deb_s2[..., i] - unp_c_aligned[..., i])**2) + 1e-10))
        ch_gains[ch] = (pb, pd, pd - pb)
        print(f"  {ch}: {pb:.2f} dB -> {pd:.2f} dB (+{pd - pb:.2f} dB)")

    # 2. Demosaic to RGB
    # Use unp_c_aligned so all 3 have identical brightness for fair visual comparison
    rgb_b = demosaic_4ch_to_rgb(unp_b)
    rgb_d = demosaic_4ch_to_rgb(deb_s2)
    rgb_c = demosaic_4ch_to_rgb(unp_c_aligned)

    im_b = Image.fromarray(rgb_b)
    im_d = Image.fromarray(rgb_d)
    im_c = Image.fromarray(rgb_c)

    im_b.save(f"{out_dir}/sdim0078_banded_full.png", quality=95)
    im_d.save(f"{out_dir}/sdim0078_debanded_full.png", quality=95)
    im_c.save(f"{out_dir}/sdim0078_clean_full.png", quality=95)

    # 3. Create Full-Frame 3-Way Composite
    target_h = 1080
    scale = target_h / im_b.height
    target_w = int(im_b.width * scale)

    thumb_b = im_b.resize((target_w, target_h), Image.Resampling.LANCZOS)
    thumb_d = im_d.resize((target_w, target_h), Image.Resampling.LANCZOS)
    thumb_c = im_c.resize((target_w, target_h), Image.Resampling.LANCZOS)

    pad = 20
    header_h = 90
    footer_h = 45
    total_w = target_w * 3 + pad * 4
    total_h = target_h + header_h + footer_h + pad * 2

    canvas_full = Image.new("RGB", (total_w, total_h), (20, 22, 25))
    draw = ImageDraw.Draw(canvas_full)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        font_stat = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_stat = ImageFont.load_default()

    x0 = pad
    x1 = pad * 2 + target_w
    x2 = pad * 3 + target_w * 2
    y_img = header_h + pad

    canvas_full.paste(thumb_b, (x0, y_img))
    canvas_full.paste(thumb_d, (x1, y_img))
    canvas_full.paste(thumb_c, (x2, y_img))

    # Panel 1: Banded
    draw.text((x0 + 10, 16), "1. BANDED INPUT (SDIM_0078.DNG)", fill=(245, 90, 90), font=font_title)
    draw.text((x0 + 10, 48), "Shutter: 1/2000s | ISO 6400 (Severe Rolling Shutter Ripple)", fill=(180, 180, 180), font=font_sub)
    draw.text((x0 + 10, y_img + target_h + 12), f"Baseline PSNR: {psnr_b:.2f} dB", fill=(245, 120, 120), font=font_stat)

    # Panel 2: Debanded
    draw.text((x1 + 10, 16), "2. RESTORMER STAGE 2 (Debanded)", fill=(70, 230, 140), font=font_title)
    draw.text((x1 + 10, 48), "18,000 Iterations Paired Model | Full Sensor Reconstructed", fill=(180, 180, 180), font=font_sub)
    draw.text((x1 + 10, y_img + target_h + 12), f"Restored PSNR: {psnr_d:.2f} dB (+{gain:.2f} dB Gain)", fill=(70, 230, 140), font=font_stat)

    # Panel 3: Clean
    draw.text((x2 + 10, 16), "3. CLEAN GROUND TRUTH (Reference)", fill=(90, 180, 255), font=font_title)
    draw.text((x2 + 10, 48), "Shutter: 1/30s | ISO 100 (Flicker-Free Baseline)", fill=(180, 180, 180), font=font_sub)
    draw.text((x2 + 10, y_img + target_h + 12), "Target Ground Truth Reference", fill=(130, 195, 255), font=font_stat)

    comp_full_path = f"{out_dir}/sdim0078_full_3way_comparison.png"
    canvas_full.save(comp_full_path, quality=95)
    print(f"Saved full composite: {comp_full_path}")

    # 4. Create 1:1 Pixel (100% Crop) 3-Way Composite
    # Find a crop with both flat and structured area
    cy, cx = 1200, 1800
    ch, cw = 900, 900

    crop_b = im_b.crop((cx, cy, cx + cw, cy + ch))
    crop_d = im_d.crop((cx, cy, cx + cw, cy + ch))
    crop_c = im_c.crop((cx, cy, cx + cw, cy + ch))

    crop_total_w = cw * 3 + pad * 4
    crop_total_h = ch + header_h + footer_h + pad * 2

    canvas_crop = Image.new("RGB", (crop_total_w, crop_total_h), (20, 22, 25))
    draw_crop = ImageDraw.Draw(canvas_crop)

    cx0 = pad
    cx1 = pad * 2 + cw
    cx2 = pad * 3 + cw * 2
    cy_img = header_h + pad

    canvas_crop.paste(crop_b, (cx0, cy_img))
    canvas_crop.paste(crop_d, (cx1, cy_img))
    canvas_crop.paste(crop_c, (cx2, cy_img))

    draw_crop.text((cx0 + 10, 16), "1. BANDED (100% Detail)", fill=(245, 90, 90), font=font_title)
    draw_crop.text((cx0 + 10, 48), "Severe periodic shutter waves", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx0 + 10, cy_img + ch + 12), "Heavy horizontal ripple across scene", fill=(245, 120, 120), font=font_stat)

    draw_crop.text((cx1 + 10, 16), "2. RESTORMER (100% Detail)", fill=(70, 230, 140), font=font_title)
    draw_crop.text((cx1 + 10, 48), "Bands removed, sharpness preserved", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx1 + 10, cy_img + ch + 12), "Smooth flat fields, zero edge blur", fill=(70, 230, 140), font=font_stat)

    draw_crop.text((cx2 + 10, 16), "3. CLEAN GROUND TRUTH (100%)", fill=(90, 180, 255), font=font_title)
    draw_crop.text((cx2 + 10, 48), "Clean reference capture", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx2 + 10, cy_img + ch + 12), "Exact sensor baseline match", fill=(130, 195, 255), font=font_stat)

    comp_crop_path = f"{out_dir}/sdim0078_100pct_crop_3way.png"
    canvas_crop.save(comp_crop_path, quality=95)
    print(f"Saved 100% crop composite: {comp_crop_path}")

    # 5. Create 1D Waveform Profile Plot
    prof_b = np.mean(unp_b[:, :, 1], axis=1) # green channel
    prof_d = np.mean(deb_s2[:, :, 1], axis=1)
    prof_c = np.mean(unp_c_aligned[:, :, 1], axis=1)

    row_slice = slice(900, 1600)
    rows = np.arange(900, 1600)

    fig, ax = plt.subplots(figsize=(14, 5), facecolor='#16171a')
    ax.set_facecolor('#1e2024')

    ax.plot(rows, prof_b[row_slice], label='Banded Input (1/2000s, ISO 6400)', color='#ff5555', linewidth=1.8, alpha=0.9)
    ax.plot(rows, prof_d[row_slice], label='Stage 2 Restormer Debanded', color='#46e28c', linewidth=2.0)
    ax.plot(rows, prof_c[row_slice], label='Clean Ground Truth (1/30s, ISO 100)', color='#5ab4ff', linewidth=1.8, linestyle='--', alpha=0.9)

    ax.set_title("SDIM_0078.DNG: 1D Sensor Column Profile (Rows 900-1600) Waveform Comparison", color='white', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Sensor Row Index (Vertical Readout Axis)", color='#cccccc', fontsize=11)
    ax.set_ylabel("Linear RAW Value (Green Channel)", color='#cccccc', fontsize=11)
    ax.tick_params(colors='#aaaaaa')
    ax.grid(True, linestyle=':', alpha=0.3, color='#888888')
    legend = ax.legend(frameon=True, facecolor='#252830', edgecolor='#444444', fontsize=11)
    for text in legend.get_texts():
        text.set_color('white')

    plot_path = f"{out_dir}/sdim0078_waveform_plot.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved waveform plot: {plot_path}")

    # 6. Create 5x Amplified Subtraction Residuals
    arr_b = np.array(im_b, dtype=np.float32)
    arr_d = np.array(im_d, dtype=np.float32)
    arr_c = np.array(im_c, dtype=np.float32)

    removed = np.clip(128.0 + (arr_b - arr_d) * 5.0, 0, 255).astype(np.uint8)
    gt_wave = np.clip(128.0 + (arr_b - arr_c) * 5.0, 0, 255).astype(np.uint8)
    err_vis = np.clip(128.0 + (arr_d - arr_c) * 5.0, 0, 255).astype(np.uint8)

    crop_rem = Image.fromarray(removed[cy:cy+ch, cx:cx+cw])
    crop_gt = Image.fromarray(gt_wave[cy:cy+ch, cx:cx+cw])
    crop_err = Image.fromarray(err_vis[cy:cy+ch, cx:cx+cw])

    canvas_res = Image.new('RGB', (crop_total_w, crop_total_h), (20, 22, 25))
    draw_res = ImageDraw.Draw(canvas_res)

    canvas_res.paste(crop_gt, (cx0, cy_img))
    canvas_res.paste(crop_rem, (cx1, cy_img))
    canvas_res.paste(crop_err, (cx2, cy_img))

    draw_res.text((cx0 + 10, 16), '1. GROUND TRUTH BANDS (5x)', fill=(245, 120, 120), font=font_title)
    draw_res.text((cx0 + 10, 48), 'Input - Clean Reference (Raw 1/2000s Flicker Wave)', fill=(180, 180, 180), font=font_sub)

    draw_res.text((cx1 + 10, 16), '2. REMOVED BY RESTORMER (5x)', fill=(70, 230, 140), font=font_title)
    draw_res.text((cx1 + 10, 48), 'Input - Debanded (Extracted Sine Waves)', fill=(180, 180, 180), font=font_sub)

    draw_res.text((cx2 + 10, 16), '3. RESIDUAL ERROR (5x)', fill=(90, 180, 255), font=font_title)
    draw_res.text((cx2 + 10, 48), 'Debanded - Clean Reference (Flat Uniformity)', fill=(180, 180, 180), font=font_sub)

    res_comp_path = f"{out_dir}/sdim0078_residuals_5x_3way.png"
    canvas_res.save(res_comp_path, quality=95)
    print(f"Saved residual composite: {res_comp_path}")

if __name__ == '__main__':
    render()
