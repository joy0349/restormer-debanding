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
    test_path = 'Datasets/test/SDIM1637.DNG'

    print("Loading RAW input and debanded arrays...")
    lin, _, _, pat = read_dng_linear(test_path, auto_rotate_horizontal=False)
    unp_in = unpack_bayer_to_4ch(lin, pattern=pat)

    deb_no_rot = np.load(f'{out_dir}/sdim1637_deb_no_rot.npy')
    deb_with_rot = np.load(f'{out_dir}/sdim1637_deb_with_rot.npy')

    # Demosaic to RGB in sensor landscape space
    print("Demosaicing 4-channel Bayer arrays to RGB...")
    rgb_in = demosaic_4ch_to_rgb(unp_in)
    rgb_no_rot = demosaic_4ch_to_rgb(deb_no_rot)
    rgb_with_rot = demosaic_4ch_to_rgb(deb_with_rot)

    # Convert to PIL Image
    im_in_land = Image.fromarray(rgb_in)
    im_no_rot_land = Image.fromarray(rgb_no_rot)
    im_with_rot_land = Image.fromarray(rgb_with_rot)

    # Upright Orientation (EXIF Orientation 8: 90 deg CCW / 270 deg CW)
    im_in_up = im_in_land.rotate(90, expand=True)
    im_no_rot_up = im_no_rot_land.rotate(90, expand=True)
    im_with_rot_up = im_with_rot_land.rotate(90, expand=True)

    # Save individual full upright images
    im_in_up.save(f'{out_dir}/sdim1637_input_upright.png', quality=95)
    im_no_rot_up.save(f'{out_dir}/sdim1637_no_rot_upright.png', quality=95)
    im_with_rot_up.save(f'{out_dir}/sdim1637_with_rot_upright.png', quality=95)

    # 1. Full-Image 3-Way Upright Composite
    target_h = 1500
    scale = target_h / im_in_up.height
    target_w = int(im_in_up.width * scale)

    thumb_in = im_in_up.resize((target_w, target_h), Image.Resampling.LANCZOS)
    thumb_no_rot = im_no_rot_up.resize((target_w, target_h), Image.Resampling.LANCZOS)
    thumb_with_rot = im_with_rot_up.resize((target_w, target_h), Image.Resampling.LANCZOS)

    pad = 24
    header_h = 96
    footer_h = 50
    comp_w = target_w * 3 + pad * 4
    comp_h = target_h + header_h + footer_h + pad * 2

    canvas = Image.new("RGB", (comp_w, comp_h), (20, 22, 25))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        font_stat = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_stat = ImageFont.load_default()

    x0 = pad
    x1 = pad * 2 + target_w
    x2 = pad * 3 + target_w * 2
    y_img = header_h + pad

    canvas.paste(thumb_in, (x0, y_img))
    canvas.paste(thumb_no_rot, (x1, y_img))
    canvas.paste(thumb_with_rot, (x2, y_img))

    # Panel 1: Banded Input
    draw.text((x0 + 10, 18), "1. BANDED RAW INPUT", fill=(245, 90, 90), font=font_title)
    draw.text((x0 + 10, 52), "SDIM1637.DNG | Upright Portrait Orientation", fill=(180, 180, 180), font=font_sub)
    draw.text((x0 + 10, y_img + target_h + 14), "Raw Captured Frame with Ambient Flicker Waves", fill=(245, 120, 120), font=font_stat)

    # Panel 2: Without 90-degree Rotation
    draw.text((x1 + 10, 18), "2. DEBANDED WITHOUT 90° ROTATION", fill=(255, 180, 60), font=font_title)
    draw.text((x1 + 10, 52), "Standard Sensor-Row Axis Filtering", fill=(180, 180, 180), font=font_sub)
    draw.text((x1 + 10, y_img + target_h + 14), "Processes Across Landscape Sensor Rows", fill=(255, 180, 60), font=font_stat)

    # Panel 3: With 90-degree Rotation
    draw.text((x2 + 10, 18), "3. DEBANDED WITH 90° ROTATION", fill=(70, 230, 140), font=font_title)
    draw.text((x2 + 10, 52), "Transposed Sensor-Column Axis Filtering", fill=(180, 180, 180), font=font_sub)
    draw.text((x2 + 10, y_img + target_h + 14), "Rotated Bayer CFA (Aligns Display Stripes to Model 1D Filters)", fill=(70, 230, 140), font=font_stat)

    full_comp_path = f"{out_dir}/sdim1637_full_image_rot_comparison.png"
    canvas.save(full_comp_path, quality=95)
    print(f"Saved full comparison: {full_comp_path}")

    # 2. 100% Pixel Detail Crop (1:1 Zoom)
    # Target flat shadow/wall region in upright image where stripes are clearest
    # In upright (3172 x 4768)
    cy, cx = 1600, 1100
    ch, cw = 900, 900

    crop_in = im_in_up.crop((cx, cy, cx + cw, cy + ch))
    crop_no_rot = im_no_rot_up.crop((cx, cy, cx + cw, cy + ch))
    crop_with_rot = im_with_rot_up.crop((cx, cy, cx + cw, cy + ch))

    crop_total_w = cw * 3 + pad * 4
    crop_total_h = ch + header_h + footer_h + pad * 2
    canvas_crop = Image.new("RGB", (crop_total_w, crop_total_h), (20, 22, 25))
    draw_crop = ImageDraw.Draw(canvas_crop)

    cx0 = pad
    cx1 = pad * 2 + cw
    cx2 = pad * 3 + cw * 2
    cy_img = header_h + pad

    canvas_crop.paste(crop_in, (cx0, cy_img))
    canvas_crop.paste(crop_no_rot, (cx1, cy_img))
    canvas_crop.paste(crop_with_rot, (cx2, cy_img))

    draw_crop.text((cx0 + 10, 18), "1. BANDED INPUT (100% Crop)", fill=(245, 90, 90), font=font_title)
    draw_crop.text((cx0 + 10, 52), "Raw sensor flicker ripple", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx0 + 10, cy_img + ch + 14), "Distinct vertical lines visible on screen", fill=(245, 120, 120), font=font_stat)

    draw_crop.text((cx1 + 10, 18), "2. WITHOUT ROTATION (100% Crop)", fill=(255, 180, 60), font=font_title)
    draw_crop.text((cx1 + 10, 52), "Filtered perpendicular to on-screen lines", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx1 + 10, cy_img + ch + 14), "Horizontal residual suppression only", fill=(255, 180, 60), font=font_stat)

    draw_crop.text((cx2 + 10, 18), "3. WITH 90° ROTATION (100% Crop)", fill=(70, 230, 140), font=font_title)
    draw_crop.text((cx2 + 10, 52), "Filtered parallel to on-screen lines", fill=(180, 180, 180), font=font_sub)
    draw_crop.text((cx2 + 10, cy_img + ch + 14), "On-screen vertical banding lines wiped out", fill=(70, 230, 140), font=font_stat)

    crop_comp_path = f"{out_dir}/sdim1637_crop_rot_comparison.png"
    canvas_crop.save(crop_comp_path, quality=95)
    print(f"Saved crop comparison: {crop_comp_path}")

    # 3. Harmonic Spectrum Plot (1D profile across on-screen width)
    # In upright image: width is 3172 (across columns on screen).
    # Mean across upright height (rows 4768) gives 1D on-screen width profile:
    arr_in_up = np.array(im_in_up, dtype=np.float32).mean(axis=-1)
    arr_no_rot_up = np.array(im_no_rot_up, dtype=np.float32).mean(axis=-1)
    arr_with_rot_up = np.array(im_with_rot_up, dtype=np.float32).mean(axis=-1)

    # 1D profile across screen width
    prof_in_w = np.mean(arr_in_up, axis=0)
    prof_no_rot_w = np.mean(arr_no_rot_up, axis=0)
    prof_with_rot_w = np.mean(arr_with_rot_up, axis=0)

    # 1D profile down screen height
    prof_in_h = np.mean(arr_in_up, axis=1)
    prof_no_rot_h = np.mean(arr_no_rot_up, axis=1)
    prof_with_rot_h = np.mean(arr_with_rot_up, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5), facecolor='#16171a')
    for ax in (ax1, ax2):
        ax.set_facecolor('#1e2024')
        ax.tick_params(colors='#aaaaaa')
        ax.grid(True, linestyle=':', alpha=0.3, color='#888888')

    # Left plot: Across Screen Width (Sensor Row Readout Axis in Portrait)
    w_slice = slice(800, 1600)
    ax1.plot(prof_in_w[w_slice], label='Input (Banded)', color='#ff5555', linewidth=1.8, alpha=0.9)
    ax1.plot(prof_no_rot_w[w_slice], label='Without 90° Rotation', color='#ffb43c', linewidth=1.8, linestyle='--')
    ax1.plot(prof_with_rot_w[w_slice], label='With 90° Rotation (Aligned)', color='#46e28c', linewidth=2.0)
    ax1.set_title("1D Profile Across Screen Width (Vertical Screen Lines)", color='white', fontsize=12, fontweight='bold')
    ax1.set_xlabel("Horizontal Screen Pixel Index", color='#cccccc')
    ax1.set_ylabel("Brightness", color='#cccccc')
    leg1 = ax1.legend(frameon=True, facecolor='#252830', edgecolor='#444444')
    for t in leg1.get_texts(): t.set_color('white')

    # Right plot: Down Screen Height (Sensor Column Axis in Portrait)
    h_slice = slice(1500, 2300)
    ax2.plot(prof_in_h[h_slice], label='Input (Banded)', color='#ff5555', linewidth=1.8, alpha=0.9)
    ax2.plot(prof_no_rot_h[h_slice], label='Without 90° Rotation', color='#ffb43c', linewidth=2.0)
    ax2.plot(prof_with_rot_h[h_slice], label='With 90° Rotation', color='#46e28c', linewidth=1.8, linestyle='--')
    ax2.set_title("1D Profile Down Screen Height (Horizontal Screen Lines)", color='white', fontsize=12, fontweight='bold')
    ax2.set_xlabel("Vertical Screen Pixel Index", color='#cccccc')
    ax2.set_ylabel("Brightness", color='#cccccc')
    leg2 = ax2.legend(frameon=True, facecolor='#252830', edgecolor='#444444')
    for t in leg2.get_texts(): t.set_color('white')

    spec_path = f"{out_dir}/sdim1637_spectral_rot_comparison.png"
    plt.tight_layout()
    plt.savefig(spec_path, dpi=180, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved profile comparison: {spec_path}")

if __name__ == '__main__':
    render()
