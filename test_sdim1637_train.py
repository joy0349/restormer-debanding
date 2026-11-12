"""
Inference test script on SDIM1637.DNG from Datasets/train/DNG/unpaired_clean/
using the newly trained 11-Hour Hybrid Restormer model (net_g_latest.pth / iter 24,000).
Produces:
1. Original image
2. Model debanded image
3. Side-by-side comparison
4. Zoomed crop comparison
"""

import os
import sys
import time
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch
from test_sdim1637_hybrid import demosaic_4ch_to_rgb, restore_full_image_tiled, load_restormer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running test on device: {device}")

    dng_path = "/home/joy/projects/Restormer/Datasets/train/DNG/unpaired_clean/SDIM1637.DNG"
    model_path = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Hybrid_11H/models/net_g_latest.pth"
    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/d04c6aeb-588e-4680-a6dd-3332b1ae13ea"
    os.makedirs(artifact_dir, exist_ok=True)

    # 1. Read linear RAW
    print(f"Loading RAW DNG: {dng_path}...")
    linear_raw, bl, wl, pattern = read_dng_linear(dng_path, auto_rotate_horizontal=True)
    print(f"Loaded: RAW mosaic shape={linear_raw.shape}, pattern={pattern}, black={bl}, white={wl}")
    unpacked_4ch = unpack_bayer_to_4ch(linear_raw, pattern=pattern)

    # 2. Load trained hybrid model
    print(f"\nLoading trained model from: {model_path}...")
    model = load_restormer(model_path, device)

    # 3. Full-frame tiled inference with Hann window blending
    print("\nRunning debanding inference...")
    t0 = time.time()
    restored_4ch = restore_full_image_tiled(model, unpacked_4ch, tile_h=512, tile_w=512, overlap=64)
    elapsed = time.time() - t0
    print(f"Inference complete in {elapsed:.2f} seconds.")

    # 4. Demosaic to RGB
    print("\nDemosaicing RAW channels to RGB...")
    orig_rgb = demosaic_4ch_to_rgb(unpacked_4ch)
    debanded_rgb = demosaic_4ch_to_rgb(restored_4ch)

    # 5. Save individual full-resolution images
    orig_path = os.path.join(artifact_dir, "sdim1637_original.png")
    debanded_path = os.path.join(artifact_dir, "sdim1637_debanded.png")
    
    print(f"Saving original RGB: {orig_path}...")
    Image.fromarray(orig_rgb).save(orig_path)
    
    print(f"Saving debanded RGB: {debanded_path}...")
    Image.fromarray(debanded_rgb).save(debanded_path)

    # 6. Create Side-by-Side Comparison
    print("Generating side-by-side comparison...")
    target_w = 1600
    scale = target_w / orig_rgb.shape[1]
    target_h = int(orig_rgb.shape[0] * scale)

    im_orig = Image.fromarray(orig_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
    im_deband = Image.fromarray(debanded_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)

    padding = 24
    header_h = 70
    total_w = target_w * 2 + padding * 3
    total_h = target_h + header_h + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(20, 20, 26))
    draw = ImageDraw.Draw(canvas)

    draw.text((padding + 16, padding + 18), "1. Original RAW (SDIM1637.DNG - Banded Input)", fill=(240, 240, 240))
    canvas.paste(im_orig, (padding, header_h + padding))

    x1 = padding * 2 + target_w
    draw.text((x1 + 16, padding + 18), "2. Model Debanded Output (Hybrid 11H - Iter 24,000)", fill=(100, 255, 170))
    canvas.paste(im_deband, (x1, header_h + padding))

    comparison_path = os.path.join(artifact_dir, "sdim1637_comparison.png")
    canvas.save(comparison_path)
    print(f"Saved side-by-side comparison: {comparison_path}")

    # 7. Zoomed crop comparison (600x600 central crop at 1:1 pixel scale)
    H, W, _ = orig_rgb.shape
    cy, cx = H // 2, W // 2
    crop_size = 700
    y1, y2 = max(0, cy - crop_size // 2), min(H, cy + crop_size // 2)
    x1_c, x2_c = max(0, cx - crop_size // 2), min(W, cx + crop_size // 2)

    crop_orig = Image.fromarray(orig_rgb[y1:y2, x1_c:x2_c])
    crop_deband = Image.fromarray(debanded_rgb[y1:y2, x1_c:x2_c])

    cw, ch = crop_orig.width, crop_orig.height
    zoom_canvas = Image.new("RGB", (cw * 2 + padding * 3, ch + header_h + padding * 2), color=(20, 20, 26))
    zdraw = ImageDraw.Draw(zoom_canvas)

    zdraw.text((padding + 16, padding + 18), "Original RAW (1:1 Zoomed Detail)", fill=(240, 240, 240))
    zoom_canvas.paste(crop_orig, (padding, header_h + padding))

    zx1 = padding * 2 + cw
    zdraw.text((zx1 + 16, padding + 18), "Debanded Output (1:1 Zoomed Detail)", fill=(100, 255, 170))
    zoom_canvas.paste(crop_deband, (zx1, header_h + padding))

    zoom_path = os.path.join(artifact_dir, "sdim1637_crop_comparison.png")
    zoom_canvas.save(zoom_path)
    print(f"Saved zoomed crop comparison: {zoom_path}")

    print("\nALL TASKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
