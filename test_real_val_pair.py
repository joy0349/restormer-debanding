"""
Run inference on real validation pair (SDIM2623 banded vs SDIM2622 clean reference)
using the newly trained Hybrid model to evaluate real debanding performance.
"""

import os
import sys
import unittest.mock
sys.modules['cv2'] = unittest.mock.MagicMock()

import time
import torch
import numpy as np
from PIL import Image, ImageDraw

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch
from test_sdim1637_hybrid import demosaic_4ch_to_rgb, restore_full_image_tiled, load_restormer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running validation pair test on: {device}")

    model_path = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Hybrid/models/net_g_latest.pth"
    model = load_restormer(model_path, device)

    val_lq = "Datasets/val/DNG/banded/SDIM2623.DNG"
    val_gt = "Datasets/val/DNG/clean/SDIM2622.DNG"

    # Load RAWs
    linear_lq, _, _, pattern = read_dng_linear(val_lq, auto_rotate_horizontal=True)
    linear_gt, _, _, _ = read_dng_linear(val_gt, auto_rotate_horizontal=True)

    unpacked_lq = unpack_bayer_to_4ch(linear_lq, pattern=pattern)
    unpacked_gt = unpack_bayer_to_4ch(linear_gt, pattern=pattern)

    print("Running Restormer debanding on real banded shot SDIM2623...")
    restored_4ch = restore_full_image_tiled(model, unpacked_lq, tile_h=512, tile_w=512, overlap=64)

    lq_rgb = demosaic_4ch_to_rgb(unpacked_lq)
    gt_rgb = demosaic_4ch_to_rgb(unpacked_gt)
    restored_rgb = demosaic_4ch_to_rgb(restored_4ch)

    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/84a93c1c-ee2d-43e7-ac9b-84bbbc2c2dc6"
    
    # 3-way comparison (Banded Input vs Restored vs Clean Reference GT)
    target_w = 1400
    scale = target_w / lq_rgb.shape[1]
    target_h = int(lq_rgb.shape[0] * scale)

    im_lq = Image.fromarray(lq_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
    im_out = Image.fromarray(restored_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
    im_gt = Image.fromarray(gt_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)

    padding = 20
    header_h = 60
    total_w = target_w * 3 + padding * 4
    total_h = target_h + header_h + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    draw.text((padding + 10, padding + 15), "1. Real Banded Input (SDIM2623.DNG)", fill=(240, 240, 240))
    canvas.paste(im_lq, (padding, header_h + padding))

    x1 = padding * 2 + target_w
    draw.text((x1 + 10, padding + 15), "2. Hybrid Model Debanded Output", fill=(100, 255, 160))
    canvas.paste(im_out, (x1, header_h + padding))

    x2 = padding * 3 + target_w * 2
    draw.text((x2 + 10, padding + 15), "3. Clean Reference Ground Truth (SDIM2622.DNG)", fill=(240, 240, 240))
    canvas.paste(im_gt, (x2, header_h + padding))

    out_path = os.path.join(artifact_dir, "real_val_pair_sdim2623_comparison.png")
    canvas.save(out_path)
    print(f"Saved real validation pair comparison to: {out_path}")

    # Zoomed crop
    H, W, _ = lq_rgb.shape
    cy, cx = H // 2, W // 2
    cs = 600
    y1, y2 = max(0, cy - cs // 2), min(H, cy + cs // 2)
    x1_c, x2_c = max(0, cx - cs // 2), min(W, cx + cs // 2)

    crop_lq = Image.fromarray(lq_rgb[y1:y2, x1_c:x2_c])
    crop_out = Image.fromarray(restored_rgb[y1:y2, x1_c:x2_c])
    crop_gt = Image.fromarray(gt_rgb[y1:y2, x1_c:x2_c])

    cw, ch = crop_lq.width, crop_lq.height
    zoom_canvas = Image.new("RGB", (cw * 3 + padding * 4, ch + header_h + padding * 2), color=(20, 20, 24))
    zdraw = ImageDraw.Draw(zoom_canvas)

    zdraw.text((padding + 10, padding + 15), "Real Banded (Zoomed)", fill=(240, 240, 240))
    zoom_canvas.paste(crop_lq, (padding, header_h + padding))

    zx1 = padding * 2 + cw
    zdraw.text((zx1 + 10, padding + 15), "Hybrid Debanded (Zoomed)", fill=(100, 255, 160))
    zoom_canvas.paste(crop_out, (zx1, header_h + padding))

    zx2 = padding * 3 + cw * 2
    zdraw.text((zx2 + 10, padding + 15), "Clean Reference GT (Zoomed)", fill=(240, 240, 240))
    zoom_canvas.paste(crop_gt, (zx2, header_h + padding))

    zoom_path = os.path.join(artifact_dir, "real_val_pair_sdim2623_crop.png")
    zoom_canvas.save(zoom_path)
    print(f"Saved real validation pair crop to: {zoom_path}")


if __name__ == "__main__":
    main()
