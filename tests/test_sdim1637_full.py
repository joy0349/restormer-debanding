"""
Run Restormer debanding across the entire SDIM1637.DNG RAW image in overlapping tiles.
Produces a side-by-side full-resolution comparison image.
"""

import os
import glob
import math
import time
import torch
import numpy as np
from PIL import Image, ImageDraw

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch


def demosaic_4ch_to_rgb(four_ch: np.ndarray) -> np.ndarray:
    """Convert unpacked 4-channel [H, W, 4] (R, Gr, Gb, B) in [0, 1] to an 8-bit RGB image."""
    r = four_ch[..., 0]
    gr = four_ch[..., 1]
    gb = four_ch[..., 2]
    b = four_ch[..., 3]
    g = 0.5 * (gr + gb)

    # Approximate daylight white balance gains
    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    # Gamma 2.2 mapping
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)


def restore_full_image_tiled(
    model: torch.nn.Module,
    unpacked_4ch: np.ndarray,
    tile_h: int = 512,
    tile_w: int = 512,
    overlap: int = 32
) -> np.ndarray:
    """Run model across full 4-channel array in sliding tiles with linear blending in overlap zones."""
    H, W, C = unpacked_4ch.shape
    output = np.zeros((H, W, C), dtype=np.float32)
    weight = np.zeros((H, W, 1), dtype=np.float32)

    # 2D Hann / linear blending window for smooth overlap blending
    wy = np.sin(np.linspace(0, np.pi, tile_h)) ** 2
    wx = np.sin(np.linspace(0, np.pi, tile_w)) ** 2
    w_tile = (wy[:, None] * wx[None, :])[:, :, None].astype(np.float32)

    stride_y = tile_h - overlap
    stride_x = tile_w - overlap

    num_tiles_y = math.ceil((H - overlap) / stride_y) if H > tile_h else 1
    num_tiles_x = math.ceil((W - overlap) / stride_x) if W > tile_w else 1
    total_tiles = num_tiles_y * num_tiles_x
    print(f"Tiling full frame [{H}, {W}] into {total_tiles} tiles of size [{tile_h}, {tile_w}]...")

    t0 = time.time()
    tile_idx = 0
    with torch.no_grad():
        for i in range(num_tiles_y):
            y1 = min(i * stride_y, H - tile_h)
            y2 = y1 + tile_h
            for j in range(num_tiles_x):
                x1 = min(j * stride_x, W - tile_w)
                x2 = x1 + tile_w
                tile_idx += 1

                crop = unpacked_4ch[y1:y2, x1:x2, :]
                device = next(model.parameters()).device
                crop_t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().to(device)
                
                # Forward pass
                out_t = model(crop_t)
                out_crop = out_t.detach().cpu().squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()

                output[y1:y2, x1:x2, :] += out_crop * w_tile
                weight[y1:y2, x1:x2, :] += w_tile

                if tile_idx % 10 == 0 or tile_idx == total_tiles:
                    elapsed = time.time() - t0
                    print(f"Processed tile {tile_idx}/{total_tiles} ({elapsed:.1f}s)")

    # Avoid division by zero
    weight = np.maximum(weight, 1e-6)
    output /= weight
    return np.clip(output, 0.0, 1.0)


def main():
    model_dir = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Synthetic/models"
    model_files = sorted(
        glob.glob(os.path.join(model_dir, "net_g_*.pth")),
        key=lambda p: int(os.path.basename(p).split('_')[-1].split('.')[0])
    )
    latest_model_path = model_files[-1]
    iter_num = os.path.basename(latest_model_path).split('_')[-1].split('.')[0]
    print(f"Loading latest model: {latest_model_path} (Iteration {iter_num})")

    # Load full test image
    test_dng = "/home/joy/projects/Restormer/Datasets/test/SDIM1637.DNG"
    linear_raw, bl, wl, pattern = read_dng_linear(test_dng, auto_rotate_horizontal=True)
    print(f"Loaded {test_dng}: RAW mosaic shape={linear_raw.shape}, pattern={pattern}")

    # Unpack to 4 channels [H/2, W/2, 4] -> [3172, 4768, 4]
    unpacked_raw = unpack_bayer_to_4ch(linear_raw, pattern=pattern)
    print(f"Unpacked 4-channel shape: {unpacked_raw.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device: {device}")

    # Setup Restormer model
    model = Restormer(
        inp_channels=4,
        out_channels=4,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="BiasFree",
        dual_pixel_task=False,
        use_checkpoint=False,
        directional_conv=True
    ).to(device)

    state_dict = torch.load(latest_model_path, map_location=device)
    if "params" in state_dict:
        state_dict = state_dict["params"]
    elif "params_ema" in state_dict:
        state_dict = state_dict["params_ema"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Restore entire image using 512x512 overlapping tiles
    restored_4ch = restore_full_image_tiled(model, unpacked_raw, tile_h=512, tile_w=512, overlap=32)

    # Demosaic both full frames to RGB
    print("Demosaicing full input and restored frames to sRGB preview...")
    input_rgb = demosaic_4ch_to_rgb(unpacked_raw)
    restored_rgb = demosaic_4ch_to_rgb(restored_4ch)

    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/84a93c1c-ee2d-43e7-ac9b-84bbbc2c2dc6"
    os.makedirs(artifact_dir, exist_ok=True)

    # Save full-res debanded image
    full_debanded_path = os.path.join(artifact_dir, "sdim1637_full_debanded.png")
    Image.fromarray(restored_rgb).save(full_debanded_path)
    print(f"Saved full debanded image to: {full_debanded_path}")

    # Downscale slightly for the side-by-side comparison canvas so it opens smoothly
    # e.g., 2000px wide per side
    scale = 2000 / input_rgb.shape[1]
    new_w = 2000
    new_h = int(input_rgb.shape[0] * scale)

    im_in_scaled = Image.fromarray(input_rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
    im_out_scaled = Image.fromarray(restored_rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)

    padding = 24
    header_height = 50
    total_w = new_w * 2 + padding * 3
    total_h = new_h + header_height + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(25, 25, 25))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(im_in_scaled, (padding, header_height + padding))
    draw.text((padding + 10, padding + 10), "Full Input RAW (SDIM1637.DNG)", fill=(240, 240, 240))

    canvas.paste(im_out_scaled, (padding * 2 + new_w, header_height + padding))
    draw.text((padding * 2 + new_w + 10, padding + 10), f"Full Debanded (Model @ {iter_num} iters)", fill=(240, 240, 240))

    out_comparison_path = os.path.join(artifact_dir, "sdim1637_full_comparison.png")
    canvas.save(out_comparison_path)
    print(f"Saved full comparison to: {out_comparison_path}")


if __name__ == "__main__":
    main()
