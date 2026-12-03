"""
Script to generate a side-by-side comparison image of Clean, Banded (LQ), and Debanded (Restored)
using the latest trained Restormer checkpoint running on CPU/GPU.
"""

import os
import glob
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch, pack_4ch_to_bayer
from synthetic_banding import BandingConfig, apply_banding_to_raw


def demosaic_4ch_to_rgb(four_ch: np.ndarray) -> np.ndarray:
    """Convert unpacked 4-channel [H, W, 4] (R, Gr, Gb, B) in [0, 1] to an 8-bit RGB image."""
    r = four_ch[..., 0]
    gr = four_ch[..., 1]
    gb = four_ch[..., 2]
    b = four_ch[..., 3]
    g = 0.5 * (gr + gb)

    # Daylight WB approximation: R: 1.8, G: 1.0, B: 1.5
    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    # Gamma 2.2 approximation
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)


def main():
    model_dir = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Synthetic/models"
    model_files = sorted(glob.glob(os.path.join(model_dir, "net_g_*.pth")), key=lambda p: int(os.path.basename(p).split('_')[-1].split('.')[0]))
    latest_model_path = model_files[-1]
    iter_num = os.path.basename(latest_model_path).split('_')[-1].split('.')[0]
    print(f"Using latest model: {latest_model_path} (Iteration {iter_num})")

    # Load clean validation image
    val_dng = "/home/joy/projects/Restormer/Datasets/val/DNG/clean/SDIM0001.DNG"
    linear_raw, black_lvl, white_lvl, pattern = read_dng_linear(val_dng, auto_rotate_horizontal=True)
    print(f"Loaded {val_dng}: shape={linear_raw.shape}, pattern={pattern}")

    # Unpack to 4-channel [H, W, 4]
    unpacked_clean = unpack_bayer_to_4ch(linear_raw, pattern=pattern)
    H, W, _ = unpacked_clean.shape

    # Crop a patch: height 512, width 512 (or [512, 64] scaled/tiled)
    # Let's take a 512x256 patch so it shows good horizontal structure
    patch_h, patch_w = 512, 256
    start_y = (H - patch_h) // 2
    start_x = (W - patch_w) // 2
    clean_crop = unpacked_clean[start_y:start_y+patch_h, start_x:start_x+patch_w]

    # Synthesize realistic rolling shutter banding onto the clean crop
    # Repack to CFA for applying banding accurately
    cfa_crop = pack_4ch_to_bayer(clean_crop, pattern=pattern)
    config = BandingConfig(
        waveform="sine",
        frequency=32.0,  # Mid-frequency sine flicker (~320Hz LED / high-frequency mains)
        amplitude=0.40,
        orientation="horizontal"
    )
    banded_cfa = apply_banding_to_raw(cfa_crop, config=config, black_level=0.0, white_level=1.0, cfa_pattern=pattern)
    banded_crop = unpack_bayer_to_4ch(banded_cfa, pattern=pattern)

    # Setup Restormer model on CPU
    device = torch.device("cpu")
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
    )

    state_dict = torch.load(latest_model_path, map_location="cpu")
    if "params" in state_dict:
        state_dict = state_dict["params"]
    elif "params_ema" in state_dict:
        state_dict = state_dict["params_ema"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Inference in tiles if needed or direct on patch
    # The patch is 512x256, both divisible by 8!
    inp_tensor = torch.from_numpy(banded_crop).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        restored_tensor = model(inp_tensor)
        restored_crop = restored_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()

    # Convert all 3 crops to RGB previews
    clean_rgb = demosaic_4ch_to_rgb(clean_crop)
    banded_rgb = demosaic_4ch_to_rgb(banded_crop)
    restored_rgb = demosaic_4ch_to_rgb(restored_crop)

    # Compose into side-by-side comparison image
    padding = 20
    header_height = 40
    img_h, img_w, _ = clean_rgb.shape
    total_w = img_w * 3 + padding * 4
    total_h = img_h + header_height + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    panels = [
        ("Clean (Ground Truth)", clean_rgb),
        ("Banded Input (LQ)", banded_rgb),
        (f"Debanded (Model @ {iter_num} iters)", restored_rgb)
    ]

    for idx, (title, arr) in enumerate(panels):
        x = padding + idx * (img_w + padding)
        y = header_height + padding
        im = Image.fromarray(arr)
        canvas.paste(im, (x, y))
        draw.text((x + 10, padding + 10), title, fill=(240, 240, 240))

    # Save to artifacts directory
    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/84a93c1c-ee2d-43e7-ac9b-84bbbc2c2dc6"
    os.makedirs(artifact_dir, exist_ok=True)
    out_path = os.path.join(artifact_dir, "debanding_sample_comparison_sine.png")
    canvas.save(out_path)
    print(f"Saved sample comparison to: {out_path}")


if __name__ == "__main__":
    main()
