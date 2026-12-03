"""
Generate side-by-side comparison (Input Banded vs Debanded) for SDIM1637.DNG using latest model.
"""

import os
import glob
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


def main():
    model_dir = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Synthetic/models"
    model_files = sorted(
        glob.glob(os.path.join(model_dir, "net_g_*.pth")),
        key=lambda p: int(os.path.basename(p).split('_')[-1].split('.')[0])
    )
    latest_model_path = model_files[-1]
    iter_num = os.path.basename(latest_model_path).split('_')[-1].split('.')[0]
    print(f"Loading latest model: {latest_model_path} (Iteration {iter_num})")

    # Load test image
    test_dng = "/home/joy/projects/Restormer/Datasets/test/SDIM1637.DNG"
    linear_raw, bl, wl, pattern = read_dng_linear(test_dng, auto_rotate_horizontal=True)
    print(f"Loaded {test_dng}: shape={linear_raw.shape}, pattern={pattern}")

    # Unpack to 4 channels
    unpacked_raw = unpack_bayer_to_4ch(linear_raw, pattern=pattern)
    H, W, _ = unpacked_raw.shape

    # Crop a prominent 1024 x 512 patch from the center of the image
    patch_h, patch_w = 1024, 512
    start_y = (H - patch_h) // 2
    start_x = (W - patch_w) // 2
    input_crop = unpacked_raw[start_y:start_y + patch_h, start_x:start_x + patch_w]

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

    # Inference in vertical slices (512, 512) to execute quickly and cleanly
    inp_tensor = torch.from_numpy(input_crop).permute(2, 0, 1).unsqueeze(0).float()
    
    # Process top and bottom halves: each 512x512
    slice1 = inp_tensor[:, :, :512, :]
    slice2 = inp_tensor[:, :, 512:, :]

    with torch.no_grad():
        out1 = model(slice1)
        out2 = model(slice2)
        restored_tensor = torch.cat([out1, out2], dim=2)
        restored_crop = restored_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()

    # Demosaic crops for display
    banded_rgb = demosaic_4ch_to_rgb(input_crop)
    restored_rgb = demosaic_4ch_to_rgb(restored_crop)

    # Compose side-by-side comparison
    padding = 20
    header_height = 40
    img_h, img_w, _ = banded_rgb.shape
    total_w = img_w * 2 + padding * 3
    total_h = img_h + header_height + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    panels = [
        ("Input RAW (SDIM1637.DNG)", banded_rgb),
        (f"Debanded (Model @ {iter_num} iters)", restored_rgb)
    ]

    for idx, (title, arr) in enumerate(panels):
        x = padding + idx * (img_w + padding)
        y = header_height + padding
        im = Image.fromarray(arr)
        canvas.paste(im, (x, y))
        draw.text((x + 10, padding + 10), title, fill=(240, 240, 240))

    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/84a93c1c-ee2d-43e7-ac9b-84bbbc2c2dc6"
    out_path = os.path.join(artifact_dir, "sdim1637_debanded_comparison.png")
    canvas.save(out_path)
    print(f"Saved SDIM1637 comparison to: {out_path}")


if __name__ == "__main__":
    main()
