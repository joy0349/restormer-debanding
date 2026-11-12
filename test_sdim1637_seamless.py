"""
Seamless full-height vertical strip inference for SDIM1637.DNG.
Keeps 100% of the vertical scanline context intact (H=3176), slicing only along width (X)
with smooth horizontal linear cross-fades to completely eliminate all tiling and horizontal seams.
"""

import os
import glob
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

    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)


def restore_full_image_vertical_strips(
    model: torch.nn.Module,
    unpacked_4ch: np.ndarray,
    strip_w: int = 576,
    overlap: int = 64
) -> np.ndarray:
    """Run inference over full image height (H) slicing only along columns (W) with linear horizontal cross-fading."""
    H_orig, W_orig, C = unpacked_4ch.shape
    device = next(model.parameters()).device

    # Pad H to be divisible by 8 (required by 3 downsampling levels in Restormer)
    pad_h = (8 - (H_orig % 8)) % 8
    if pad_h > 0:
        unpacked_4ch = np.pad(unpacked_4ch, ((0, pad_h), (0, 0), (0, 0)), mode="reflect")
    H, W, _ = unpacked_4ch.shape

    # Overlap and stride must be divisible by 8
    assert strip_w % 8 == 0
    assert overlap % 8 == 0
    stride_w = strip_w - overlap

    num_strips = int(np.ceil((W - overlap) / stride_w)) if W > strip_w else 1
    print(f"Slicing full height {H} x {W} into {num_strips} vertical strips (width={strip_w}, overlap={overlap}) on {device}...")

    output = np.zeros((H, W, C), dtype=np.float32)
    weight = np.zeros((1, W, 1), dtype=np.float32)

    # 1D trapezoidal horizontal weight profile
    # Flat 1.0 in center, linear ramps in overlap margins
    w_strip = np.ones((1, strip_w, 1), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, overlap, endpoint=False).reshape(1, overlap, 1).astype(np.float32)

    t0 = time.time()
    with torch.no_grad():
        for i in range(num_strips):
            x1 = min(i * stride_w, W - strip_w)
            x2 = x1 + strip_w

            # Create strip weight mask
            w_curr = w_strip.copy()
            if x1 > 0:
                w_curr[:, :overlap, :] = ramp
            if x2 < W:
                w_curr[:, -overlap:, :] = 1.0 - ramp

            crop = unpacked_4ch[:, x1:x2, :]
            crop_t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().to(device)

            out_t = model(crop_t)
            out_crop = out_t.detach().cpu().squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()

            output[:, x1:x2, :] += out_crop * w_curr
            weight[:, x1:x2, :] += w_curr

            elapsed = time.time() - t0
            print(f"Processed vertical strip {i + 1}/{num_strips} (x: [{x1}, {x2}], elapsed: {elapsed:.1f}s)")

    weight = np.maximum(weight, 1e-6)
    output /= weight

    # Crop out vertical padding if added
    if pad_h > 0:
        output = output[:H_orig, :, :]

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

    test_dng = "/home/joy/projects/Restormer/Datasets/test/SDIM1637.DNG"
    linear_raw, bl, wl, pattern = read_dng_linear(test_dng, auto_rotate_horizontal=True)
    print(f"Loaded {test_dng}: RAW mosaic shape={linear_raw.shape}, pattern={pattern}")

    unpacked_raw = unpack_bayer_to_4ch(linear_raw, pattern=pattern)
    print(f"Unpacked 4-channel shape: {unpacked_raw.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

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

    # Process using seamless vertical strips (full 3176 height, 128 width per strip, 32 overlap)
    restored_4ch = restore_full_image_vertical_strips(model, unpacked_raw, strip_w=128, overlap=32)

    print("Demosaicing full-frame input and restored arrays to RGB...")
    input_rgb = demosaic_4ch_to_rgb(unpacked_raw)
    restored_rgb = demosaic_4ch_to_rgb(restored_4ch)

    artifact_dir = "/home/joy/.gemini/antigravity-ide/brain/84a93c1c-ee2d-43e7-ac9b-84bbbc2c2dc6"
    os.makedirs(artifact_dir, exist_ok=True)

    # Save full-res debanded image
    full_debanded_path = os.path.join(artifact_dir, "sdim1637_seamless_debanded.png")
    Image.fromarray(restored_rgb).save(full_debanded_path)
    print(f"Saved full debanded image to: {full_debanded_path}")

    # Scale side-by-side comparison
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
    draw.text((padding * 2 + new_w + 10, padding + 10), f"Seamless Debanded (Model @ {iter_num} iters)", fill=(240, 240, 240))

    out_comparison_path = os.path.join(artifact_dir, "sdim1637_seamless_comparison.png")
    canvas.save(out_comparison_path)
    print(f"Saved seamless comparison to: {out_comparison_path}")


if __name__ == "__main__":
    main()
