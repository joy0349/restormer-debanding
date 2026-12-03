"""
Seamless full-height vertical strip inference for SDIM1637.DNG using the new Hybrid model.
Produces a 3-way or side-by-side comparison:
1. Input Raw (Banded)
2. Synthetic Model (iter 27,000)
3. Hybrid Model (net_g_latest.pth / iter 16,500)
"""

import os
import glob
import time
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear,
    unpack_bayer_to_4ch,
    smooth_1d_vertical
)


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


def detect_if_bands_are_vertical(unpacked_4ch: np.ndarray) -> bool:
    luma = np.mean(unpacked_4ch, axis=-1, dtype=np.float64)
    row_hp = np.mean(luma, axis=1) - smooth_1d_vertical(np.mean(luma, axis=1)[:, None].astype(np.float32), 65)[:, 0]
    col_hp = np.mean(luma, axis=0) - smooth_1d_vertical(np.mean(luma, axis=0)[:, None].astype(np.float32), 65)[:, 0]
    f_row, f_col = np.abs(np.fft.rfft(row_hp)), np.abs(np.fft.rfft(col_hp))
    p_row = float(np.max(f_row[4:])) if len(f_row) > 4 else 0.0
    p_col = float(np.max(f_col[4:])) if len(f_col) > 4 else 0.0
    print(f"  [Orientation Analysis] Row harmonic: {p_row:.5f} | Col harmonic: {p_col:.5f}")
    return p_col > (p_row * 1.25)


def restore_full_image_untiled(model: torch.nn.Module, unpacked_4ch: np.ndarray, trend_window: int = 129, **kwargs) -> np.ndarray:
    rotated_90 = False
    if detect_if_bands_are_vertical(unpacked_4ch):
        print("  [Auto-Orientation] Rotating 90 deg CCW to align scanlines horizontally...")
        unpacked_4ch = np.ascontiguousarray(np.rot90(unpacked_4ch, k=1))
        rotated_90 = True

    H, W, C = unpacked_4ch.shape
    device = next(model.parameters()).device
    inp_ch = getattr(model, 'inp_channels', 4)

    # 1. Compute full-frame global context smoothly across the whole frame
    if inp_ch == 9:
        t_img = torch.from_numpy(unpacked_4ch).permute(2, 0, 1).unsqueeze(0).float()
        win_x = min(257, W if W % 2 == 1 else W - 1)
        win_y = min(trend_window, H if H % 2 == 1 else H - 1)
        reg_mean = F.avg_pool2d(F.pad(t_img, (win_x // 2, win_x // 2, 0, 0), mode='reflect'), (1, win_x), stride=1)
        reg_trend = F.avg_pool2d(F.pad(reg_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
        reg_osc = reg_mean - reg_trend
        loc_mean = F.avg_pool2d(F.pad(t_img, (16, 16, 0, 0), mode='reflect'), (1, 33), stride=1)
        loc_trend = F.avg_pool2d(F.pad(loc_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
        loc_osc = loc_mean - loc_trend
        prod = F.avg_pool2d(F.pad((loc_osc * reg_osc).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        nl = F.avg_pool2d(F.pad((loc_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        nr = F.avg_pool2d(F.pad((reg_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        coherence = torch.clamp(prod / torch.sqrt(nl * nr + 1e-8), 0.0, 1.0)
        full_inp = torch.cat([t_img, reg_osc, coherence], dim=1).squeeze(0).permute(1, 2, 0).numpy()
    else:
        full_inp = unpacked_4ch

    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        full_inp = np.pad(full_inp, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

    H_pad, W_pad, _ = full_inp.shape
    print(f"Running UNTILED vertical strip inference on [{H}, {W}] (padded: [{H_pad}, {W_pad}]) on {device}...")
    t0 = time.time()

    if H_pad * W_pad <= 2048 * 1024:
        inp_t = torch.from_numpy(full_inp).permute(2, 0, 1).unsqueeze(0).float().to(device)
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                out_t = model(inp_t)
        output = out_t.float().detach().cpu().squeeze(0).permute(1, 2, 0).numpy()[:H, :W, :]
    else:
        # Full-height vertical strips: no vertical seams or boundary annihilation!
        strip_w = 768
        overlap_w = 128
        stride_w = strip_w - overlap_w

        output = np.zeros((H_pad, W_pad, 4), dtype=np.float32)
        weight = np.zeros((H_pad, W_pad, 1), dtype=np.float32)

        x_coords = []
        x = 0
        while x < W_pad:
            x1 = min(x, W_pad - strip_w)
            x_coords.append(x1)
            if x1 + strip_w >= W_pad:
                break
            x += stride_w
        x_coords = sorted(list(set(x_coords)))

        wx = np.ones(strip_w, dtype=np.float32)
        wx[:overlap_w] = np.linspace(0.0, 1.0, overlap_w, dtype=np.float32)
        wx[-overlap_w:] = np.linspace(1.0, 0.0, overlap_w, dtype=np.float32)
        w_strip = wx[None, :, None]

        for s_idx, x1 in enumerate(x_coords):
            x2 = x1 + strip_w
            strip_inp = full_inp[:, x1:x2, :]
            inp_t = torch.from_numpy(strip_inp).permute(2, 0, 1).unsqueeze(0).float().to(device)

            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    out_t = model(inp_t)

            out_np = out_t.float().detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
            del inp_t, out_t
            torch.cuda.empty_cache()

            cur_w = w_strip.copy()
            if x1 == 0:
                cur_w[:, :overlap_w, :] = 1.0
            if x2 >= W_pad:
                cur_w[:, -overlap_w:, :] = 1.0

            output[:, x1:x2, :] += out_np * cur_w
            weight[:, x1:x2, :] += cur_w
            print(f"  Processed vertical strip {s_idx+1}/{len(x_coords)} (cols [{x1}:{x2}]) in {time.time() - t0:.1f}s")

        weight = np.maximum(weight, 1e-6)
        output = (output / weight)[:H, :W, :]

    if rotated_90:
        output = np.ascontiguousarray(np.rot90(output, k=-1))
    print(f"Untiled full-frame inference completed in {time.time() - t0:.2f}s.")
    return np.clip(output, 0.0, 1.0)


restore_full_image_tiled = restore_full_image_untiled
restore_full_image_vertical_strips = restore_full_image_untiled


def load_restormer(model_path: str, device: torch.device) -> Restormer:
    state_dict = torch.load(model_path, map_location=device)
    if "params_ema" in state_dict:
        print(f"  Loading EMA weights ('params_ema') from {os.path.basename(model_path)}")
        state_dict = state_dict["params_ema"]
    elif "params" in state_dict:
        state_dict = state_dict["params"]

    inp_ch = state_dict["patch_embed.proj.weight"].shape[1]
    has_global_mod = any("global_row_modulator" in k for k in state_dict.keys())

    model = Restormer(
        inp_channels=inp_ch,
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
        directional_conv=True,
        use_global_context=has_global_mod,
        preserve_exposure=True
    ).to(device)

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device: {device}")

    # Paths
    models_40h = sorted(
        [p for p in glob.glob("/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Scratch_40H/models/net_g_*.pth") if os.path.basename(p).split('_')[-1].split('.')[0].isdigit()],
        key=lambda p: int(os.path.basename(p).split('_')[-1].split('.')[0])
    )
    if models_40h:
        hybrid_model_path = models_40h[-1]
    else:
        hybrid_model_path = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Hybrid_11H/models/net_g_latest.pth"
    synth_model_path = "/home/joy/projects/Restormer/experiments/Debanding_Restormer_RAW_Synthetic/models/net_g_27000.pth"
    test_dng = "/home/joy/projects/Restormer/Datasets/test/SDIM1637.DNG"

    artifact_dir = "/home/joy/.gemini/antigravity/brain/69f4f4b6-947b-450c-b721-860585994537"
    os.makedirs(artifact_dir, exist_ok=True)

    # 1. Load RAW DNG
    linear_raw, bl, wl, pattern = read_dng_linear(test_dng, auto_rotate_horizontal=True)
    print(f"Loaded {test_dng}: RAW mosaic shape={linear_raw.shape}, pattern={pattern}")
    unpacked_raw = unpack_bayer_to_4ch(linear_raw, pattern=pattern)

    # 2. Run Hybrid Model
    print(f"\n--- Running Hybrid Model ({hybrid_model_path}) ---")
    model_hybrid = load_restormer(hybrid_model_path, device)
    restored_hybrid_4ch = restore_full_image_tiled(model_hybrid, unpacked_raw, tile_h=512, tile_w=64, overlap=64)
    del model_hybrid
    torch.cuda.empty_cache()

    # 3. Run Prior Synthetic Model (for direct A/B comparison)
    print(f"\n--- Running Pure Synthetic Model ({synth_model_path}) ---")
    model_synth = load_restormer(synth_model_path, device)
    restored_synth_4ch = restore_full_image_tiled(model_synth, unpacked_raw, tile_h=512, tile_w=64, overlap=64)
    del model_synth
    torch.cuda.empty_cache()

    # 4. Demosaic to RGB
    print("\nDemosaicing to RGB...")
    input_rgb = demosaic_4ch_to_rgb(unpacked_raw)
    hybrid_rgb = demosaic_4ch_to_rgb(restored_4ch := restored_hybrid_4ch)
    synth_rgb = demosaic_4ch_to_rgb(restored_synth_4ch)

    # Save full-res debanded
    full_hybrid_path = os.path.join(artifact_dir, "sdim1637_hybrid_debanded.png")
    Image.fromarray(hybrid_rgb).save(full_hybrid_path)
    print(f"Saved full hybrid debanded image to: {full_hybrid_path}")

    # 5. Create 3-Way Comparison (Input vs Synthetic Pretrained vs Hybrid Fine-Tuned)
    print("Building side-by-side comparison image...")
    target_w = 1400
    scale = target_w / input_rgb.shape[1]
    target_h = int(input_rgb.shape[0] * scale)

    im_in = Image.fromarray(input_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
    im_synth = Image.fromarray(synth_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)
    im_hybrid = Image.fromarray(hybrid_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS)

    padding = 20
    header_height = 60
    total_w = target_w * 3 + padding * 4
    total_h = target_h + header_height + padding * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    # Paste panels
    x0 = padding
    canvas.paste(im_in, (x0, header_height + padding))
    draw.text((x0 + 10, padding + 15), "1. Input RAW (SDIM1637.DNG - Banded)", fill=(240, 240, 240))

    x1 = padding * 2 + target_w
    canvas.paste(im_synth, (x1, header_height + padding))
    draw.text((x1 + 10, padding + 15), "2. Prior Synthetic Model (Iter 27k)", fill=(240, 240, 240))

    x2 = padding * 3 + target_w * 2
    canvas.paste(im_hybrid, (x2, header_height + padding))
    model_label = f"3. Restormer ({os.path.basename(hybrid_model_path)})"
    draw.text((x2 + 10, padding + 15), model_label, fill=(100, 255, 160))

    comparison_path = os.path.join(artifact_dir, "sdim1637_hybrid_vs_synthetic_comparison.png")
    canvas.save(comparison_path)
    print(f"Saved 3-way comparison to: {comparison_path}")

    # Also generate a zoomed crop comparison of a challenging flat region (e.g. wall/sky)
    H, W, _ = input_rgb.shape
    # Crop central region (high visibility of banding and exposure)
    cy, cx = H // 2, W // 2
    crop_size = 600
    y1, y2 = max(0, cy - crop_size // 2), min(H, cy + crop_size // 2)
    x1_c, x2_c = max(0, cx - crop_size // 2), min(W, cx + crop_size // 2)

    crop_in = Image.fromarray(input_rgb[y1:y2, x1_c:x2_c])
    crop_synth = Image.fromarray(synth_rgb[y1:y2, x1_c:x2_c])
    crop_hybrid = Image.fromarray(hybrid_rgb[y1:y2, x1_c:x2_c])

    cw = crop_in.width
    ch = crop_in.height
    zoom_canvas = Image.new("RGB", (cw * 3 + padding * 4, ch + header_height + padding * 2), color=(20, 20, 24))
    zdraw = ImageDraw.Draw(zoom_canvas)

    zx0 = padding
    zoom_canvas.paste(crop_in, (zx0, header_height + padding))
    zdraw.text((zx0 + 10, padding + 15), "Input RAW (Zoomed)", fill=(240, 240, 240))

    zx1 = padding * 2 + cw
    zoom_canvas.paste(crop_synth, (zx1, header_height + padding))
    zdraw.text((zx1 + 10, padding + 15), "Synthetic Pretrained (Zoomed)", fill=(240, 240, 240))

    zx2 = padding * 3 + cw * 2
    zoom_canvas.paste(crop_hybrid, (zx2, header_height + padding))
    zdraw.text((zx2 + 10, padding + 15), "NEW Hybrid Model (Zoomed)", fill=(100, 255, 160))

    zoom_path = os.path.join(artifact_dir, "sdim1637_hybrid_crop_comparison.png")
    zoom_canvas.save(zoom_path)
    print(f"Saved zoomed crop comparison to: {zoom_path}")


if __name__ == "__main__":
    main()
