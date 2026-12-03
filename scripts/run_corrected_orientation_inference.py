import os
import sys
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

def restore_aligned_strips(model: torch.nn.Module, unpacked_4ch: np.ndarray, trend_window: int = 129) -> np.ndarray:
    H, W, C = unpacked_4ch.shape
    device = next(model.parameters()).device

    print(f"  [Global Context] Frame [{H}, {W}]...")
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

    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        full_inp = np.pad(full_inp, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

    H_pad, W_pad, _ = full_inp.shape
    strip_w = 256
    overlap_w = 48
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

    t0 = time.time()
    for s_idx, x1 in enumerate(x_coords):
        x2 = x1 + strip_w
        strip_inp = full_inp[:, x1:x2, :]
        inp_t = torch.from_numpy(strip_inp).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                out_t = model(inp_t)

        out_np = out_t.float().detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
        del inp_t, out_t

        cur_w = w_strip.copy()
        if x1 == 0:
            cur_w[:, :overlap_w, :] = 1.0
        if x2 >= W_pad:
            cur_w[:, -overlap_w:, :] = 1.0

        output[:, x1:x2, :] += out_np * cur_w
        weight[:, x1:x2, :] += cur_w

    weight = np.maximum(weight, 1e-6)
    output = (output / weight)[:H, :W, :]
    print(f"  Stripped pass complete in {time.time() - t0:.2f}s.")
    return np.clip(output, 0.0, 1.0)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {device}")

    stage2_ckpt = "experiments/Debanding_Restormer_RAW_Stage2_Paired/models/net_g_latest.pth"
    stage1_ckpt = "experiments/Debanding_Restormer_RAW_Scratch_40H/models/net_g_latest.pth"
    test_dng = "Datasets/test/SDIM1637.DNG"
    out_dir = "/home/joy/.gemini/antigravity/brain/91bda0c5-07d4-491a-8f86-852423d05cd8"

    # 1. Load linear RAW without artificial rotation
    linear_raw, bl, wl, pattern = read_dng_linear(test_dng, auto_rotate_horizontal=False)
    unpacked_raw = unpack_bayer_to_4ch(linear_raw, pattern=pattern) # shape (3172, 4768, 4)
    print(f"Loaded {test_dng}: unpacked shape={unpacked_raw.shape}, pattern={pattern}")

    # Build model loader
    def load_m(path):
        d = torch.load(path, map_location=device)
        w = d.get('params_ema', d.get('params', d))
        m = Restormer(
            inp_channels=9, out_channels=4, dim=48,
            num_blocks=[4, 6, 6, 8], num_refinement_blocks=4, heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree',
            dual_pixel_task=False, use_checkpoint=True, directional_conv=True,
            use_global_context=True, preserve_exposure=True
        ).to(device)
        m.load_state_dict(w, strict=True)
        m.eval()
        return m

    # 2. Test orientation A: As-is (bands horizontal relative to (3172, 4768))
    # 3. Test orientation B: Rotated 90 deg CCW (bands horizontal relative to (4768, 3172))
    print("\n--- Testing Model with Physical Alignment ---")
    model_s2 = load_m(stage2_ckpt)
    
    # Run Orientation A (H=3172, W=4768)
    print("Pass 1: Native CFA Orientation...")
    deb_A = restore_aligned_strips(model_s2, unpacked_raw)
    
    # Run Orientation B (Rotated 90 deg so perpendicular spatial dimension is filtered)
    print("Pass 2: 90-degree Rotated CFA Orientation...")
    unp_rot = np.ascontiguousarray(np.rot90(unpacked_raw, k=1)) # shape (4768, 3172, 4)
    deb_B_rot = restore_aligned_strips(model_s2, unp_rot)
    deb_B = np.ascontiguousarray(np.rot90(deb_B_rot, k=-1)) # rotate back to (3172, 4768, 4)
    
    del model_s2
    torch.cuda.empty_cache()

    # Load Stage 1 for comparison
    print("\n--- Testing Stage 1 Model (Pretrained 40H on Synthetic Waves) ---")
    model_s1 = load_m(stage1_ckpt)
    deb_s1 = restore_aligned_strips(model_s1, unpacked_raw)
    del model_s1
    torch.cuda.empty_cache()

    # Convert to RGB
    rgb_in = demosaic_4ch_to_rgb(unpacked_raw)
    rgb_A = demosaic_4ch_to_rgb(deb_A)
    rgb_B = demosaic_4ch_to_rgb(deb_B)
    rgb_s1 = demosaic_4ch_to_rgb(deb_s1)

    # Calculate residual high-pass line variance in the wall region
    for name, img in [('Input RAW', rgb_in), ('Stage 2 (Native)', rgb_A), ('Stage 2 (Rotated 90)', rgb_B), ('Stage 1 (40H)', rgb_s1)]:
        p_row = img[200:1000, 1000:3000, 1].mean(axis=1).astype(np.float32)
        hp_row = p_row - np.convolve(p_row, np.ones(31)/31, mode='same')
        p_col = img[200:1000, 1000:3000, 1].mean(axis=0).astype(np.float32)
        hp_col = p_col - np.convolve(p_col, np.ones(31)/31, mode='same')
        print(f"[{name}] Wall Horizontal Ripple Var: {np.var(hp_row[15:-15]):.4f} | Vertical Ripple Var: {np.var(hp_col[15:-15]):.4f}")

    # Build 4-way visual comparison in the most banded region
    cy, cx, size = 2000, 1400, 900
    c_in = Image.fromarray(rgb_in[cy:cy+size, cx:cx+size])
    c_A = Image.fromarray(rgb_A[cy:cy+size, cx:cx+size])
    c_B = Image.fromarray(rgb_B[cy:cy+size, cx:cx+size])
    c_s1 = Image.fromarray(rgb_s1[cy:cy+size, cx:cx+size])

    pad = 20
    header_h = 70
    comp_w = size * 2 + pad * 3
    comp_h = size * 2 + header_h * 2 + pad * 4

    canvas = Image.new("RGB", (comp_w, comp_h), (20, 20, 22))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    # Top-Left: Input
    canvas.paste(c_in, (pad, header_h + pad))
    draw.text((pad + 10, 16), "1. INPUT: Original Banded RAW", fill=(245, 100, 100), font=font_title)
    draw.text((pad + 10, 44), "Sigma fp L @ High Shutter Speed", fill=(180, 180, 180), font=font_sub)

    # Top-Right: Stage 2 Native
    canvas.paste(c_A, (pad * 2 + size, header_h + pad))
    draw.text((pad * 2 + size + 10, 16), "2. STAGE 2: Calibrated Model (Native Pass)", fill=(100, 230, 140), font=font_title)
    draw.text((pad * 2 + size + 10, 44), "Filtered along horizontal scanlines", fill=(180, 180, 180), font=font_sub)

    # Bottom-Left: Stage 2 Rotated
    y2_header = header_h + pad + size + pad
    canvas.paste(c_B, (pad, y2_header + header_h))
    draw.text((pad + 10, y2_header + 16), "3. STAGE 2: 90° Rotated Scanline Pass", fill=(140, 200, 255), font=font_title)
    draw.text((pad + 10, y2_header + 44), "Filtered along physical perpendicular axis", fill=(180, 180, 180), font=font_sub)

    # Bottom-Right: Stage 1
    canvas.paste(c_s1, (pad * 2 + size, y2_header + header_h))
    draw.text((pad * 2 + size + 10, y2_header + 16), "4. STAGE 1: Pure Synthetic Pretrained Model", fill=(255, 215, 100), font=font_title)
    draw.text((pad * 2 + size + 10, y2_header + 44), "40-Hour Scratch Run Weights", fill=(180, 180, 180), font=font_sub)

    comp_path = os.path.join(out_dir, "sdim1637_4way_orientation_comparison.png")
    canvas.save(comp_path, quality=95)
    print(f"\nSaved 4-way comparison composite to: {comp_path}")

if __name__ == '__main__':
    main()
