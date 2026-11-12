import os
import torch
import torch.nn.functional as F
import numpy as np
import tifffile
from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch,
    compute_regional_row_osc_4ch, compute_row_coherence_profile,
    build_global_context_patch, smooth_1d_vertical
)
import synthetic_banding
from synthetic_banding import BandingConfig, apply_banding_to_raw

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load Model
ckpt_path = 'experiments/Debanding_Restormer_RAW_Stage4_Refinement/models/net_g_latest.pth'
ckpt = torch.load(ckpt_path, map_location=device)
weights = ckpt.get('params_ema', ckpt.get('params', ckpt))

model = Restormer(
    inp_channels=9, out_channels=4, dim=48,
    num_blocks=[4, 6, 6, 8], num_refinement_blocks=4, heads=[1, 2, 4, 8],
    ffn_expansion_factor=2.66, bias=False, LayerNorm_type='BiasFree',
    dual_pixel_task=False, use_checkpoint=False, directional_conv=True,
    use_global_context=True, preserve_exposure=True
).to(device)
model.load_state_dict(weights, strict=True)
model.eval()

# Hook into model to inspect internal activations:
# specifically: row_res, spatial_mask, output conv delta
activations = {}
def hook_grm(module, input, output):
    # output of global_row_modulator: mod_feat, row_res_2d, spatial_mask
    activations['mod_feat'] = output[0]
    activations['row_res_2d'] = output[1]
    activations['spatial_mask'] = output[2]

model.global_row_modulator.register_forward_hook(hook_grm)

# 2. Analyze real test captures: SDIM1637 and SDIM2718
DL_SCALE = 15359.0 # (16383 - 1024)

print("="*80)
print("SECTION 1: Real Banding Analysis on SDIM1637 and SDIM2718")
print("="*80)

for dng_path in ['Datasets/test/SDIM1637.DNG', 'Datasets/val/DNG/banded/SDIM2718.DNG']:
    lin, bl, wl, pat = read_dng_linear(dng_path, auto_rotate_horizontal=False)
    dl_scale = wl - bl
    unp = unpack_bayer_to_4ch(lin, pattern=pat) # (H, W, 4)
    H, W, C = unp.shape
    print(f"\nImage: {dng_path}")
    print(f"Shape unpacked: ({H}, {W}, {C}), BL: {bl}, WL: {wl}, Range: [{unp.min():.5f}, {unp.max():.5f}]")
    
    # Let's inspect row oscillation across the image
    # Compute row mean across full image and across wall/smooth regions
    row_mean = np.mean(unp, axis=1) # (H, 4)
    trend_1025 = smooth_1d_vertical(row_mean, window=1025)
    osc_1025 = row_mean - trend_1025
    
    # Peak-to-peak and std in [0, 1] and DL
    p2p_norm = np.ptp(osc_1025, axis=0)
    std_norm = np.std(osc_1025, axis=0)
    print(f"Full-width row oscillation (window=1025):")
    print(f"  P2P [0, 1]: {p2p_norm} (mean: {p2p_norm.mean():.6f})")
    print(f"  P2P in DL : {p2p_norm * dl_scale} (mean: {p2p_norm.mean() * dl_scale:.2f} DL)")
    print(f"  Std [0, 1]: {std_norm} (mean: {std_norm.mean():.6f})")
    print(f"  Std in DL : {std_norm * dl_scale} (mean: {std_norm.mean() * dl_scale:.2f} DL)")

    # Find a flat wall / uniform patch
    # Slide a window of 512x64 or 512x512 to find min local variance (wall region)
    best_var = 1e9
    best_y, best_x = 0, 0
    step_y, step_x = 256, 512
    for y in range(0, H - 512, step_y):
        for x in range(0, W - 512, step_x):
            patch = unp[y:y+512, x:x+512]
            v = np.var(patch)
            m = np.mean(patch)
            # Look for flat wall region (mean between 0.02 and 0.5)
            if 0.02 < m < 0.5 and v < best_var:
                best_var = v
                best_y, best_x = y, x
                
    wall_patch = unp[best_y:best_y+512, best_x:best_x+512]
    wall_row_mean = np.mean(wall_patch, axis=1)
    wall_trend = smooth_1d_vertical(wall_row_mean, window=129)
    wall_osc = wall_row_mean - wall_trend
    wall_p2p = np.ptp(wall_osc, axis=0)
    print(f"Flat wall patch at ({best_y}, {best_x}), mean={np.mean(wall_patch):.4f} ({np.mean(wall_patch)*dl_scale:.1f} DL):")
    print(f"  Wall P2P [0, 1]: {wall_p2p} (mean: {wall_p2p.mean():.6f})")
    print(f"  Wall P2P in DL : {wall_p2p * dl_scale} (mean: {wall_p2p.mean() * dl_scale:.2f} DL)")

