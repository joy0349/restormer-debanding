import torch
import numpy as np
from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch,
    compute_regional_row_osc_4ch, compute_row_coherence_profile,
    build_global_context_patch, smooth_1d_vertical
)
import synthetic_banding
from synthetic_banding import BandingConfig, apply_banding_to_raw

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# Intercept internal components
grm_outputs = {}
def hook_grm(module, inp, out):
    grm_outputs['mod_feat'] = out[0]
    grm_outputs['row_res'] = out[1]
    grm_outputs['spatial_mask'] = out[2]
model.global_row_modulator.register_forward_hook(hook_grm)

# Load clean base image: SDIM2718 clean
clean_lin, bl, wl, pat = read_dng_linear('Datasets/val/DNG/clean/SDIM2718.DNG', auto_rotate_horizontal=False)
dl_scale = wl - bl
clean_4ch = unpack_bayer_to_4ch(clean_lin, pattern=pat)

# 1. Measure synthetic training configurations
# In dng_dataset.py:
# waveforms: ['sine', 'square', 'smoothed_square']
# freq_range: (8.0, 96.0) cycles per frame height
# amp_range: (0.0, 0.96)
# What is the average synthetic banding amplitude?
# amp is sampled uniformly in [0.0, 0.96] -> mean = 0.48!
# Multiplicative mode: banded = gt * (1 + osc), where osc amplitude is up to 0.96!
# In DL: If gt is wall (mean ~0.03 = ~460 DL), 0.48 * 460 DL = ~220 DL!
# If gt is midtone (mean ~0.2 = ~3000 DL), 0.48 * 3000 DL = ~1440 DL!
print("="*80)
print("TESTING ON SYNTHETIC BANDED INPUTS")
print("="*80)

crop_h, crop_w = 3168, 48
top = 0
left = clean_4ch.shape[1] // 2
clean_crop_bayer = clean_lin[top*2:(top+crop_h)*2, left*2:(left+crop_w)*2]
clean_crop_4ch = clean_4ch[top:top+crop_h, left:left+crop_w]

for amp in [0.05, 0.1, 0.2, 0.48, 0.8]:
    cfg = BandingConfig(
        waveform='sine',
        frequency=24.0,
        amplitude=amp,
        shift=0.0,
        mode='multiplicative',
        preserve_mean=True
    )
    banded_bayer = apply_banding_to_raw(clean_crop_bayer, cfg, black_level=0.0, white_level=1.0, cfa_pattern=pat)
    banded_4ch = unpack_bayer_to_4ch(banded_bayer, pattern=pat)
    
    # Feature extraction (dng_dataset style)
    reg_means = compute_regional_row_osc_4ch(
        banded_bayer, 0, crop_w*2, pattern=pat, region_expand=1, trend_window=1025
    )
    row_osc_slice = reg_means
    coherence_slice = compute_row_coherence_profile(banded_4ch, row_osc_slice, trend_window=65)
    
    inp_9ch = build_global_context_patch(banded_4ch, row_osc_slice, coherence_slice)
    t_inp = torch.from_numpy(inp_9ch).permute(2, 0, 1).unsqueeze(0).float().to(device)
    
    with torch.no_grad():
        out = model(t_inp)
    
    delta = (out - t_inp[:, :4]).cpu().squeeze(0).permute(1, 2, 0).numpy()
    gt_delta = clean_crop_4ch - banded_4ch
    
    row_res = grm_outputs['row_res'].cpu().squeeze(0).permute(1, 2, 0).numpy()
    mask = grm_outputs['spatial_mask'].cpu().squeeze(0).permute(1, 2, 0).numpy()
    
    print(f"\nSynthetic amp={amp}:")
    print(f"  GT delta P2P: {np.ptp(gt_delta):.6f} ({np.ptp(gt_delta)*dl_scale:.1f} DL), Std: {np.std(gt_delta)*dl_scale:.1f} DL")
    print(f"  Predicted delta P2P: {np.ptp(delta):.6f} ({np.ptp(delta)*dl_scale:.1f} DL), Std: {np.std(delta)*dl_scale:.1f} DL")
    print(f"  Delta ratio (pred/GT std): {np.std(delta) / (np.std(gt_delta) + 1e-8):.3f}")
    print(f"  row_res Std: {np.std(row_res)*dl_scale:.1f} DL, mask mean: {mask.mean():.4f}")

