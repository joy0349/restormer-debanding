import torch
import torch.nn.functional as F
import numpy as np
from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch,
    compute_regional_row_osc_4ch, compute_row_coherence_profile,
    build_global_context_patch, smooth_1d_vertical
)
import boosted_debanding_pipeline as bdp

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

# Let's inspect what happens during boosted_debanding_pipeline.py!
# In boosted_debanding_pipeline.py:
# Step 1: Physical Wave Neutralization (if use_hybrid_wave=True):
#   unp_stage1 = unp_input / (1.0 + mu_1d)
# Step 2: run_boosted_restormer_inference(model, unp_stage1)
# Let's run both with use_hybrid_wave=True and False!

for dng_path in ['Datasets/test/SDIM1637.DNG', 'Datasets/val/DNG/banded/SDIM2718.DNG']:
    lin, bl, wl, pat = read_dng_linear(dng_path, auto_rotate_horizontal=False)
    dl_scale = wl - bl
    unp = unpack_bayer_to_4ch(lin, pattern=pat) # (H, W, 4)
    H, W, C = unp.shape
    
    print("="*80)
    print(f"Testing on {dng_path}")
    print("="*80)
    
    # Let's test on two specific regions:
    # 1. Full height strip (H, 64)
    # 2. Wall crop (512, 512)
    for test_mode in ['raw_input', 'after_hybrid_wave']:
        if test_mode == 'raw_input':
            unp_in = unp.copy()
        else:
            mu_1d, ped_1d, trend = bdp.estimate_physical_1d_flicker_wave(unp, trend_window=1025, method='robust')
            gain = np.maximum(1.0 + mu_1d[:, None, :], 0.15)
            unp_in = np.clip(unp / gain, 0.0, 1.0)
            print(f"Hybrid wave mu_1d range: [{mu_1d.min():.5f}, {mu_1d.max():.5f}] P2P: {np.ptp(mu_1d):.5f}")

        # Let's run both BDP full-frame feature extraction and dng_dataset feature extraction
        # Method BDP:
        t_full = torch.from_numpy(unp_in).permute(2, 0, 1).unsqueeze(0).float()
        grad_x = torch.abs(t_full[:, :, :, 1:] - t_full[:, :, :, :-1])
        grad_x = F.pad(grad_x, (1, 0, 0, 0), mode='replicate')
        valid = (t_full < 0.70) & (t_full > 1e-4) & (grad_x < 0.05)
        t_masked = torch.where(valid, t_full, torch.tensor(0.0, dtype=t_full.dtype))
        counts = valid.sum(dim=-1, keepdim=True).clamp(min=1)
        robust_row = t_masked.sum(dim=-1, keepdim=True) / counts
        win_y = min(1025, H if H % 2 == 1 else H - 1)
        row_pad = F.pad(robust_row, (0, 0, win_y // 2, win_y // 2), mode='reflect')
        robust_trend = F.avg_pool2d(row_pad, (win_y, 1), stride=1)
        reg_osc_1d = robust_row - robust_trend
        reg_osc_full = reg_osc_1d.expand(-1, -1, -1, W)
        
        loc_mean = F.avg_pool2d(F.pad(t_full, (16, 16, 0, 0), mode='reflect'), (1, 33), stride=1)
        loc_trend = F.avg_pool2d(F.pad(loc_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
        loc_osc = loc_mean - loc_trend
        prod = F.avg_pool2d(F.pad((loc_osc * reg_osc_full).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        nl = F.avg_pool2d(F.pad((loc_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        nr = F.avg_pool2d(F.pad((reg_osc_full**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
        raw_corr = prod / torch.sqrt(nl * nr + 1e-8)
        coherence_full = torch.clamp(raw_corr * 1.5, 0.0, 1.0)
        
        full_inp_bdp = torch.cat([t_full, reg_osc_full, coherence_full], dim=1)
        
        # Test on a strip of width 64 (center column)
        crop_h = 3168
        crop_w = 64
        top = 0
        left = W // 2
        crop_inp = full_inp_bdp[:, :, top:top+crop_h, left:left+crop_w].to(device)
        
        with torch.no_grad():
            out_bdp = model(crop_inp)
            
        base_crop = crop_inp[:, :4, :, :]
        delta_bdp = (out_bdp - base_crop).cpu().squeeze(0).permute(1, 2, 0).numpy()
        
        print(f"\n[{test_mode}] BDP pipeline on strip [{crop_h}, {crop_w}]:")
        print(f"  reg_osc range: [{reg_osc_1d.min().item():.6f}, {reg_osc_1d.max().item():.6f}] DL: [{reg_osc_1d.min().item()*dl_scale:.2f}, {reg_osc_1d.max().item()*dl_scale:.2f}]")
        coh_crop = coherence_full[:, :, top:top+crop_h, left:left+crop_w]
        print(f"  coherence mean: {coh_crop.mean().item():.4f}, range: [{coh_crop.min().item():.4f}, {coh_crop.max().item():.4f}]")
        print(f"  delta min: {delta_bdp.min():.6f} ({delta_bdp.min()*dl_scale:.3f} DL)")
        print(f"  delta max: {delta_bdp.max():.6f} ({delta_bdp.max()*dl_scale:.3f} DL)")
        print(f"  delta std: {delta_bdp.std():.6f} ({delta_bdp.std()*dl_scale:.3f} DL)")
        print(f"  delta P2P: {np.ptp(delta_bdp):.6f} ({np.ptp(delta_bdp)*dl_scale:.3f} DL)")
        print(f"  delta mean: {delta_bdp.mean():.8f} ({delta_bdp.mean()*dl_scale:.4f} DL)")

        # Now test on a uniform wall patch!
        # Wall patch for SDIM1637 is around (2048, 1024), for SDIM2718 around (2560, 2560)
        wy = 2048 if '1637' in dng_path else 2560
        wx = 1024 if '1637' in dng_path else 2560
        wall_inp = full_inp_bdp[:, :, wy:wy+512, wx:wx+64].to(device)
        with torch.no_grad():
            out_wall = model(wall_inp)
        delta_wall = (out_wall - wall_inp[:, :4, :, :]).cpu().squeeze(0).permute(1, 2, 0).numpy()
        wall_reg_osc = reg_osc_full[:, :, wy:wy+512, wx:wx+64]
        wall_coh = coherence_full[:, :, wy:wy+512, wx:wx+64]
        print(f"  Wall patch at ({wy}, {wx}):")
        print(f"    wall reg_osc range: [{wall_reg_osc.min().item():.6f}, {wall_reg_osc.max().item():.6f}] DL: [{wall_reg_osc.min().item()*dl_scale:.2f}, {wall_reg_osc.max().item()*dl_scale:.2f}]")
        print(f"    wall coherence mean: {wall_coh.mean().item():.4f}, range: [{wall_coh.min().item():.4f}, {wall_coh.max().item():.4f}]")
        print(f"    wall delta min: {delta_wall.min():.6f} ({delta_wall.min()*dl_scale:.3f} DL)")
        print(f"    wall delta max: {delta_wall.max():.6f} ({delta_wall.max()*dl_scale:.3f} DL)")
        print(f"    wall delta std: {delta_wall.std():.6f} ({delta_wall.std()*dl_scale:.3f} DL)")
        print(f"    wall delta P2P: {np.ptp(delta_wall):.6f} ({np.ptp(delta_wall)*dl_scale:.3f} DL)")
        
        # Also average across columns of delta_wall to see the row-by-row oscillation amplitude!
        row_delta_wall = np.mean(delta_wall, axis=1) # (512, 4)
        print(f"    wall row-averaged delta P2P: {np.ptp(row_delta_wall, axis=0)} DL: {np.ptp(row_delta_wall, axis=0)*dl_scale}")
        print(f"    wall row-averaged delta Std: {np.std(row_delta_wall, axis=0)} DL: {np.std(row_delta_wall, axis=0)*dl_scale}")

