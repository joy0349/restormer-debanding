import torch
import torch.nn.functional as F
import numpy as np
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch,
    compute_regional_row_osc_4ch, compute_row_coherence_profile,
    smooth_1d_vertical
)
import boosted_debanding_pipeline as bdp

# Compare channels for SDIM1637 and SDIM2718
for path in ['Datasets/test/SDIM1637.DNG', 'Datasets/val/DNG/banded/SDIM2718.DNG']:
    print("="*80)
    print(f"Comparing feature channels for {path}")
    print("="*80)
    lin, bl, wl, pat = read_dng_linear(path, auto_rotate_horizontal=False)
    unp = unpack_bayer_to_4ch(lin, pattern=pat) # (H, W, 4)
    H, W, C = unp.shape
    dl_scale = wl - bl
    
    # Take center strip of width 64 (unpacked), 128 (Bayer)
    strip_w = 64
    x_center = W // 2
    x1_unp = x_center - strip_w // 2
    x2_unp = x1_unp + strip_w
    x1_bayer = x1_unp * 2
    crop_w_bayer = strip_w * 2
    
    crop_unp = unp[:, x1_unp:x2_unp, :]
    
    # 1. Training (dng_dataset.py) features
    # During training (Stage 4 config: trend_window = 1025, gt_size = [3168, 48]):
    # Regional strip: region_expand = 8 -> reg_w = min(W*2, max(crop_w_bayer * 8, 256)) = 1024 Bayer cols
    # reg_means = compute_bayer_row_means_4ch(regional_strip, trim_ratio=0.15)
    # reg_trend = smooth_1d_vertical(reg_means, window=1025)
    # reg_osc = reg_means - reg_trend
    reg_osc_train = compute_regional_row_osc_4ch(
        lin, x1_bayer, crop_w_bayer, pattern=pat, region_expand=8, trend_window=1025, trim_ratio=0.15
    ) # (H, 4)
    coh_train = compute_row_coherence_profile(crop_unp, reg_osc_train, trend_window=65) # (H, 1)
    
    # 2. Inference (boosted_debanding_pipeline.py) features
    t_full = torch.from_numpy(unp).permute(2, 0, 1).unsqueeze(0).float()
    grad_x = torch.abs(t_full[:, :, :, 1:] - t_full[:, :, :, :-1])
    grad_x = F.pad(grad_x, (1, 0, 0, 0), mode='replicate')
    valid = (t_full < 0.70) & (t_full > 1e-4) & (grad_x < 0.05)
    t_masked = torch.where(valid, t_full, torch.tensor(0.0, dtype=t_full.dtype))
    counts = valid.sum(dim=-1, keepdim=True).clamp(min=1)
    robust_row = t_masked.sum(dim=-1, keepdim=True) / counts
    win_y = min(1025, H if H % 2 == 1 else H - 1)
    row_pad = F.pad(robust_row, (0, 0, win_y // 2, win_y // 2), mode='reflect')
    robust_trend = F.avg_pool2d(row_pad, (win_y, 1), stride=1)
    reg_osc_infer_1d = (robust_row - robust_trend).squeeze(0).squeeze(-1).permute(1, 0).numpy() # (H, 4)
    
    loc_mean = F.avg_pool2d(F.pad(t_full, (16, 16, 0, 0), mode='reflect'), (1, 33), stride=1)
    loc_trend = F.avg_pool2d(F.pad(loc_mean, (0, 0, win_y // 2, win_y // 2), mode='reflect'), (win_y, 1), stride=1)
    loc_osc = loc_mean - loc_trend
    reg_osc_full = (robust_row - robust_trend).expand(-1, -1, -1, W)
    prod = F.avg_pool2d(F.pad((loc_osc * reg_osc_full).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    nl = F.avg_pool2d(F.pad((loc_osc**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    nr = F.avg_pool2d(F.pad((reg_osc_full**2).mean(dim=1, keepdim=True), (0, 0, 8, 8), mode='reflect'), (17, 1), stride=1)
    raw_corr = prod / torch.sqrt(nl * nr + 1e-8)
    coh_infer_full = torch.clamp(raw_corr * 1.5, 0.0, 1.0)
    coh_infer_strip = coh_infer_full[:, :, :, x1_unp:x2_unp].mean(dim=-1).squeeze(0).squeeze(0).numpy() # (H,)
    
    print(f"\n[Channel 4-7: reg_osc]")
    print(f"  Training (dng_dataset) P2P: {np.ptp(reg_osc_train, axis=0)} DL: {np.ptp(reg_osc_train, axis=0)*dl_scale}")
    print(f"  Training (dng_dataset) Std: {np.std(reg_osc_train, axis=0)} DL: {np.std(reg_osc_train, axis=0)*dl_scale}")
    print(f"  Inference (BDP)        P2P: {np.ptp(reg_osc_infer_1d, axis=0)} DL: {np.ptp(reg_osc_infer_1d, axis=0)*dl_scale}")
    print(f"  Inference (BDP)        Std: {np.std(reg_osc_infer_1d, axis=0)} DL: {np.std(reg_osc_infer_1d, axis=0)*dl_scale}")
    ratio_osc = np.std(reg_osc_infer_1d, axis=0) / (np.std(reg_osc_train, axis=0) + 1e-8)
    print(f"  Ratio (Inference / Training std): {ratio_osc}")

    print(f"\n[Channel 8: coherence]")
    print(f"  Training (dng_dataset) mean: {coh_train.mean():.4f}, range: [{coh_train.min():.4f}, {coh_train.max():.4f}]")
    print(f"  Inference (BDP)        mean: {coh_infer_strip.mean():.4f}, range: [{coh_infer_strip.min():.4f}, {coh_infer_strip.max():.4f}]")
    
    # Correlation between the two reg_osc profiles
    for c in range(4):
        corr = np.corrcoef(reg_osc_train[:, c], reg_osc_infer_1d[:, c])[0, 1]
        print(f"  Channel {c} correlation between train & infer reg_osc: {corr:.4f}")

