import torch
import numpy as np
from basicsr.models.archs.restormer_arch import Restormer
from basicsr.data.dng_dataset import read_dng_linear, unpack_bayer_to_4ch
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

for dng_path in ['Datasets/test/SDIM1637.DNG', 'Datasets/val/DNG/banded/SDIM2718.DNG']:
    lin, bl, wl, pat = read_dng_linear(dng_path, auto_rotate_horizontal=False)
    dl_scale = wl - bl
    unp = unpack_bayer_to_4ch(lin, pattern=pat) # (H, W, 4)
    H, W, C = unp.shape
    
    print("="*80)
    print(f"PIPELINE INFERENCE ON {dng_path}")
    print("="*80)
    
    # Run pipeline with use_hybrid_wave=False
    # To test pure neural model on full frame or strip
    # Let's take a 1024x1024 crop around the wall
    wy = 2048 if '1637' in dng_path else 2560
    wx = 1024 if '1637' in dng_path else 2560
    
    # Run boosted inference on the whole image (or a 3172x1024 chunk to save time)
    chunk = unp[:, wx-256:wx+256, :]
    out_chunk = bdp.run_boosted_restormer_inference(model, chunk, strip_w=512, overlap_w=96, trend_window=1025)
    
    delta = out_chunk - chunk
    wall_delta = delta[wy:wy+512, 256-32:256+32]
    wall_orig = chunk[wy:wy+512, 256-32:256+32]
    
    print(f"Wall region [{wy}:{wy+512}, {wx-32}:{wx+32}]:")
    print(f"  Input mean: {wall_orig.mean():.4f} ({wall_orig.mean()*dl_scale:.1f} DL)")
    
    # Measure row oscillation in input vs output
    row_in = np.mean(wall_orig, axis=1) # (512, 4)
    trend_in = bdp.smooth_1d_vertical(row_in, window=129)
    osc_in = row_in - trend_in
    
    row_out = np.mean(out_chunk[wy:wy+512, 256-32:256+32], axis=1)
    trend_out = bdp.smooth_1d_vertical(row_out, window=129)
    osc_out = row_out - trend_out
    
    row_delta = np.mean(wall_delta, axis=1)
    
    print(f"  Input row osc P2P: {np.ptp(osc_in, axis=0)} DL: {np.ptp(osc_in, axis=0)*dl_scale}")
    print(f"  Output row osc P2P: {np.ptp(osc_out, axis=0)} DL: {np.ptp(osc_out, axis=0)*dl_scale}")
    print(f"  Delta row osc P2P: {np.ptp(row_delta, axis=0)} DL: {np.ptp(row_delta, axis=0)*dl_scale}")
    print(f"  Delta std in DL: {np.std(wall_delta)*dl_scale:.2f} DL")
    print(f"  Delta P2P in DL: {np.ptp(wall_delta)*dl_scale:.2f} DL")
    print(f"  Delta mean in DL: {np.mean(wall_delta)*dl_scale:.4f} DL")

