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

# Let's test on SDIM1637 wall patch and SDIM2718 wall patch
# And let's inspect:
# 1. Input channels (base_img, reg_osc, coherence)
# 2. What does spatial_mask_head output before clamp?
# 3. What does spatial_mask output after clamp and coherence multiplication?
# 4. What does to_row_residual output?
# 5. What does self.output(out_dec_level1) output?
# 6. What if coherence is 1.0? What if spatial_mask is 1.0?

def test_patch_breakdown(name, inp_9ch, dl_scale=15359.0):
    t_inp = torch.from_numpy(inp_9ch).permute(2, 0, 1).unsqueeze(0).float().to(device)
    base_img = t_inp[:, :4, :, :]
    reg_osc_map = t_inp[:, 4:8, :, :]
    coh_map = t_inp[:, 8:9, :, :]
    
    print(f"\n=======================================================")
    print(f"PATCH BREAKDOWN: {name}")
    print(f"=======================================================")
    print(f"Base img mean: {base_img.mean().item():.5f} ({base_img.mean().item()*dl_scale:.1f} DL), range: [{base_img.min().item():.5f}, {base_img.max().item():.5f}]")
    print(f"reg_osc std: {reg_osc_map.std().item():.6f} ({reg_osc_map.std().item()*dl_scale:.2f} DL), P2P: {((reg_osc_map).max() - (reg_osc_map).min()).item()*dl_scale:.2f} DL")
    print(f"coherence mean: {coh_map.mean().item():.4f}, range: [{coh_map.min().item():.4f}, {coh_map.max().item():.4f}]")
    
    # Run forward pass with hooks
    info = {}
    with torch.no_grad():
        # Let's inspect intermediate steps in model
        # 1. Global context extraction
        row_osc = t_inp[:, 4:8, :, :].mean(dim=-1, keepdim=True)
        coherence = t_inp[:, 8:9, :, :].mean(dim=-1, keepdim=True)
        
        # 2. Decoder level 1
        inp_enc1 = model.patch_embed(t_inp)
        out_enc1 = model.encoder_level1(inp_enc1)
        inp_enc2 = model.down1_2(out_enc1)
        out_enc2 = model.encoder_level2(inp_enc2)
        inp_enc3 = model.down2_3(out_enc2)
        out_enc3 = model.encoder_level3(inp_enc3)
        inp_enc4 = model.down3_4(out_enc3)
        latent = model.latent(inp_enc4)
        
        inp_dec3 = model.up4_3(latent)
        inp_dec3 = torch.cat([inp_dec3, out_enc3], 1)
        inp_dec3 = model.reduce_chan_level3(inp_dec3)
        out_dec3 = model.decoder_level3(inp_dec3)
        
        inp_dec2 = model.up3_2(out_dec3)
        inp_dec2 = torch.cat([inp_dec2, out_enc2], 1)
        inp_dec2 = model.reduce_chan_level2(inp_dec2)
        out_dec2 = model.decoder_level2(inp_dec2)
        
        inp_dec1 = model.up2_1(out_dec2)
        inp_dec1 = torch.cat([inp_dec1, out_enc1], 1)
        out_dec1 = model.decoder_level1(inp_dec1)
        
        # 3. Inside global_row_modulator
        grm = model.global_row_modulator
        patch_row_mean = base_img.mean(dim=-1, keepdim=True)
        row_diff = patch_row_mean - row_osc
        row_inp = torch.cat([patch_row_mean, row_osc, row_diff, coherence], dim=1)
        h_ctx = grm.row_encoder(row_inp)
        gamma, beta = grm.to_affine(h_ctx).chunk(2, dim=1)
        
        from basicsr.models.archs.restormer_arch import _vertical_smooth_1d_2d
        local_highpass = base_img - _vertical_smooth_1d_2d(base_img, window=33)
        raw_mask = grm.spatial_mask_head(torch.cat([out_dec1, local_highpass], dim=1))
        clamped_mask = torch.clamp((raw_mask - 0.05) / 0.95, 0.0, 1.0)
        final_mask = clamped_mask * coherence
        
        row_res_1d = grm.to_row_residual(h_ctx)
        row_res_2d = final_mask * row_res_1d
        
        mod_feat = out_dec1 * (1.0 + final_mask * torch.tanh(gamma)) + final_mask * beta
        
        out_refine = model.refinement(mod_feat)
        unet_delta = model.output(out_refine)
        total_delta = unet_delta + row_res_2d
        
        # Preserve exposure DC subtraction
        total_delta = total_delta - total_delta.mean(dim=(-2, -1), keepdim=True)
        
        print(f"\n--- Model Components ---")
        print(f"raw_mask mean: {raw_mask.mean().item():.4f}, range: [{raw_mask.min().item():.4f}, {raw_mask.max().item():.4f}]")
        print(f"clamped_mask mean: {clamped_mask.mean().item():.4f}, range: [{clamped_mask.min().item():.4f}, {clamped_mask.max().item():.4f}]")
        print(f"final_mask mean: {final_mask.mean().item():.4f}, range: [{final_mask.min().item():.4f}, {final_mask.max().item():.4f}]")
        print(f"row_res_1d P2P in DL: {((row_res_1d).max() - (row_res_1d).min()).item()*dl_scale:.2f} DL, Std: {row_res_1d.std().item()*dl_scale:.2f} DL")
        print(f"row_res_2d P2P in DL: {((row_res_2d).max() - (row_res_2d).min()).item()*dl_scale:.2f} DL, Std: {row_res_2d.std().item()*dl_scale:.2f} DL")
        print(f"unet_delta P2P in DL: {((unet_delta).max() - (unet_delta).min()).item()*dl_scale:.2f} DL, Std: {unet_delta.std().item()*dl_scale:.2f} DL")
        print(f"total_delta P2P in DL: {((total_delta).max() - (total_delta).min()).item()*dl_scale:.2f} DL, Std: {total_delta.std().item()*dl_scale:.2f} DL")
        
        # Now what if final_mask is forced to 1.0?
        mod_feat_forced = out_dec1 * (1.0 + 1.0 * torch.tanh(gamma)) + beta
        out_refine_forced = model.refinement(mod_feat_forced)
        forced_delta = model.output(out_refine_forced) + row_res_1d
        forced_delta = forced_delta - forced_delta.mean(dim=(-2, -1), keepdim=True)
        print(f"IF mask=1.0: forced_delta P2P: {((forced_delta).max() - (forced_delta).min()).item()*dl_scale:.2f} DL, Std: {forced_delta.std().item()*dl_scale:.2f} DL")

# Test on SDIM1637 wall patch
lin1637, bl, wl, pat = read_dng_linear('Datasets/test/SDIM1637.DNG', auto_rotate_horizontal=False)
unp1637 = unpack_bayer_to_4ch(lin1637, pattern=pat)
wy, wx = 2048, 1024
crop_wall_1637 = unp1637[wy:wy+512, wx:wx+64]
full_osc_1637 = compute_regional_row_osc_4ch(lin1637, wx*2, 64*2, pattern=pat, region_expand=8, trend_window=1025)
osc_slice_1637 = full_osc_1637[wy:wy+512, :]
coh_slice_1637 = compute_row_coherence_profile(crop_wall_1637, osc_slice_1637, trend_window=65)
inp_1637 = build_global_context_patch(crop_wall_1637, osc_slice_1637, coh_slice_1637)

test_patch_breakdown("SDIM1637 Wall Patch (dng_dataset features)", inp_1637)

# Test on SDIM2718 wall patch
lin2718, bl, wl, pat = read_dng_linear('Datasets/val/DNG/banded/SDIM2718.DNG', auto_rotate_horizontal=False)
unp2718 = unpack_bayer_to_4ch(lin2718, pattern=pat)
wy2, wx2 = 2560, 2560
crop_wall_2718 = unp2718[wy2:wy2+512, wx2:wx2+64]
full_osc_2718 = compute_regional_row_osc_4ch(lin2718, wx2*2, 64*2, pattern=pat, region_expand=8, trend_window=1025)
osc_slice_2718 = full_osc_2718[wy2:wy2+512, :]
coh_slice_2718 = compute_row_coherence_profile(crop_wall_2718, osc_slice_2718, trend_window=65)
inp_2718 = build_global_context_patch(crop_wall_2718, osc_slice_2718, coh_slice_2718)

test_patch_breakdown("SDIM2718 Wall Patch (dng_dataset features)", inp_2718)

