import torch
import torch.nn.functional as F
import numpy as np
from basicsr.models.archs.restormer_arch import Restormer, _vertical_smooth_1d_2d
from basicsr.data.dng_dataset import (
    read_dng_linear, unpack_bayer_to_4ch,
    compute_regional_row_osc_4ch, compute_row_coherence_profile,
    build_global_context_patch, smooth_1d_vertical
)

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

# Let's test on SDIM1637 wall patch
lin, bl, wl, pat = read_dng_linear('Datasets/test/SDIM1637.DNG', auto_rotate_horizontal=False)
dl_scale = wl - bl
unp = unpack_bayer_to_4ch(lin, pattern=pat)
H, W, C = unp.shape

wy, wx = 2048, 1024
crop_wall = unp[wy:wy+512, wx:wx+64]
row_in = np.mean(crop_wall, axis=1)
osc_in = row_in - smooth_1d_vertical(row_in, window=129)
print(f"Wall input ripple P2P: {np.ptp(osc_in, axis=0)*dl_scale} (mean: {np.ptp(osc_in, axis=0).mean()*dl_scale:.2f} DL)")

# Fix 1: Exact training pipeline features
full_osc_train = compute_regional_row_osc_4ch(lin, wx*2, 64*2, pattern=pat, region_expand=8, trend_window=1025)
osc_slice_train = full_osc_train[wy:wy+512, :]
coh_slice_train = compute_row_coherence_profile(crop_wall, osc_slice_train, trend_window=65)
inp_train = build_global_context_patch(crop_wall, osc_slice_train, coh_slice_train)
t_inp_train = torch.from_numpy(inp_train).permute(2, 0, 1).unsqueeze(0).float().to(device)

with torch.no_grad():
    out_default = model(t_inp_train)
delta_default = (out_default - t_inp_train[:, :4]).cpu().squeeze(0).permute(1, 2, 0).numpy()
row_out_def = np.mean(out_default[:, :4].cpu().squeeze(0).permute(1, 2, 0).numpy(), axis=1)
osc_out_def = row_out_def - smooth_1d_vertical(row_out_def, window=129)
print(f"Default model output ripple P2P: {np.ptp(osc_out_def, axis=0)*dl_scale} (mean: {np.ptp(osc_out_def, axis=0).mean()*dl_scale:.2f} DL)")
print(f"Default delta row P2P: {np.ptp(np.mean(delta_default, axis=1), axis=0)*dl_scale}")

# Fix 2: What if we modify GlobalRowContextModulator forward pass during inference?
# Let's test relaxing the hard 0.05 threshold clamp in spatial_mask:
# Option A: soft clamp without threshold: spatial_mask = torch.sigmoid(logits) or spatial_mask = raw_mask
# Option B: unclamp spatial_mask
def forward_grm_relaxed(self, feat, base_img, row_osc, coherence=None, clamp_thresh=0.0, mask_scale=1.0):
    patch_row_mean = base_img.mean(dim=-1, keepdim=True)
    row_diff = patch_row_mean - row_osc
    if coherence is None:
        coherence = torch.ones_like(patch_row_mean[:, :1, :, :])
    row_inp = torch.cat([patch_row_mean, row_osc, row_diff, coherence], dim=1)
    h_ctx = self.row_encoder(row_inp)
    gamma, beta = self.to_affine(h_ctx).chunk(2, dim=1)

    local_highpass = base_img - _vertical_smooth_1d_2d(base_img, window=33)
    spatial_mask = self.spatial_mask_head(torch.cat([feat, local_highpass], dim=1))

    if clamp_thresh > 0:
        spatial_mask = torch.clamp((spatial_mask - clamp_thresh) / (1.0 - clamp_thresh), 0.0, 1.0)
    
    spatial_mask = spatial_mask * mask_scale
    if coherence is not None:
        # soft coherence: don't let coherence gate to zero if reg_osc is significant
        spatial_mask = spatial_mask * torch.clamp(coherence + 0.2, 0.0, 1.0)

    mod_feat = feat * (1.0 + spatial_mask * torch.tanh(gamma)) + spatial_mask * beta
    row_res_1d = self.to_row_residual(h_ctx)
    row_res_2d = spatial_mask * row_res_1d
    return mod_feat, row_res_2d, spatial_mask

# Test various clamp_thresh and mask_scale
for clamp_thresh in [0.05, 0.01, 0.0]:
    for mask_scale in [1.0, 2.0, 4.0]:
        # Monkey patch forward
        import types
        model.global_row_modulator.forward = types.MethodType(
            lambda s, f, b, r, c=None: forward_grm_relaxed(s, f, b, r, c, clamp_thresh=clamp_thresh, mask_scale=mask_scale),
            model.global_row_modulator
        )
        with torch.no_grad():
            out_test = model(t_inp_train)
        out_np = out_test.cpu().squeeze(0).permute(1, 2, 0).numpy()
        row_out = np.mean(out_np, axis=1)
        osc_out = row_out - smooth_1d_vertical(row_out, window=129)
        p2p = np.ptp(osc_out, axis=0).mean() * dl_scale
        reduction = (1.0 - p2p / (np.ptp(osc_in, axis=0).mean() * dl_scale)) * 100
        print(f"clamp_thresh={clamp_thresh:4.2f}, mask_scale={mask_scale:3.1f} -> output ripple: {p2p:.2f} DL ({reduction:+.1f}% banding eliminated)")

