## Restormer: Efficient Transformer for High-Resolution Image Restoration
## Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan, and Ming-Hsuan Yang
## https://arxiv.org/abs/2111.09881


import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers

from einops import rearrange



##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        if not self.training and (h * w > 512 * 512):
            out = torch.empty_like(x)
            step = 512
            for y0 in range(0, h, step):
                y1 = min(y0 + step, h)
                out[:, :, y0:y1, :] = to_4d(self.body(to_3d(x[:, :, y0:y1, :])), y1 - y0, w)
            return out
        return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        if not self.training and (h * w > 512 * 512):
            out = torch.empty_like(x)
            step = 512
            for y0 in range(0, h, step):
                y1 = min(y0 + step, h)
                p_top = 1 if y0 > 0 else 0
                p_bot = 1 if y1 < h else 0
                strip = x[:, :, y0 - p_top:y1 + p_bot, :]
                s_proj = self.project_in(strip)
                s1, s2 = self.dwconv(s_proj).chunk(2, dim=1)
                s_act = F.gelu(s1) * s2
                s_out = self.project_out(s_act)
                out[:, :, y0:y1, :] = s_out[:, :, p_top:p_top + (y1 - y0), :]
            return out
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x



##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias, directional_conv=False):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.directional_conv = directional_conv

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        if directional_conv:
            self.qkv_dwconv_h = nn.Conv2d(dim*3, dim*3, kernel_size=(1, 3), stride=1, padding=(0, 1), groups=dim*3, bias=bias)
            self.qkv_dwconv_v = nn.Conv2d(dim*3, dim*3, kernel_size=(3, 1), stride=1, padding=(1, 0), groups=dim*3, bias=bias)
        else:
            self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def _compute_qkv_strip(self, x, y0, y1, h):
        p_top = 1 if y0 > 0 else 0
        p_bot = 1 if y1 < h else 0
        strip = x[:, :, y0 - p_top:y1 + p_bot, :]
        if self.directional_conv:
            qkv_base = self.qkv(strip)
            qkv = self.qkv_dwconv_h(qkv_base) + self.qkv_dwconv_v(qkv_base)
        else:
            qkv = self.qkv_dwconv(self.qkv(strip))
        qkv = qkv[:, :, p_top:p_top + (y1 - y0), :]
        return qkv.chunk(3, dim=1)

    def _forward_full_frame_exact(self, x):
        b, c, h, w = x.shape
        c_head = c // self.num_heads
        step = 512
        q_norm_sq = torch.zeros((b, self.num_heads, c_head, 1), device=x.device, dtype=torch.float32)
        k_norm_sq = torch.zeros((b, self.num_heads, c_head, 1), device=x.device, dtype=torch.float32)
        qk_Dot = torch.zeros((b, self.num_heads, c_head, c_head), device=x.device, dtype=torch.float32)
        v_list = []

        for y0 in range(0, h, step):
            y1 = min(y0 + step, h)
            q_s, k_s, v_s = self._compute_qkv_strip(x, y0, y1, h)
            q_s = rearrange(q_s, 'b (head c) hs w -> b head c (hs w)', head=self.num_heads).float()
            k_s = rearrange(k_s, 'b (head c) hs w -> b head c (hs w)', head=self.num_heads).float()
            v_s = rearrange(v_s, 'b (head c) hs w -> b head c (hs w)', head=self.num_heads)

            with torch.amp.autocast('cuda', enabled=False):
                q_norm_sq += (q_s * q_s).sum(dim=-1, keepdim=True)
                k_norm_sq += (k_s * k_s).sum(dim=-1, keepdim=True)
                qk_Dot += q_s @ k_s.transpose(-2, -1)
            v_list.append(v_s)

        with torch.amp.autocast('cuda', enabled=False):
            q_norm = torch.sqrt(q_norm_sq.clamp(min=1e-12))
            k_norm = torch.sqrt(k_norm_sq.clamp(min=1e-12))
            attn = (qk_Dot / (q_norm @ k_norm.transpose(-2, -1))) * self.temperature.float()
            attn = attn.softmax(dim=-1)

        attn = attn.to(x.dtype)
        out = torch.empty_like(x)
        for idx, y0 in enumerate(range(0, h, step)):
            y1 = min(y0 + step, h)
            v_s = v_list[idx]
            out_s = attn @ v_s
            out_s = rearrange(out_s, 'b head c (hs w) -> b (head c) hs w', head=self.num_heads, hs=y1 - y0, w=w)
            out[:, :, y0:y1, :] = self.project_out(out_s)
        return out

    def forward(self, x):
        b,c,h,w = x.shape
        if not self.training and (h * w > 512 * 512):
            return self._forward_full_frame_exact(x)

        if self.directional_conv:
            qkv_base = self.qkv(x)
            qkv = self.qkv_dwconv_h(qkv_base) + self.qkv_dwconv_v(qkv_base)
        else:
            qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out



##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, directional_conv=False):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias, directional_conv=directional_conv)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x



##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x



##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

##########################################################################
## Spatially Localized 2D Mask + 1D Row Context Modulator
class GlobalRowContextModulator(nn.Module):
    """Combines 1D vertical scanline basis R(y) with a learned 2D spatial illumination mask A(x, y).

    Handles partial-frame banding where a flickering light source illuminates only
    part of the subject or background: row_correction(x, y) = A(x, y) * R(y).
    """
    def __init__(self, feat_dim, out_channels=4):
        super(GlobalRowContextModulator, self).__init__()
        in_nc = out_channels * 3 + 1  # [patch_row_mean (4), reg_row_osc (4), diff (4), coherence (1)]
        hidden_nc = feat_dim
        self.row_encoder = nn.Sequential(
            nn.Conv2d(in_nc, hidden_nc, kernel_size=(7, 1), stride=1, padding=(3, 0), bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_nc, hidden_nc, kernel_size=(7, 1), stride=1, padding=(3, 0), bias=True),
            nn.GELU()
        )

        # Multi-scale dilated 1D vertical convolution branch
        self.dilated_convs = nn.ModuleList([
            nn.Conv2d(hidden_nc, hidden_nc, kernel_size=(7, 1), stride=1, padding=(3 * d, 0), dilation=(d, 1), bias=True)
            for d in (1, 4, 16, 64)
        ])
        self.dilated_fuse = nn.Conv2d(hidden_nc * 4, hidden_nc, kernel_size=1, bias=True)

        self.to_affine = nn.Conv2d(hidden_nc, feat_dim * 2, kernel_size=1, bias=True)
        self.to_row_residual = nn.Conv2d(hidden_nc, out_channels, kernel_size=1, bias=True)

        # 2D Spatial Illumination Gate A(x, y) in [0, 1] predicted from 2D decoder features + local oscillation
        self.spatial_mask_head = nn.Sequential(
            nn.Conv2d(feat_dim + out_channels, feat_dim // 2, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(feat_dim // 2, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Sigmoid()
        )

        # Zero-init output projections for exact identity initialization when fine-tuning
        nn.init.zeros_(self.dilated_fuse.weight)
        nn.init.zeros_(self.dilated_fuse.bias)
        nn.init.zeros_(self.to_affine.weight)
        nn.init.zeros_(self.to_affine.bias)
        nn.init.zeros_(self.to_row_residual.weight)
        nn.init.zeros_(self.to_row_residual.bias)

    def forward(self, feat, base_img, row_osc, coherence=None):
        # base_img: (B, 4, H, W), row_osc: (B, 4, H, 1), coherence: (B, 1, H, 1)
        # Use full-sensor global row mean if anchored to eliminate inter-strip exposure differences
        g_mean = getattr(self, 'global_row_mean', None)
        if g_mean is not None:
            if g_mean.shape[-2] == base_img.shape[-2]:
                patch_row_mean = g_mean
            else:
                h_target = base_img.shape[-2]
                h_src = g_mean.shape[-2]
                diff = h_target - h_src
                if diff > 0:
                    pad_top = diff // 2
                    pad_bot = diff - pad_top
                    if max(pad_top, pad_bot) < h_src:
                        patch_row_mean = F.pad(g_mean, (0, 0, pad_top, pad_bot), mode='reflect')
                    else:
                        patch_row_mean = F.pad(g_mean, (0, 0, pad_top, pad_bot), mode='replicate')
                else:
                    patch_row_mean = F.interpolate(g_mean, size=(h_target, 1), mode='nearest')
            if patch_row_mean.shape[0] != base_img.shape[0]:
                patch_row_mean = patch_row_mean.expand(base_img.shape[0], -1, -1, -1)
            if patch_row_mean.device != base_img.device or patch_row_mean.dtype != base_img.dtype:
                patch_row_mean = patch_row_mean.to(device=base_img.device, dtype=base_img.dtype)
        else:
            patch_row_mean = base_img.mean(dim=-1, keepdim=True)

        row_diff = patch_row_mean - row_osc
        if coherence is None:
            coherence = torch.ones_like(patch_row_mean[:, :1, :, :])
        row_inp = torch.cat([patch_row_mean, row_osc, row_diff, coherence], dim=1)
        h_ctx = self.row_encoder(row_inp)

        # Multi-scale dilated 1D vertical convolution branch
        dilated_feats = [conv(h_ctx) for conv in self.dilated_convs]
        h_ctx = h_ctx + self.dilated_fuse(torch.cat(dilated_feats, dim=1))

        gamma, beta = self.to_affine(h_ctx).chunk(2, dim=1)

        # Ringing-suppressed multi-scale vertical highpass (prevents window halo lobes)
        h_dim = base_img.shape[-2]
        h_odd = h_dim if h_dim % 2 == 1 else h_dim - 1
        hp1 = base_img - _vertical_smooth_1d_2d(base_img, window=min(65, h_odd))
        hp2 = base_img - _vertical_smooth_1d_2d(base_img, window=min(513, h_odd))
        local_highpass = 0.08 * torch.tanh((0.5 * (hp1 + hp2)) / 0.08)
        spatial_mask = self.spatial_mask_head(torch.cat([feat, local_highpass], dim=1))

        mod_feat = feat * (1.0 + spatial_mask * torch.tanh(gamma)) + spatial_mask * beta
        row_res_1d = self.to_row_residual(h_ctx)  # (B, 4, H, 1)

        # Enforce zero low-frequency DC trend on row_res_1d
        win_dc = min(1025, h_odd)
        if win_dc >= 3:
            row_res_1d = row_res_1d - _vertical_smooth_1d(row_res_1d, window=win_dc)

        # Couple Gr and Gb channels on row_res_1d
        g_coupled = 0.5 * (row_res_1d[:, 1:2] + row_res_1d[:, 2:3])
        row_res_1d = torch.cat([row_res_1d[:, 0:1], g_coupled, g_coupled, row_res_1d[:, 3:4]], dim=1)

        # Apply 1D row residual directly without collapsing to zero via uncalibrated spatial mask
        # Gated only on extreme saturated highlights where luma > 0.90
        luma = 0.25 * (base_img[:, 0:1] + base_img[:, 1:2] + base_img[:, 2:3] + base_img[:, 3:4])
        sat_gate = torch.clamp((0.92 - luma) / 0.05, 0.0, 1.0)
        row_res_2d = sat_gate * row_res_1d
        return mod_feat, row_res_2d, spatial_mask


SpatialRowContextModulator = GlobalRowContextModulator


def _vertical_smooth_1d(row_prof: torch.Tensor, window: int = 65) -> torch.Tensor:
    """1D reflection-padded vertical box filter on (B, C, H, 1) tensor."""
    _, _, h, _ = row_prof.shape
    if h <= 3:
        return row_prof.mean(dim=2, keepdim=True).expand_as(row_prof)
    win = min(int(window), h if h % 2 == 1 else h - 1)
    if win < 3:
        win = 3
    if win % 2 == 0:
        win -= 1
    pad = win // 2
    # Reflect pad along H (dim=2)
    x = F.pad(row_prof, (0, 0, pad, pad), mode='reflect')
    return F.avg_pool2d(x, kernel_size=(win, 1), stride=1, padding=0)


def _vertical_smooth_1d_2d(tensor_2d: torch.Tensor, window: int = 65) -> torch.Tensor:
    """1D reflection-padded vertical box filter applied column-wise on a (B, C, H, W) tensor."""
    _, _, h, _ = tensor_2d.shape
    if h <= 3:
        return tensor_2d.mean(dim=2, keepdim=True).expand_as(tensor_2d)
    win = min(int(window), h if h % 2 == 1 else h - 1)
    if win < 3:
        return tensor_2d
    if win % 2 == 0:
        win -= 1
    pad = win // 2
    x = F.pad(tensor_2d, (0, 0, pad, pad), mode='reflect')
    return F.avg_pool2d(x, kernel_size=(win, 1), stride=1, padding=0)


##########################################################################
##---------- Restormer -----------------------
class Restormer(nn.Module):
    def __init__(self, 
        inp_channels=3, 
        out_channels=3, 
        dim = 48,
        num_blocks = [4,6,6,8], 
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
        dual_pixel_task = False,       ## True for dual-pixel defocus deblurring only. Also set inp_channels=6
        use_checkpoint = False,        ## Gradient checkpointing to save VRAM
        directional_conv = False,      ## Anisotropic 1x3 + 3x1 depthwise convs for debanding
        use_global_context = False,    ## Enable 1D full-width row context modulation
        preserve_exposure = False      ## Anchor output residual DC to global row trend
    ):

        super(Restormer, self).__init__()
        self.inp_channels = inp_channels
        self.out_channels = out_channels
        self.use_checkpoint = use_checkpoint
        self.use_global_context = use_global_context or (inp_channels >= 8)
        self.preserve_exposure = preserve_exposure or self.use_global_context

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[0])])
        
        self.down1_2 = Downsample(dim) ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[1])])
        
        self.down2_3 = Downsample(int(dim*2**1)) ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim*2**2)) ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[3])])
        
        self.up4_3 = Upsample(int(dim*2**3)) ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[2])])


        self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[1])])
        
        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_blocks[0])])
        
        if self.use_global_context:
            self.global_row_modulator = GlobalRowContextModulator(feat_dim=int(dim*2**1), out_channels=out_channels)

        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, directional_conv=directional_conv) for i in range(num_refinement_blocks)])
        
        #### For Dual-Pixel Defocus Deblurring Task ####
        self.dual_pixel_task = dual_pixel_task
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, int(dim*2**1), kernel_size=1, bias=bias)
        ###########################
            
        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if strict:
            state_dict = dict(state_dict)
            for k, v in self.state_dict().items():
                if k not in state_dict and 'global_row_modulator' in k:
                    state_dict[k] = v
        return super(Restormer, self).load_state_dict(state_dict, strict=strict, **kwargs)

    def _run_module(self, module, x):
        if self.use_checkpoint and self.training:
            import torch.utils.checkpoint
            return torch.utils.checkpoint.checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, inp_img):
        if not self.training and getattr(self, 'eval_pad', True) and inp_img.shape[-2] >= 32 and inp_img.shape[-1] >= 32 and not getattr(self, '_in_eval_pad', False):
            pad_m = getattr(self, 'pad_margin', 16)
            inp_pad = F.pad(inp_img, (pad_m, pad_m, pad_m, pad_m), mode='reflect')
            self._in_eval_pad = True
            try:
                out_pad = self.forward(inp_pad)
            finally:
                self._in_eval_pad = False
            return out_pad[:, :, pad_m:-pad_m, pad_m:-pad_m]

        b, c, h, w = inp_img.shape
        base_img = inp_img[:, :self.out_channels, :, :]

        # Extract or synthesize full-width row oscillation profile (B, out_channels, H, 1)
        if c >= self.out_channels * 2:
            row_osc = inp_img[:, self.out_channels:self.out_channels * 2, :, :].mean(dim=-1, keepdim=True)
            coherence = inp_img[:, self.out_channels * 2:self.out_channels * 2 + 1, :, :].mean(dim=-1, keepdim=True) if c > self.out_channels * 2 else None
        else:
            row_mean = base_img.mean(dim=-1, keepdim=True)
            row_trend = _vertical_smooth_1d(row_mean, window=65)
            row_osc = row_mean - row_trend
            coherence = torch.clamp(row_osc.abs().mean(dim=1, keepdim=True) / 0.004, 0.0, 1.0)

        # Auto-adapt channel count if a 4-ch tensor is passed to a 9-ch global-context model
        if c < self.inp_channels and self.inp_channels == self.out_channels * 2 + 1:
            row_osc_map = row_osc.expand(b, self.out_channels, h, w)
            coh_map = coherence.expand(b, 1, h, w) if coherence is not None else torch.ones((b, 1, h, w), device=inp_img.device, dtype=inp_img.dtype)
            inp_img = torch.cat([base_img, row_osc_map, coh_map], dim=1)
        elif c > self.inp_channels:
            inp_img = inp_img[:, :self.inp_channels, :, :]

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self._run_module(self.encoder_level1, inp_enc_level1)
        
        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self._run_module(self.encoder_level2, inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self._run_module(self.encoder_level3, inp_enc_level3) 

        inp_enc_level4 = self.down3_4(out_enc_level3)        
        latent = self._run_module(self.latent, inp_enc_level4) 
                        
        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self._run_module(self.decoder_level3, inp_dec_level3) 

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self._run_module(self.decoder_level2, inp_dec_level2) 

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self._run_module(self.decoder_level1, inp_dec_level1)
        
        row_res = 0.0
        spatial_mask = None
        if self.use_global_context and hasattr(self, 'global_row_modulator'):
            out_dec_level1, row_res, spatial_mask = self.global_row_modulator(out_dec_level1, base_img, row_osc, coherence)

        out_dec_level1 = self._run_module(self.refinement, out_dec_level1)

        #### For Dual-Pixel Defocus Deblurring Task ####
        if self.dual_pixel_task:
            out_dec_level1 = out_dec_level1 + self.skip_conv(inp_enc_level1)
            out_dec_level1 = self.output(out_dec_level1)
        ###########################
        else:
            delta = self.output(out_dec_level1) + row_res
            if self.preserve_exposure:
                # Anchor scalar global DC offset to strictly prevent exposure drift.
                # If a global DC anchor is set, apply that uniform anchor across all strips.
                # Do NOT subtract strip-local mean during tiled inference, ensuring neighboring strips share an identical baseline.
                if hasattr(self, 'global_dc_anchor') and self.global_dc_anchor is not None:
                    delta = delta - self.global_dc_anchor
                elif getattr(self, 'is_strip_inference', False):
                    # In strip inference mode, preserve full-sensor baseline without strip-local drift
                    pass
                else:
                    h_dim = delta.shape[-2]
                    h_odd = h_dim if h_dim % 2 == 1 else h_dim - 1
                    win_dc = min(1025, h_odd)
                    if win_dc >= 65:
                        delta = delta - _vertical_smooth_1d(delta.mean(dim=-1, keepdim=True), window=win_dc)
                    else:
                        delta = delta - delta.mean(dim=(-2, -1), keepdim=True)

            out_dec_level1 = base_img + delta

            # Couple low-frequency Gr and Gb output residuals
            if self.out_channels >= 4:
                k_sz = min(17, min(h, w))
                if k_sz % 2 == 0:
                    k_sz -= 1
                if k_sz >= 3:
                    pad_k = k_sz // 2
                    diff_g = out_dec_level1[:, 1:2] - out_dec_level1[:, 2:3]
                    diff_g_pad = F.pad(diff_g, (0, 0, pad_k, pad_k), mode='reflect')
                    low_diff_g = F.avg_pool2d(diff_g_pad, kernel_size=(k_sz, 1), stride=1, padding=0)
                    out_dec_level1 = torch.cat([
                        out_dec_level1[:, 0:1],
                        out_dec_level1[:, 1:2] - 0.5 * low_diff_g,
                        out_dec_level1[:, 2:3] + 0.5 * low_diff_g,
                        out_dec_level1[:, 3:]
                    ], dim=1)

        return out_dec_level1

