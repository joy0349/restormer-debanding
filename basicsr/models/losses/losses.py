import torch
from torch import nn as nn
from torch.nn import functional as F
import numpy as np

from basicsr.models.losses.loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


# @weighted_loss
# def charbonnier_loss(pred, target, eps=1e-12):
#     return torch.sqrt((pred - target)**2 + eps)


class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction)

class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction)

class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', toY=False):
        super(PSNRLoss, self).__init__()
        assert reduction == 'mean'
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 4

        return self.loss_weight * self.scale * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps * self.eps)))
        return self.loss_weight * loss


class FFTLoss(nn.Module):
    """2D Fast Fourier Transform (FFT) loss.

    Penalizes discrepancies in the 2D frequency domain (magnitude or complex difference)
    to enforce spectral fidelity and sharpness.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        loss_type (str): 'magnitude' or 'complex'. Default: 'magnitude'.
        criterion (str): 'l1' or 'l2'. Default: 'l1'.
    """

    def __init__(self, loss_weight=1.0, loss_type='magnitude', criterion='l1'):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.loss_type = loss_type
        self.criterion = criterion

    def forward(self, pred, target):
        fft_pred = torch.fft.rfft2(pred, norm='ortho')
        fft_target = torch.fft.rfft2(target, norm='ortho')

        if self.loss_type == 'magnitude':
            pred_val = torch.abs(fft_pred)
            target_val = torch.abs(fft_target)
        elif self.loss_type == 'complex':
            # Stack real and imag components
            pred_val = torch.view_as_real(fft_pred)
            target_val = torch.view_as_real(fft_target)
        else:
            raise ValueError(f"Unsupported loss_type '{self.loss_type}'. Choose 'magnitude' or 'complex'.")

        if self.criterion == 'l1':
            loss = F.l1_loss(pred_val, target_val)
        elif self.criterion == 'l2':
            loss = F.mse_loss(pred_val, target_val)
        else:
            raise ValueError(f"Unsupported criterion '{self.criterion}'. Choose 'l1' or 'l2'.")

        return self.loss_weight * loss


import math


class BandingFFTLoss(nn.Module):
    """Directional FFT Loss with axis-weighted frequency emphasis for debanding.

    Combines:
    1. Dual-axis 1D projection FFTs:
       - Row-average (H-projection) isolates horizontal line harmonics.
       - Column-average (W-projection) isolates vertical line harmonics.
       - Frequency emphasis ramp de-emphasizes DC while upweighting periodic harmonics.
    2. 2D Spectral FFT with axis-selective emphasis:
       - Boosts u=0 and v=0 Fourier axes where 1D stripe energy concentrates.
       - De-emphasizes DC component (mean brightness).

    Args:
        loss_weight (float): Overall loss multiplier. Default: 1.0.
        loss_weight_1d (float): Weight for 1D scanline FFT penalty. Default: 1.0.
        loss_weight_2d (float): Weight for 2D spectral FFT penalty. Default: 0.5.
        criterion (str): 'l1' or 'l2'. Default: 'l1'.
        freq_emphasis (str): 'none', 'linear', or 'log'. Default: 'linear'.
        axis_mask_weight (float): Weight multiplier for v=0 frequency axis (horizontal lines). Default: 2.0.
        axis_mask_weight_w (float): Weight multiplier for u=0 frequency axis (vertical lines). Default: 1.0.
    """

    def __init__(self, loss_weight=1.0, loss_weight_1d=1.0, loss_weight_2d=0.5,
                 criterion='l1', freq_emphasis='linear', axis_mask_weight=2.0,
                 axis_mask_weight_w=1.0, dc_weight=1.0):
        super(BandingFFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.loss_weight_1d = loss_weight_1d
        self.loss_weight_2d = loss_weight_2d
        self.criterion = criterion
        self.freq_emphasis = freq_emphasis
        self.axis_mask_weight = axis_mask_weight
        self.axis_mask_weight_w = axis_mask_weight_w
        self.dc_weight = dc_weight

    def _freq_weight(self, n, device):
        """Generate a 1D frequency emphasis weight vector targeting ERS scanline harmonics."""
        if self.freq_emphasis == 'none' or n <= 1:
            return 1.0
        freqs = torch.arange(n, device=device, dtype=torch.float32)
        if self.freq_emphasis in ('linear', 'bandpass'):
            # Emphasize low-to-mid vertical harmonics (1 .. n//2) where ERS banding lives,
            # taper Nyquist pixel noise, and preserve DC (freq=0) at self.dc_weight
            mid = max(n // 4, 1)
            weights = torch.where(
                freqs <= mid,
                1.0 + 1.0 * (freqs / float(mid)),
                2.0 - 1.5 * ((freqs - float(mid)) / max(float(n - 1 - mid), 1.0))
            )
            weights = torch.clamp(weights, min=0.5, max=2.0)
            weights[0] = float(self.dc_weight)
            return weights
        elif self.freq_emphasis == 'log':
            w = torch.log1p(freqs) / math.log(max(n, 2))
            w[0] = float(self.dc_weight)
            return w
        return torch.ones(n, device=device)

    def _loss_fn(self, pred_val, target_val):
        if self.criterion == 'l1':
            return F.l1_loss(pred_val, target_val)
        elif self.criterion == 'l2':
            return F.mse_loss(pred_val, target_val)
        raise ValueError(f"Unsupported criterion '{self.criterion}'. Choose 'l1' or 'l2'.")

    def forward(self, pred, target):
        scale_norm = target.mean(dim=(-2, -1), keepdim=True).detach().clamp(min=0.01)
        pred_rel = pred / scale_norm
        target_rel = target / scale_norm

        # 1. 1D Scanline Projection FFTs
        # Horizontal row-average (B, C, H) -> captures horizontal banding lines along H
        pred_h = torch.mean(pred_rel, dim=-1)
        target_h = torch.mean(target_rel, dim=-1)
        fft_pred_h = torch.fft.rfft(pred_h, dim=-1, norm='ortho')
        fft_target_h = torch.fft.rfft(target_h, dim=-1, norm='ortho')
        mag_pred_h = torch.abs(fft_pred_h)
        mag_target_h = torch.abs(fft_target_h)

        # Frequency weighting along H (scanline direction)
        w_h = self._freq_weight(mag_pred_h.shape[-1], pred.device)
        loss_1d = self._loss_fn(mag_pred_h * w_h, mag_target_h * w_h)

        # Sub-strip 1D Scanline Projection FFTs (captures localized partial-width banding)
        b, c, h, w = pred.shape
        if w >= 16 and w % 4 == 0:
            pred_strips = pred_rel.view(b, c, h, 4, w // 4).mean(dim=-1).permute(0, 1, 3, 2)
            target_strips = target_rel.view(b, c, h, 4, w // 4).mean(dim=-1).permute(0, 1, 3, 2)
            fft_ps = torch.abs(torch.fft.rfft(pred_strips, dim=-1, norm='ortho'))
            fft_ts = torch.abs(torch.fft.rfft(target_strips, dim=-1, norm='ortho'))
            loss_1d = 0.5 * loss_1d + 0.5 * self._loss_fn(fft_ps * w_h, fft_ts * w_h)

        # 2. 2D Spectral FFT with axis-selective emphasis
        fft_pred_2d = torch.fft.rfft2(pred_rel, norm='ortho')
        fft_target_2d = torch.fft.rfft2(target_rel, norm='ortho')
        mag_pred_2d = torch.abs(fft_pred_2d)
        mag_target_2d = torch.abs(fft_target_2d)

        if self.axis_mask_weight > 1.0 or self.axis_mask_weight_w > 1.0:
            _, _, fh, fw = mag_pred_2d.shape
            mask = torch.ones((fh, fw), device=pred.device, dtype=mag_pred_2d.dtype)
            # In rfft2(pred) of shape (B, C, fh=H, fw=W//2+1):
            # - mask[:, 0] (k_x = 0, varying along H) captures HORIZONTAL scanline patterns
            # - mask[0, :] (k_y = 0, varying along W) captures VERTICAL stripes
            mask[0, :] = float(self.axis_mask_weight_w)   # k_y=0 axis (vertical stripes)
            mask[:, 0] = float(self.axis_mask_weight)     # k_x=0 axis (horizontal scanlines)
            mask[0, 0] = float(self.dc_weight)            # Preserve DC exposure anchor
            mag_pred_2d = mag_pred_2d * mask
            mag_target_2d = mag_target_2d * mask

        loss_2d = self._loss_fn(mag_pred_2d, mag_target_2d)

        total_loss = self.loss_weight_1d * loss_1d + self.loss_weight_2d * loss_2d
        return self.loss_weight * total_loss


class ExposureConsistencyLoss(nn.Module):
    """Enforces global DC, regional multi-scale block exposure, and 1D vertical illumination envelope fidelity."""

    def __init__(self, loss_weight=0.5, trend_window=65):
        super(ExposureConsistencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.trend_window = trend_window

    def forward(self, pred, target):
        # 1. Global per-channel mean fidelity
        loss_global_dc = F.l1_loss(pred.mean(dim=(-2, -1)), target.mean(dim=(-2, -1)))

        # 2. Multi-scale regional pooled exposure consistency
        _, _, h, w = pred.shape
        kh, kw = min(32, h), min(16, w)
        if kh >= 2 and kw >= 2:
            pred_pool = F.avg_pool2d(pred, kernel_size=(kh, kw), stride=(max(kh // 2, 1), max(kw // 2, 1)))
            target_pool = F.avg_pool2d(target, kernel_size=(kh, kw), stride=(max(kh // 2, 1), max(kw // 2, 1)))
            loss_regional = F.l1_loss(pred_pool, target_pool)
        else:
            loss_regional = 0.0

        # 3. 1D vertical low-frequency illumination envelope consistency
        win = min(int(self.trend_window), h if h % 2 == 1 else h - 1)
        if win >= 3:
            if win % 2 == 0:
                win -= 1
            pad = win // 2
            pred_row = F.pad(pred.mean(dim=-1, keepdim=True), (0, 0, pad, pad), mode='reflect')
            target_row = F.pad(target.mean(dim=-1, keepdim=True), (0, 0, pad, pad), mode='reflect')
            pred_env = F.avg_pool2d(pred_row, kernel_size=(win, 1), stride=1)
            target_env = F.avg_pool2d(target_row, kernel_size=(win, 1), stride=1)
            loss_envelope = F.l1_loss(pred_env, target_env)
        else:
            loss_envelope = 0.0

        return self.loss_weight * (loss_global_dc + 0.5 * loss_regional + 1.0 * loss_envelope)


class FlatRegionResidualLoss(nn.Module):
    """Penalizes residual errors on low-gradient flat surfaces where the human eye is most sensitive.

    Uses ground-truth spatial gradient magnitude to create an exponential weighting mask:
    M_flat = exp(-alpha * ||grad(I_gt)||)
    where grad(I_gt) = |dI/dy| + |dI/dx|.
    In smooth/flat regions (walls, backgrounds), M_flat ~= 1.0; at sharp edges/textures, M_flat -> 0.0.
    """

    def __init__(self, loss_weight=0.8, alpha=20.0):
        super(FlatRegionResidualLoss, self).__init__()
        self.loss_weight = loss_weight
        self.alpha = float(alpha)

    def forward(self, pred, target):
        # Compute horizontal and vertical gradients of target
        dh = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        dw = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
        # Replicate pad to match original (B, C, H, W) resolution
        dh = F.pad(dh, (0, 0, 0, 1), mode='replicate')
        dw = F.pad(dw, (0, 1, 0, 0), mode='replicate')
        # Average gradient magnitude across color channels
        grad_mag = (dh + dw).mean(dim=1, keepdim=True)

        # Smoothness mask: 1.0 in flat regions, 0.0 near edges
        flat_mask = torch.exp(-self.alpha * grad_mag).detach()
        mask_expanded = flat_mask.expand_as(pred)

        diff = torch.abs(pred - target)
        loss = torch.sum(diff * mask_expanded) / (torch.sum(mask_expanded) + 1e-6)
        return self.loss_weight * loss


class VerticalCurvatureLoss(nn.Module):
    """Penalizes spurious vertical second-derivative oscillation (ripples along CMOS readout).

    Applies a 1D vertical Laplacian kernel [1, -2, 1]^T along the height dimension:
    D_yy(I) = I(y+1) - 2*I(y) + I(y-1).
    Penalizes difference in vertical curvature between prediction and target:
    loss = || D_yy(pred) - D_yy(target) ||_1
    """

    def __init__(self, loss_weight=0.3):
        super(VerticalCurvatureLoss, self).__init__()
        self.loss_weight = loss_weight
        kernel = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float32).view(1, 1, 3, 1)
        self.register_buffer('kernel', kernel)

    def forward(self, pred, target):
        b, c, h, w = pred.shape
        if h < 3:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        k = self.kernel.to(dtype=pred.dtype).repeat(c, 1, 1, 1)
        pred_pad = F.pad(pred, (0, 0, 1, 1), mode='replicate')
        target_pad = F.pad(target, (0, 0, 1, 1), mode='replicate')

        curv_pred = F.conv2d(pred_pad, k, padding=0, groups=c)
        curv_target = F.conv2d(target_pad, k, padding=0, groups=c)

        loss = F.l1_loss(curv_pred, curv_target)
        return self.loss_weight * loss


class MultiScaleCurvatureLoss(nn.Module):
    """Dyadic multi-scale vertical curvature loss targeting rolling shutter waves (20 - 2000 rows).

    Computes vertical second-order differences at dyadic strides s in {2, 4, 8, 16, 32, 64, 128, 256, 512}:
        D_yy^(s)(I) = I(y + s) - 2 * I(y) + I(y - s)
    At stride s ~= T/4, D_yy^(s) reaches maximum amplitude (~4x ripple amplitude),
    producing strong, clean gradients that penalize undulating waves across smooth surfaces.
    Applies relative luminance normalization for shadow/midtone parity.
    Optionally weights by flat-region mask M_flat = exp(-alpha_flat * ||grad(target)||).
    """

    def __init__(self, loss_weight=0.6,
                 strides=(2, 4, 8, 16, 32, 64, 128, 256, 512),
                 alpha_flat=15.0,
                 relative_lum_norm=True):
        super(MultiScaleCurvatureLoss, self).__init__()
        self.loss_weight = float(loss_weight)
        self.strides = tuple(int(s) for s in strides)
        self.alpha_flat = float(alpha_flat)
        self.relative_lum_norm = bool(relative_lum_norm)

    def forward(self, pred, target):
        b, c, h, w = pred.shape
        if h < 2 * min(self.strides) + 1:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        # Flat-region weighting mask to focus on smooth regions
        if self.alpha_flat > 0.0:
            dh = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
            dw = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
            dh = F.pad(dh, (0, 0, 0, 1), mode='replicate')
            dw = F.pad(dw, (0, 1, 0, 0), mode='replicate')
            grad_mag = (dh + dw).mean(dim=1, keepdim=True)
            flat_mask = torch.exp(-self.alpha_flat * grad_mag).detach()
        else:
            flat_mask = None

        if self.relative_lum_norm:
            mean_lum = torch.mean(torch.abs(target), dim=(-2, -1), keepdim=True).clamp(min=1e-4)

        total_loss = 0.0
        active_scales = 0

        for s in self.strides:
            if h <= 2 * s:
                continue

            # Second difference along vertical axis at stride s
            curv_p = pred[:, :, 2 * s:, :] - 2.0 * pred[:, :, s:-s, :] + pred[:, :, :-2 * s, :]
            curv_t = target[:, :, 2 * s:, :] - 2.0 * target[:, :, s:-s, :] + target[:, :, :-2 * s, :]
            diff = torch.abs(curv_p - curv_t)

            if self.relative_lum_norm:
                rel_lum = torch.clamp(torch.abs(target[:, :, s:-s, :]) / mean_lum, 0.1, 10.0).detach()
                diff = diff / rel_lum

            if flat_mask is not None:
                mask_s = flat_mask[:, :, s:-s, :]
                scale_loss = torch.sum(diff * mask_s) / (torch.sum(mask_s) + 1e-6)
            else:
                scale_loss = torch.mean(diff)

            total_loss = total_loss + scale_loss
            active_scales += 1

        if active_scales == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        return self.loss_weight * (total_loss / float(active_scales))


class ScanlineHarmonicLoss(nn.Module):
    """Multi-frequency scanline projection and harmonic Fourier penalty for rolling shutter debanding.

    Projects predictions and targets horizontally along sensor rows to isolate the 1D CMOS
    readout flicker waveform with high SNR:
        R(c, y) = mean_x(pred) - mean_x(target)
    Applies:
    1. 1D profile normalization by detached smooth row envelope relative to scene mean for shadow/midtone parity.
    2. Dynamic FFT harmonic bin bounds [floor(H/max_wavelength), ceil(H/min_wavelength)+1]
       boosting frequencies corresponding to wavelengths in [min_wavelength, max_wavelength]
       (default 20.0 to 2000.0 rows) by harmonic_boost (default 4.0x).
    3. Multi-strip horizontal sub-projection (default 4 strips) to penalize localized rolling
       shutter phase shifts and prevent window cancellation across columns.
    """

    def __init__(self, loss_weight=1.0, min_wavelength=20.0, max_wavelength=2000.0,
                 harmonic_boost=4.0, loss_weight_1d=0.5, loss_weight_fft=1.0,
                 dc_weight=0.0, sub_strips=4, loss_weight_sub=0.5,
                 norm_by_envelope=True, min_bin=None, max_bin=None):
        super(ScanlineHarmonicLoss, self).__init__()
        self.loss_weight = float(loss_weight)
        self.min_wavelength = float(min_wavelength) if min_wavelength is not None else None
        self.max_wavelength = float(max_wavelength) if max_wavelength is not None else None
        self.harmonic_boost = float(harmonic_boost)
        self.loss_weight_1d = float(loss_weight_1d)
        self.loss_weight_fft = float(loss_weight_fft)
        self.dc_weight = float(dc_weight)
        self.sub_strips = int(sub_strips)
        self.loss_weight_sub = float(loss_weight_sub)
        self.norm_by_envelope = bool(norm_by_envelope)
        self.min_bin = min_bin
        self.max_bin = max_bin

    def _calc_profile_loss(self, p_1d, t_1d, h):
        """Compute combined normalized 1D L1 and dynamic FFT harmonic loss on row profiles."""
        if self.norm_by_envelope:
            win = min(65, h)
            if win % 2 == 0:
                win = max(1, win - 1)
            pad = win // 2
            p_in = t_1d.view(-1, 1, h)
            pad_in = F.pad(p_in, (pad, pad), mode='replicate')
            env = F.avg_pool1d(pad_in, kernel_size=win, stride=1).view_as(t_1d).detach()
            mean_scene = torch.mean(torch.abs(env), dim=-1, keepdim=True).clamp(min=1e-4)
            rel_env = torch.clamp(torch.abs(env) / mean_scene, 0.1, 10.0)
            diff = (p_1d - t_1d) / rel_env
        else:
            diff = p_1d - t_1d

        loss_1d = torch.mean(torch.abs(diff))

        # 1D rFFT along CMOS readout axis H
        fft_diff = torch.fft.rfft(diff, dim=-1, norm='ortho')
        mag_diff = torch.abs(fft_diff)
        n_bins = mag_diff.shape[-1]
        freq_weights = torch.ones(n_bins, device=p_1d.device, dtype=mag_diff.dtype)

        # Harmonic bin bounds
        if self.min_wavelength is not None and self.max_wavelength is not None:
            b1 = max(1, int(math.floor(float(h) / self.max_wavelength)))
            b2 = min(n_bins, int(math.ceil(float(h) / self.min_wavelength)) + 1)
        else:
            b1 = min(int(self.min_bin) if self.min_bin is not None else 1, n_bins - 1)
            b2 = min(int(self.max_bin) if self.max_bin is not None else n_bins, n_bins)

        if b2 > b1:
            freq_weights[b1:b2] = self.harmonic_boost

        freq_weights[0] = self.dc_weight

        loss_fft = torch.mean(torch.sum(mag_diff * freq_weights, dim=-1) / math.sqrt(float(h)))
        return self.loss_weight_1d * loss_1d + self.loss_weight_fft * loss_fft

    def forward(self, pred, target):
        b, c, h, w = pred.shape

        # Full-frame 1D row profile (B, C, H)
        pred_h = torch.mean(pred, dim=-1)
        target_h = torch.mean(target, dim=-1)
        loss_full = self._calc_profile_loss(pred_h, target_h, h)

        # Multi-strip horizontal sub-projection to capture localized phase shifts
        if self.sub_strips > 1 and w >= self.sub_strips and self.loss_weight_sub > 0.0:
            pred_chunks = torch.chunk(pred, self.sub_strips, dim=-1)
            target_chunks = torch.chunk(target, self.sub_strips, dim=-1)
            p_sub = torch.cat([chunk.mean(dim=-1) for chunk in pred_chunks], dim=0)
            t_sub = torch.cat([chunk.mean(dim=-1) for chunk in target_chunks], dim=0)
            loss_sub = self._calc_profile_loss(p_sub, t_sub, h)
            total_loss = loss_full + self.loss_weight_sub * loss_sub
        else:
            total_loss = loss_full

        return self.loss_weight * total_loss


class ChromaticConsistencyLoss(nn.Module):
    """Enforces Bayer RAW chromatic consistency, white-balance weighted row fidelity,
    Gr-Gb equilibrium, and log-chromaticity ratio fidelity.

    Components:
    1. White-balance weighted row L1 (weights [1.8, 1.0, 1.0, 1.5] for [R, Gr, Gb, B]).
    2. Gr - Gb spatial (2D) and 1D scanline equilibrium to eliminate demosaicing zipper artifacts.
    3. 2D and 1D log-chromaticity ratio (log((R+eps)/(G+eps)), log((B+eps)/(G+eps))) fidelity.
    """

    def __init__(self, loss_weight=0.5, wb_weights=(1.8, 1.0, 1.0, 1.5),
                 weight_wb_row=1.0, weight_gr_gb=1.0, weight_chrom_2d=0.5,
                 weight_chrom_1d=1.0, eps=1e-4):
        super(ChromaticConsistencyLoss, self).__init__()
        self.loss_weight = float(loss_weight)
        self.register_buffer('wb_weights', torch.tensor(wb_weights, dtype=torch.float32).view(1, 4, 1))
        self.weight_wb_row = float(weight_wb_row)
        self.weight_gr_gb = float(weight_gr_gb)
        self.weight_chrom_2d = float(weight_chrom_2d)
        self.weight_chrom_1d = float(weight_chrom_1d)
        self.eps = float(eps)

    def forward(self, pred, target):
        b, c, h, w = pred.shape
        if c < 4:
            return self.loss_weight * F.l1_loss(pred, target)

        wb = self.wb_weights.to(device=pred.device, dtype=pred.dtype)

        # 1. White-balance weighted row L1
        pred_row = pred.mean(dim=-1)     # (B, 4, H)
        target_row = target.mean(dim=-1) # (B, 4, H)
        loss_wb_row = torch.mean(wb * torch.abs(pred_row - target_row))

        # 2. Gr - Gb spatial (2D) and 1D row equilibrium
        # Channel 1 is Gr, Channel 2 is Gb
        pred_gr_gb_2d = pred[:, 1:2, :, :] - pred[:, 2:3, :, :]
        target_gr_gb_2d = target[:, 1:2, :, :] - target[:, 2:3, :, :]
        loss_gr_gb_2d = F.l1_loss(pred_gr_gb_2d, target_gr_gb_2d)

        pred_gr_gb_1d = pred_row[:, 1:2, :] - pred_row[:, 2:3, :]
        target_gr_gb_1d = target_row[:, 1:2, :] - target_row[:, 2:3, :]
        loss_gr_gb_1d = F.l1_loss(pred_gr_gb_1d, target_gr_gb_1d)
        loss_gr_gb = loss_gr_gb_1d + loss_gr_gb_2d

        # 3. 2D/1D Log-chromaticity ratio fidelity
        # Coupled Green reference: G = 0.5 * (Gr + Gb)
        g_pred_2d = 0.5 * (pred[:, 1:2, :, :] + pred[:, 2:3, :, :])
        g_target_2d = 0.5 * (target[:, 1:2, :, :] + target[:, 2:3, :, :])

        log_rg_pred = torch.log(pred[:, 0:1, :, :].clamp(min=self.eps)) - torch.log(g_pred_2d.clamp(min=self.eps))
        log_bg_pred = torch.log(pred[:, 3:4, :, :].clamp(min=self.eps)) - torch.log(g_pred_2d.clamp(min=self.eps))
        log_rg_gt = torch.log(target[:, 0:1, :, :].clamp(min=self.eps)) - torch.log(g_target_2d.clamp(min=self.eps))
        log_bg_gt = torch.log(target[:, 3:4, :, :].clamp(min=self.eps)) - torch.log(g_target_2d.clamp(min=self.eps))
        loss_chrom_2d = F.l1_loss(log_rg_pred, log_rg_gt) + F.l1_loss(log_bg_pred, log_bg_gt)

        # 1D Row log chromaticity
        g_pred_1d = 0.5 * (pred_row[:, 1:2, :] + pred_row[:, 2:3, :])
        g_target_1d = 0.5 * (target_row[:, 1:2, :] + target_row[:, 2:3, :])

        log_rg_pred_1d = torch.log(pred_row[:, 0:1, :].clamp(min=self.eps)) - torch.log(g_pred_1d.clamp(min=self.eps))
        log_bg_pred_1d = torch.log(pred_row[:, 3:4, :].clamp(min=self.eps)) - torch.log(g_pred_1d.clamp(min=self.eps))
        log_rg_gt_1d = torch.log(target_row[:, 0:1, :].clamp(min=self.eps)) - torch.log(g_target_1d.clamp(min=self.eps))
        log_bg_gt_1d = torch.log(target_row[:, 3:4, :].clamp(min=self.eps)) - torch.log(g_target_1d.clamp(min=self.eps))
        loss_chrom_1d = F.l1_loss(log_rg_pred_1d, log_rg_gt_1d) + F.l1_loss(log_bg_pred_1d, log_bg_gt_1d)

        total_loss = (self.weight_wb_row * loss_wb_row +
                      self.weight_gr_gb * loss_gr_gb +
                      self.weight_chrom_2d * loss_chrom_2d +
                      self.weight_chrom_1d * loss_chrom_1d)
        return self.loss_weight * total_loss




