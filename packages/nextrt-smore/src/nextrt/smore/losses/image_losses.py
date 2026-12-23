"""Pixel, gradient/edge, NGF, and multi-scale SSIM image losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.filters import Sobel, SpatialGradient
from kornia.losses import MS_SSIMLoss as _KorniaMSSSIMLoss
from kornia.losses import SSIMLoss as _KorniaSSIMLoss

from ..physics.resample import alias_tensor


_SOBEL = Sobel()
_SPATIAL_GRAD = SpatialGradient()


def l1_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(y_pred, y_true, reduction="mean")


def l2_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(y_pred, y_true, reduction="mean")


def sobel_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(_SOBEL(y_pred) - _SOBEL(y_true)))


def ngf_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    alpha: float = 0.1,
    variant: str = "standard",
) -> torch.Tensor:
    """Normalized Gradient Fields (NGF) loss for contrast-invariant edge alignment."""
    grad_pred = _SPATIAL_GRAD(y_pred.float())
    grad_true = _SPATIAL_GRAD(y_true.float())

    gx_p, gy_p = grad_pred[:, :, 0], grad_pred[:, :, 1]
    gx_t, gy_t = grad_true[:, :, 0], grad_true[:, :, 1]

    if variant == "leclerc":
        mag_p = torch.sqrt(gx_p**2 + gy_p**2 + 1e-12)
        mag_t = torch.sqrt(gx_t**2 + gy_t**2 + 1e-12)
        w_p = 1.0 / (1.0 + (mag_p / alpha) ** 2)
        w_t = 1.0 / (1.0 + (mag_t / alpha) ** 2)
        dot = gx_p * w_p * gx_t * w_t + gy_p * w_p * gy_t * w_t
    else:
        mag_p = torch.sqrt(gx_p**2 + gy_p**2 + alpha**2)
        mag_t = torch.sqrt(gx_t**2 + gy_t**2 + alpha**2)
        dot = (gx_p / mag_p) * (gx_t / mag_t) + (gy_p / mag_p) * (gy_t / mag_t)

    return torch.mean(1.0 - 0.5 * (dot**2))


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None, :, :]


def _ssim_components(
    x: torch.Tensor, y: torch.Tensor, window: torch.Tensor, data_range: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ch = x.shape[1]
    win = window.expand(ch, 1, -1, -1)
    pad = window.shape[-1] // 2

    mu_x = F.conv2d(x, win, padding=pad, groups=ch)
    mu_y = F.conv2d(y, win, padding=pad, groups=ch)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, win, padding=pad, groups=ch) - mu_x2
    sigma_y2 = F.conv2d(y * y, win, padding=pad, groups=ch) - mu_y2
    sigma_xy = F.conv2d(x * y, win, padding=pad, groups=ch) - mu_xy

    cs = (2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2).clamp(min=1e-8)
    ssim = ((2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1).clamp(min=1e-8)) * cs
    return ssim.mean(), cs.clamp(min=1e-6).mean()


def ms_ssim_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Self-contained multi-scale SSIM loss (adapts levels safely to patch size)."""
    x = y_pred.float()
    y = y_true.float()
    win_size = min(11, x.shape[-2], x.shape[-1])
    if win_size % 2 == 0:
        win_size = max(3, win_size - 1)
    window = _gaussian_window(win_size, 1.5, x.device, x.dtype)

    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    # Limit scales so spatial dims stay >= win_size
    max_levels = 1
    h, w = x.shape[-2], x.shape[-1]
    while max_levels < len(weights) and min(h // 2, w // 2) >= win_size:
        h //= 2
        w //= 2
        max_levels += 1

    use_weights = torch.tensor(weights[:max_levels], device=x.device, dtype=x.dtype)
    use_weights = use_weights / use_weights.sum()

    mcs_list = []
    ssim_val = torch.tensor(1.0, device=x.device, dtype=x.dtype)
    for lvl in range(max_levels):
        ssim_val, cs_val = _ssim_components(x, y, window, data_range=data_range)
        mcs_list.append(cs_val)
        if lvl < max_levels - 1:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            y = F.avg_pool2d(y, kernel_size=2, stride=2)

    if max_levels == 1:
        return 1.0 - ssim_val

    mcs_tensor = torch.stack(mcs_list[:-1])
    prod = torch.prod(mcs_tensor ** use_weights[:-1]) * (ssim_val.clamp(min=1e-6) ** use_weights[-1])
    return 1.0 - prod


def fft_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """2D log-magnitude Fourier spectrum L1 loss targeting attenuated mid/high frequencies."""
    with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
        fp = torch.fft.rfft2(y_pred.float(), norm="ortho")
        ft = torch.fft.rfft2(y_true.float(), norm="ortho")
        return F.l1_loss(torch.log1p(torch.abs(fp)), torch.log1p(torch.abs(ft)))


class KorniaSSIMLoss(nn.Module):
    """AMP-safe wrapper around `kornia.losses.SSIMLoss` for 1-channel medical images."""

    def __init__(self, window_size: int = 11, max_val: float = 1.0):
        super().__init__()
        self.ssim = _KorniaSSIMLoss(window_size=window_size, max_val=max_val, reduction="mean")

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            return self.ssim(y_pred.float(), y_true.float())


class KorniaL1MSSIMLoss(nn.Module):
    """Zhao et al. (2017) combined L1 + MS-SSIM via `kornia.losses.MS_SSIMLoss`.

    Expands 1-channel medical images to 3 channels internally so Kornia's 3-channel
    filter bank does not cube single-channel SSIM terms, and sets `compensation=1.0`
    so the loss stays cleanly bounded in `[0, 1]`.
    """

    def __init__(
        self,
        alpha: float = 0.84,
        data_range: float = 1.0,
        sigmas: tuple = (0.5, 1.0, 2.0, 4.0, 8.0),
    ):
        super().__init__()
        self.loss_fn = _KorniaMSSSIMLoss(
            sigmas=sigmas,
            data_range=data_range,
            alpha=alpha,
            compensation=1.0,
            reduction="mean",
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            x = y_pred.float()
            y = y_true.float()
            if x.shape[1] == 1:
                x = x.expand(-1, 3, -1, -1)
                y = y.expand(-1, 3, -1, -1)
            return self.loss_fn(x, y)


def forward_degrade_patch(
    x: torch.Tensor,
    blur_kernel: torch.Tensor,
    slice_separation: float,
    interp_order: int = 3,
) -> torch.Tensor:
    """Exact differentiable forward degradation A(x) along dim 2 (PSF blur + FOV-aligned alias).

    Uses replicate padding for the 1D PSF convolution (avoiding border darkening) and
    center-aligned `alias_tensor` (via differentiable `F.grid_sample`) so gradients flow
    cleanly through the exact scanner physics operator in float32.
    """
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        k = blur_kernel.to(device=xf.device, dtype=torch.float32)
        L = int(k.shape[2])
        pad_top = (L - 1) // 2
        pad_bot = L - 1 - pad_top
        ch = xf.shape[1]
        if ch > 1:
            k = k.expand(ch, 1, L, 1)
        x_pad = F.pad(xf, (0, 0, pad_top, pad_bot), mode="replicate")
        x_blur = F.conv2d(x_pad, k, groups=ch)
        return alias_tensor(
            x_blur,
            k=float(slice_separation),
            axis=0,
            down_order=interp_order,
            up_order=interp_order,
        )


def physics_cycle_loss(
    y_pred: torch.Tensor,
    y_meas: torch.Tensor,
    blur_kernel: torch.Tensor,
    slice_separation: float,
    interp_order: int = 3,
) -> torch.Tensor:
    """Forward-model cycle consistency ||A(y_pred) - y_meas||_1 on the valid interior.

    Evaluates L1 strictly inside `[..., margin:-margin, :]` (excluding PSF half-width border
    rows) so patch-boundary replicate padding never introduces bias against real crops.
    """
    with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
        rec = forward_degrade_patch(
            y_pred,
            blur_kernel=blur_kernel,
            slice_separation=slice_separation,
            interp_order=interp_order,
        )
        ym = y_meas.float()
        h = int(rec.shape[2])
        pad_half = int(blur_kernel.shape[2]) // 2
        margin = min(pad_half + 1, max(0, h // 6))
        if margin > 0 and h - 2 * margin >= 8:
            rec = rec[:, :, margin : h - margin, :]
            ym = ym[:, :, margin : h - margin, :]
        return F.l1_loss(rec, ym, reduction="mean")


class DirectionalS2Loss(nn.Module):
    """Directional 1D Vu & Chandler S2 local-TV histogram (CDF) matching along dim 2.

    Matches the sharpness distribution along the blurred through-plane axis (`dim=2`)
    of super-resolved sagittal/coronal patches against the HR in-plane gradient
    distribution along `dim=2` of axial HR patches. Uses batch-pooled CDF matching
    with robust 99th-percentile target scaling so individual patch anatomy differences
    average out cleanly.
    """

    def __init__(
        self,
        neighborhood_size: int = 2,
        pool_power: float = 4.0,
        robust_percentile: float = 0.99,
        max_num_samples: int = 65536,
    ):
        super().__init__()
        self.neighborhood_size = int(neighborhood_size)
        self.pool_power = float(pool_power)
        self.robust_percentile = float(robust_percentile)
        self.max_num_samples = int(max_num_samples)

    def _s2_map_1d(self, x: torch.Tensor) -> torch.Tensor:
        # Reflection-appended 1D gradient along dim=2 (blurred Z / reference HR axis)
        xf = x.float()
        if xf.shape[2] > 1:
            x_ext = torch.cat([xf, xf[:, :, -2:-1, :]], dim=2)
            grad = torch.abs(x_ext[:, :, 1:, :] - x_ext[:, :, :-1, :])
        else:
            grad = torch.zeros_like(xf)

        k = self.neighborhood_size
        if k > 1 and grad.shape[2] >= k:
            g_pad = F.pad(grad, (0, 0, 0, k - 1), mode="reflect")
            # 1D Lp-pool along dim=2 using avg_pool2d (numerically stable with eps)
            g_p = torch.pow(g_pad.clamp(min=0.0) + 1e-8, self.pool_power)
            pooled = F.avg_pool2d(g_p, kernel_size=(k, 1), stride=1)
            return torch.pow(pooled * float(k), 1.0 / self.pool_power)
        return grad

    def forward(self, pred_tp: torch.Tensor, ref_hr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_tp.device.type, enabled=False):
            s_pred = self._s2_map_1d(pred_tp).reshape(-1)
            with torch.no_grad():
                s_ref = self._s2_map_1d(ref_hr).reshape(-1)

            # Match sample counts via uniform stride subsampling if needed
            n_target = min(int(s_pred.numel()), int(s_ref.numel()), self.max_num_samples)
            if n_target < 16:
                return torch.zeros((), device=pred_tp.device, dtype=torch.float32)

            if s_pred.numel() > n_target:
                idx_p = torch.linspace(0, s_pred.numel() - 1, n_target, device=s_pred.device).long()
                s_pred = s_pred[idx_p]
            if s_ref.numel() > n_target:
                idx_r = torch.linspace(0, s_ref.numel() - 1, n_target, device=s_ref.device).long()
                s_ref = s_ref[idx_r]

            p_sorted, _ = torch.sort(s_pred)
            r_sorted, _ = torch.sort(s_ref)

            k_idx = min(int(n_target * self.robust_percentile), n_target - 1)
            scale = r_sorted[k_idx].detach().clamp(min=1e-4)
            return F.l1_loss(p_sorted / scale, r_sorted / scale, reduction="mean")
