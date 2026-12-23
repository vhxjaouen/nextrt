"""Multi-scale pyramid construction for multi-slice SinGAN."""

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F


def compute_pyramid_scales(
    height: int,
    width: int,
    min_size: int = 25,
    max_size: int = 256,
    scale_factor_init: float = 0.75,
) -> Tuple[int, float, float]:
    """Compute `(stop_scale, scale1, effective_scale_factor)` matching SinGAN."""
    min_dim = min(height, width)
    max_dim = max(height, width)

    if min_dim <= min_size:
        return 0, 1.0, scale_factor_init

    scale1 = min(float(max_size) / float(max_dim), 1.0)
    scaled_min = max(1, int(round(min_dim * scale1)))
    if scaled_min <= min_size:
        return 0, scale1, scale_factor_init

    num_scales = math.ceil(math.log(min_size / float(min_dim), scale_factor_init)) + 1
    scale2stop = math.ceil(
        math.log(min(max_size, max_dim) / float(max_dim), scale_factor_init)
    )
    stop_scale = max(1, num_scales - scale2stop)
    eff_scale_factor = math.pow(min_size / float(scaled_min), 1.0 / float(stop_scale))
    return int(stop_scale), float(scale1), float(eff_scale_factor)


def resize_pyramid_tensor(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Bicubic anti-aliased resize of `(N, C, H, W)` tensor by `scale`."""
    new_h = max(1, int(round(x.shape[2] * scale)))
    new_w = max(1, int(round(x.shape[3] * scale)))
    if new_h == x.shape[2] and new_w == x.shape[3]:
        return x
    return F.interpolate(
        x, size=(new_h, new_w), mode="bicubic", align_corners=False, antialias=True
    ).clamp(-1.0, 1.0)


def build_reals_pyramid(
    planes_neg1_1: torch.Tensor,
    min_size: int = 25,
    max_size: int = 256,
    scale_factor_init: float = 0.75,
) -> Tuple[List[torch.Tensor], int, float]:
    """Build coarsest-to-finest multi-slice pyramid `[reals_0, ..., reals_stop_scale]`."""
    _, _, h, w = planes_neg1_1.shape
    stop_scale, scale1, eff_scale_factor = compute_pyramid_scales(
        h, w, min_size=min_size, max_size=max_size, scale_factor_init=scale_factor_init
    )
    base_real = resize_pyramid_tensor(planes_neg1_1, scale1)

    reals: List[torch.Tensor] = []
    for i in range(stop_scale + 1):
        scale = math.pow(eff_scale_factor, stop_scale - i)
        reals.append(resize_pyramid_tensor(base_real, scale))
    return reals, stop_scale, eff_scale_factor
