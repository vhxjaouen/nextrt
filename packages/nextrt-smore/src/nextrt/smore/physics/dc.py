"""Iterative Back-Projection Data Consistency (DC) enforcing exact forward physics A(x) = y."""

from typing import Optional

import numpy as np
import torch
from scipy.ndimage import convolve1d

from .io import lr_axis_to_z, z_axis_to_lr_axis
from .resample import resize_numpy


def backproject_dc(
    sr_vol: np.ndarray,
    lr_vol: np.ndarray,
    blur_kernel: torch.Tensor,
    lr_axis: int,
    slice_separation: float,
    n_iters: int = 5,
    step_size: float = 1.0,
    order: int = 3,
    clamp_floor: Optional[float] = None,
    clamp_ceil: Optional[float] = None,
) -> np.ndarray:
    """Project `sr_vol` onto the measurement-consistent subspace `A(x) = lr_vol`.

    Forward model: `A(x) = resize(convolve1d(x, k, axis=z), (1, 1, slice_separation))`
    Adjoint:       `A^T(r) = convolve1d(resize(r, (1, 1, 1/slice_separation)), k[::-1], axis=z)`

    Prevents drift/hallucination across iSMORE iterations and adversarial refinement while
    preserving all high-frequency null-space details predicted by the network.
    """
    if n_iters <= 0:
        return sr_vol

    k_np = blur_kernel.detach().cpu().squeeze().numpy().astype(np.float64)
    k_np = k_np / np.sum(k_np)
    k_rev = k_np[::-1].copy()

    x = lr_axis_to_z(sr_vol.astype(np.float64, copy=True), lr_axis)
    y = lr_axis_to_z(lr_vol.astype(np.float64, copy=False), lr_axis)

    if x.shape[:2] != y.shape[:2]:
        # Skip DC if in-plane k-space reduction altered in-plane shape
        return sr_vol

    for _ in range(int(n_iters)):
        ax = resize_numpy(
            convolve1d(x, k_np, axis=2, mode="nearest"),
            (1.0, 1.0, float(slice_separation)),
            target_shape=y.shape,
            order=order,
        )
        res = y - ax
        grad = convolve1d(
            resize_numpy(res, (1.0, 1.0, 1.0 / float(slice_separation)), target_shape=x.shape, order=order),
            k_rev,
            axis=2,
            mode="nearest",
        )
        x = x + float(step_size) * grad
        if clamp_floor is not None:
            x = np.maximum(x, float(clamp_floor))
        if clamp_ceil is not None:
            x = np.minimum(x, float(clamp_ceil))

    return z_axis_to_lr_axis(x.astype(np.float32), lr_axis)
