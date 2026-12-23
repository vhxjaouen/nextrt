"""Center-aligned (same-FOV) resampling, exact rational pad/crop, and 2D rotations.

Matches the exact coordinate convention of `resize` (v0.3.0) / `radifox-utils`:
voxel centers sit at integer indices `0, 1, ..., N-1`, with outer FOV boundaries
at `-0.5` and `N - 0.5`. Resampling preserves the physical FOV center, ensuring
zero sub-voxel drift between training degradation, test-time interpolation, and
NIfTI affine updates.
"""

from math import ceil, floor
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates, rotate as scipy_rotate


def _calc_same_fov_coords(
    old_shape: Sequence[int],
    dxyz: Sequence[float],
    target_shape: Optional[Sequence[int]] = None,
) -> Tuple[List[np.ndarray], Tuple[int, ...], Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    old_left = tuple(-0.5 for _ in old_shape)
    old_right = tuple(l + s for l, s in zip(old_left, old_shape))

    if target_shape is None:
        new_shape = tuple(max(1, int(round(s / d))) for s, d in zip(old_shape, dxyz))
    else:
        assert len(target_shape) == len(dxyz), (
            f"target_shape len ({len(target_shape)}) != dxyz len ({len(dxyz)})"
        )
        new_shape = tuple(int(s) for s in target_shape)

    old_size = [r - l for l, r in zip(old_left, old_right)]
    new_size = [s * d for s, d in zip(new_shape, dxyz)]
    size_diff = [(o - n) / 2.0 for o, n in zip(old_size, new_size)]

    new_left = tuple(l + sd for l, sd in zip(old_left, size_diff))
    new_right = tuple(r - sd for r, sd in zip(old_right, size_diff))

    coords = []
    for l, d, n in zip(new_left, dxyz, new_shape):
        # Exact length `n` avoids floating-point off-by-one from np.arange
        coords.append(l + d / 2.0 + np.arange(n, dtype=np.float64) * d)

    return coords, new_shape, (old_left, old_right)


def resize_numpy(
    image: np.ndarray,
    dxyz: Sequence[float],
    target_shape: Optional[Sequence[int]] = None,
    order: int = 3,
    mode: str = "nearest",
) -> np.ndarray:
    """Resize an N-D NumPy array using center-aligned same-FOV coordinates.

    Args:
        image: Input array of shape `(D1, ..., DN)`.
        dxyz: Sampling step along each axis (`< 1` upsamples, `> 1` downsamples).
        target_shape: Optional explicit output shape.
        order: B-spline interpolation order (`0` nearest, `1` linear, `3` cubic, `5` quintic).
        mode: Boundary mode for `scipy.ndimage.map_coordinates`.
    """
    assert len(image.shape) == len(dxyz), (
        f"image.ndim ({image.ndim}) != len(dxyz) ({len(dxyz)})"
    )
    coords_1d, new_shape, _ = _calc_same_fov_coords(image.shape, dxyz, target_shape)
    grid = np.meshgrid(*coords_1d, indexing="ij")
    flat_coords = np.array([g.ravel() for g in grid])
    out = map_coordinates(image, flat_coords, order=order, mode=mode)
    return out.reshape(new_shape).astype(image.dtype, copy=False)


def resize_torch(
    image: torch.Tensor,
    dxyz: Sequence[float],
    target_shape: Optional[Sequence[int]] = None,
    order: int = 3,
) -> torch.Tensor:
    """Resize a 4D `(B, C, H, W)` or 5D `(B, C, D, H, W)` PyTorch tensor (same-FOV).

    Supports differentiable resizing via `F.grid_sample` with border padding.
    For 5D tensors, `order=3` falls back to `bilinear` (trilinear) since PyTorch
    only implements bicubic grid sampling in 2D.
    """
    assert image.ndim == len(dxyz) + 2, (
        f"Expected tensor of ndim {len(dxyz) + 2}, got {image.ndim}"
    )
    spatial_shape = image.shape[2:]
    coords_1d, _, (old_left, old_right) = _calc_same_fov_coords(
        spatial_shape, dxyz, target_shape
    )

    mode_map = {0: "nearest", 1: "bilinear", 3: "bicubic"}
    if order not in mode_map:
        mode = "bicubic" if image.ndim == 4 else "bilinear"
    else:
        mode = mode_map[order]
    if image.ndim == 5 and mode == "bicubic":
        mode = "bilinear"

    norm_coords = []
    for c, l, r in zip(coords_1d, old_left, old_right):
        span = (r - l) - 1.0  # equals old_dim - 1
        if span <= 0:
            nc = torch.zeros(len(c), dtype=image.dtype, device=image.device)
        else:
            nc = torch.as_tensor(c / span * 2.0 - 1.0, dtype=image.dtype, device=image.device)
        norm_coords.append(nc)

    mesh = torch.meshgrid(*norm_coords, indexing="ij")
    # grid_sample expects coordinates in reversed spatial order (W, H[, D])
    grid_parts = [m[None, ..., None] for m in reversed(mesh)]
    grid = torch.cat(grid_parts, dim=-1)
    repeats = [image.shape[0]] + [1] * (grid.ndim - 1)
    grid = grid.repeat(*repeats)

    return F.grid_sample(
        image,
        grid,
        mode=mode,
        align_corners=True,
        padding_mode="border",
    )


def alias_array(
    img: np.ndarray,
    k: float,
    axis: int = 0,
    down_order: int = 3,
    up_order: int = 3,
) -> np.ndarray:
    """Downsample then upsample back to exact `img.shape` along `axis` (same-FOV)."""
    dxyz_down = [1.0] * img.ndim
    dxyz_down[axis] = float(k)
    dxyz_up = [1.0] * img.ndim
    dxyz_up[axis] = 1.0 / float(k)

    img_ds = resize_numpy(img, dxyz=dxyz_down, order=down_order)
    img_us = resize_numpy(img_ds, dxyz=dxyz_up, target_shape=img.shape, order=up_order)
    return img_us


def alias_tensor(
    img: torch.Tensor,
    k: float,
    axis: int = 0,
    down_order: int = 3,
    up_order: int = 3,
) -> torch.Tensor:
    """Downsample then upsample a `(B, C, H, W)` tensor back to exact spatial shape."""
    n_spatial = img.ndim - 2
    dxyz_down = [1.0] * n_spatial
    dxyz_down[axis] = float(k)
    dxyz_up = [1.0] * n_spatial
    dxyz_up[axis] = 1.0 / float(k)

    img_ds = resize_torch(img, dxyz=dxyz_down, order=down_order)
    img_us = resize_torch(img_ds, dxyz=dxyz_up, target_shape=img.shape[2:], order=up_order)
    return img_us


# =============================================================================
# Mathematically exact rational pad/crop for LR-grid pixel-shuffle (from v4.0.9)
# =============================================================================


def ideal_size(n_slices: int, scale: float) -> int:
    """Target size under same-FOV `resize`."""
    return int(round(n_slices * scale))


def projected_size(n_slices: int, p: int, scale: float) -> int:
    """Projected size after padding by `p`, fractional resize, pixel-shuffle, and crop."""
    a = floor(scale)
    scale_tilde = scale / a
    return int(round((n_slices + p) * scale_tilde)) * a - int(round(p * scale))


def calc_dims_to_crop(p: int, scale: float) -> int:
    return int(round(p * scale))


def calc_dims_to_pad(m: int, s: float, max_iter: int = 1000) -> int:
    """Find minimal non-negative padding `p` so `projected_size(m, p, s) == ideal_size(m, s)`."""
    if s <= 1.0:
        return 0
    a = floor(s)
    b = s - a
    if abs(b) < 1e-8:
        return 0

    # Analytic search (v4.0.9) with safe iterative fallback
    epsilon = 1e-8
    if s > 2.0:
        i_lb = round(m * s) / a - m - 1.0 / (2.0 * a)
        for i_candidate in (ceil(i_lb), ceil(i_lb + epsilon)):
            p_lb = a * i_candidate / b - 1.0 / (2.0 * b) + a * m / b - round(s * m) / b
            for p_candidate in (ceil(max(p_lb, 0.0)), ceil(max(p_lb + epsilon, 0.0))):
                if projected_size(m, p_candidate, s) == ideal_size(m, s):
                    return int(p_candidate)

    for p in range(max_iter):
        if projected_size(m, p, s) == ideal_size(m, s):
            return p
    return 0


# =============================================================================
# Padding / Cropping & Rotations
# =============================================================================


def target_pad(
    img: np.ndarray,
    target_shape: Sequence[int],
    mode: str = "edge",
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Symmetrically pad `img` to `target_shape` along each axis."""
    pads: List[Tuple[int, int]] = []
    for cur, tgt in zip(img.shape, target_shape):
        diff = max(0, int(tgt) - int(cur))
        before = diff // 2
        after = diff - before
        pads.append((before, after))
    if mode == "zero":
        padded = np.pad(img, pads, mode="constant", constant_values=0)
    else:
        padded = np.pad(img, pads, mode=mode)
    return padded, pads


def target_crop(img: np.ndarray, pads: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Invert `target_pad` by cropping `(before, after)` from each axis."""
    slices = []
    for before, after in pads:
        st = before if before != 0 else None
        en = -after if after != 0 else None
        slices.append(slice(st, en))
    return img[tuple(slices)]


def rotate_vol_2d_numpy(
    vol: np.ndarray,
    angle: float,
    order: int = 3,
    mode: str = "nearest",
) -> np.ndarray:
    """Rotate a 3D volume `(H, W, D)` (or 4D `(H, W, D, C)`) in-plane along axes `(0, 1)`.

    Uses exact `np.rot90` for multiples of 90 degrees to avoid interpolation error.
    """
    ang = angle % 360
    if np.isclose(ang, 0.0) or np.isclose(ang, 360.0):
        return vol
    if np.isclose(ang, 90.0):
        return np.rot90(vol, k=1, axes=(0, 1)).copy()
    if np.isclose(ang, 180.0):
        return np.rot90(vol, k=2, axes=(0, 1)).copy()
    if np.isclose(ang, 270.0):
        return np.rot90(vol, k=3, axes=(0, 1)).copy()

    return scipy_rotate(
        vol, angle=angle, axes=(0, 1), reshape=False, order=order, mode=mode
    )


def rotate_vol_2d_torch(vol: torch.Tensor, angle: float) -> torch.Tensor:
    """Exact 90-degree rotation on `(H, W, ...)` tensor along dims `(0, 1)`."""
    ang = angle % 360
    if np.isclose(ang, 0.0) or np.isclose(ang, 360.0):
        return vol
    if np.isclose(ang, 90.0):
        return torch.rot90(vol, k=1, dims=(0, 1))
    if np.isclose(ang, 180.0):
        return torch.rot90(vol, k=2, dims=(0, 1))
    if np.isclose(ang, 270.0):
        return torch.rot90(vol, k=3, dims=(0, 1))
    raise ValueError(f"rotate_vol_2d_torch only supports multiples of 90 deg, got {angle}.")
