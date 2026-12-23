"""Gradient-weighted and hybrid label-balanced patch center sampling."""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


def _gradient_weighted_centers(
    vol: np.ndarray,
    patch_hw: Tuple[int, int],
    n_centers: int,
    weighted: bool = True,
) -> np.ndarray:
    """Sample `(n_centers, 3)` valid interior `(x, y, z)` patch centers from `(H, W, D)`."""
    h, w, d = vol.shape
    half_h = patch_hw[0] // 2
    half_w = patch_hw[1] // 2
    lo_h, hi_h = half_h, max(half_h + 1, h - (patch_hw[0] - half_h))
    lo_w, hi_w = half_w, max(half_w + 1, w - (patch_hw[1] - half_w))

    if not weighted or hi_h <= lo_h or hi_w <= lo_w:
        xs = np.random.randint(lo_h, max(lo_h + 1, hi_h), size=n_centers)
        ys = np.random.randint(lo_w, max(lo_w + 1, hi_w), size=n_centers)
        zs = np.random.randint(0, d, size=n_centers)
        return np.stack([xs, ys, zs], axis=1)

    smooth = gaussian_filter(vol.astype(np.float32), sigma=1.0)
    grads = np.gradient(smooth)
    grad_mag = np.sum([np.sqrt(np.abs(g)) for g in grads], axis=0)

    # Zero out invalid border regions
    grad_mag[:lo_h, :, :] = 0.0
    grad_mag[hi_h:, :, :] = 0.0
    grad_mag[:, :lo_w, :] = 0.0
    grad_mag[:, hi_w:, :] = 0.0

    total = float(grad_mag.sum())
    if total <= 1e-12:
        xs = np.random.randint(lo_h, hi_h, size=n_centers)
        ys = np.random.randint(lo_w, hi_w, size=n_centers)
        zs = np.random.randint(0, d, size=n_centers)
        return np.stack([xs, ys, zs], axis=1)

    # Factorized marginal sampling (fast & memory-light on large 3D volumes, like smore v4)
    p_x = grad_mag.sum(axis=(1, 2))
    p_y = grad_mag.sum(axis=(0, 2))
    p_z = grad_mag.sum(axis=(0, 1))
    p_x = p_x / p_x.sum()
    p_y = p_y / p_y.sum()
    p_z = p_z / p_z.sum()

    xs = np.random.choice(h, size=n_centers, p=p_x)
    ys = np.random.choice(w, size=n_centers, p=p_y)
    zs = np.random.choice(d, size=n_centers, p=p_z)
    return np.stack([xs, ys, zs], axis=1)


def _label_balanced_centers(
    vol: np.ndarray,
    lbl: np.ndarray,
    patch_hw: Tuple[int, int],
    n_centers: int,
    weighted_bg: bool = True,
    fg_fraction: float = 0.65,
) -> np.ndarray:
    """Mix class-balanced foreground centers with gradient-weighted image centers."""
    h, w, d = vol.shape
    half_h = patch_hw[0] // 2
    half_w = patch_hw[1] // 2
    lo_h, hi_h = half_h, max(half_h + 1, h - (patch_hw[0] - half_h))
    lo_w, hi_w = half_w, max(half_w + 1, w - (patch_hw[1] - half_w))

    # Collect interior coordinates for each foreground class (> 0)
    interior_lbl = lbl[lo_h:hi_h, lo_w:hi_w, :]
    fg_classes = [int(c) for c in np.unique(interior_lbl) if int(c) > 0]

    if not fg_classes:
        return _gradient_weighted_centers(vol, patch_hw, n_centers, weighted=weighted_bg)

    n_fg = int(round(n_centers * fg_fraction))
    n_bg = n_centers - n_fg

    fg_coords_per_class = {}
    for c in fg_classes:
        coords = np.argwhere(interior_lbl == c)
        if len(coords) > 0:
            coords[:, 0] += lo_h
            coords[:, 1] += lo_w
            fg_coords_per_class[c] = coords

    valid_classes = list(fg_coords_per_class.keys())
    if not valid_classes:
        return _gradient_weighted_centers(vol, patch_hw, n_centers, weighted=weighted_bg)

    chosen_classes = np.random.choice(valid_classes, size=n_fg)
    fg_centers = np.empty((n_fg, 3), dtype=np.int64)
    for c in valid_classes:
        mask = chosen_classes == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        pool = fg_coords_per_class[c]
        idx = np.random.randint(0, len(pool), size=cnt)
        fg_centers[mask] = pool[idx]

    bg_centers = _gradient_weighted_centers(vol, patch_hw, n_bg, weighted=weighted_bg)
    all_centers = np.concatenate([fg_centers, bg_centers], axis=0)
    np.random.shuffle(all_centers)
    return all_centers


def build_patch_centers(
    vols: Sequence[np.ndarray],
    patch_hw: Tuple[int, int],
    n_patches: int,
    weighted: bool = True,
    lbls: Optional[Sequence[np.ndarray]] = None,
) -> List[Tuple[int, int, int, int]]:
    """Generate shuffled `(rot_idx, x, y, z)` center tuples across rotated volumes."""
    n_vols = len(vols)
    rot_choices = np.random.randint(0, n_vols, size=n_patches)
    centers: List[Tuple[int, int, int, int]] = []

    for r_idx, vol in enumerate(vols):
        count = int(np.sum(rot_choices == r_idx))
        if count == 0:
            continue
        if lbls is not None:
            pts = _label_balanced_centers(vol, lbls[r_idx], patch_hw, count, weighted_bg=weighted)
        else:
            pts = _gradient_weighted_centers(vol, patch_hw, count, weighted=weighted)
        centers.extend((r_idx, int(x), int(y), int(z)) for x, y, z in pts)

    np.random.shuffle(centers)
    return centers
