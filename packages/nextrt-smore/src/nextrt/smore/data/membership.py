"""Label remapping, one-hot membership conversion, and inverse-frequency class weights."""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def index_labels(lbl: np.ndarray) -> Dict[int, int]:
    """Map arbitrary sorted integer labels (e.g. `{0, 4, 11, 23}`) to `{0, 1, ..., C-1}`."""
    unique_vals = np.unique(lbl.astype(np.int64))
    return {int(v): i for i, v in enumerate(unique_vals)}


def apply_relabel(lbl: np.ndarray, label_map: Dict[int, int]) -> np.ndarray:
    """Apply integer `{src: dst}` mapping to a label volume."""
    out = np.zeros_like(lbl, dtype=np.int32)
    for src, dst in label_map.items():
        out[lbl == src] = int(dst)
    return out


def invmap_labels(lbl: np.ndarray, label_map: Dict[int, int]) -> np.ndarray:
    """Invert `index_labels` mapping back to original integer label IDs."""
    inv_map = {dst: src for src, dst in label_map.items()}
    return apply_relabel(lbl, inv_map)


def compute_class_weights(lbl_indexed, n_classes: int) -> np.ndarray:
    """Compute log inverse-frequency class weights clamped to >= 1.0 (supports 1 or multiple volumes)."""
    vols = lbl_indexed if isinstance(lbl_indexed, (list, tuple)) else [lbl_indexed]
    counts = np.zeros(n_classes, dtype=np.float64)
    for v in vols:
        counts += np.bincount(v.ravel().astype(np.int64), minlength=n_classes).astype(np.float64)
    max_count = max(float(counts.max()), 1.0)
    weights = np.ones(n_classes, dtype=np.float32)
    for c in range(n_classes):
        if counts[c] > 0:
            w = float(np.log(max_count / counts[c]))
            weights[c] = max(w, 1.0)
        else:
            weights[c] = 1.0
    return weights


def lbl_to_membership_numpy(lbl: np.ndarray, n_classes: int) -> np.ndarray:
    """Convert integer label array `(*shape)` to one-hot float32 `(*shape, n_classes)`."""
    lbl_int = np.clip(lbl.astype(np.int64), 0, n_classes - 1)
    return np.eye(n_classes, dtype=np.float32)[lbl_int]


def lbl_to_membership_torch(lbl: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Convert integer label tensor `(H, W)` or `(B, H, W)` to float32 channels-first one-hot."""
    if lbl.ndim == 2:
        oh = F.one_hot(lbl.long().clamp(0, n_classes - 1), num_classes=n_classes)
        return oh.permute(2, 0, 1).float()
    if lbl.ndim == 3:
        oh = F.one_hot(lbl.long().clamp(0, n_classes - 1), num_classes=n_classes)
        return oh.permute(0, 3, 1, 2).float()
    raise ValueError(f"Expected 2D or 3D integer label tensor, got shape {lbl.shape}")


def membership_to_lbl_numpy(membership: np.ndarray, channel_axis: int = -1) -> np.ndarray:
    """Convert soft probability / membership array to integer class labels via argmax."""
    return np.argmax(membership, axis=channel_axis).astype(np.int32)
