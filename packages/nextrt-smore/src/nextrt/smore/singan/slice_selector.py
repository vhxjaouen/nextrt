"""HR in-plane slice selection and external support-volume alignment for SinGAN-MDF."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch

from ..config import SinGANConfig
from ..physics.io import lr_axis_to_z, normalize
from ..physics.resample import resize_numpy


def select_hr_slices(
    vol_z: np.ndarray,
    n_slices: int = 8,
    slice_indices: Optional[Sequence[int]] = None,
    strategy: str = "gradient",
) -> List[np.ndarray]:
    """Select representative 2D HR in-plane slices `(H, W)` from a `(H, W, D)` volume."""
    depth = vol_z.shape[2]
    if slice_indices is not None and len(slice_indices) > 0:
        valid = [int(i) for i in slice_indices if 0 <= int(i) < depth]
        if not valid:
            raise ValueError(f"None of slice_indices={slice_indices} are in [0, {depth}).")
        return [vol_z[:, :, i].astype(np.float32) for i in valid]

    # Identify non-empty slices
    stds = np.array([float(vol_z[:, :, z].std()) for z in range(depth)])
    non_empty = np.where(stds > 1e-6)[0]
    if len(non_empty) == 0:
        non_empty = np.arange(depth)

    k = min(int(n_slices), len(non_empty))

    if strategy == "uniform":
        picks = np.linspace(0, len(non_empty) - 1, num=k, dtype=int)
        chosen = [int(non_empty[p]) for p in picks]
    elif strategy == "gradient":
        scores = []
        for z in non_empty:
            sl = vol_z[:, :, z]
            gx = np.abs(np.diff(sl, axis=0)).mean() if sl.shape[0] > 1 else 0.0
            gy = np.abs(np.diff(sl, axis=1)).mean() if sl.shape[1] > 1 else 0.0
            scores.append(gx + gy)
        top_order = np.argsort(scores)[::-1][:k]
        chosen = sorted(int(non_empty[idx]) for idx in top_order)
    else:
        raise ValueError(f"Unknown slice selection strategy '{strategy}'. Use 'gradient' or 'uniform'.")

    return [vol_z[:, :, z].astype(np.float32) for z in chosen]


def _center_crop_or_pad_2d(sl: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Center-crop or edge-pad a 2D slice `(H, W)` to `target_hw`."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    h, w = sl.shape
    out = sl
    if h < th or w < tw:
        ph_b = max(0, (th - h) // 2)
        ph_a = max(0, th - h - ph_b)
        pw_b = max(0, (tw - w) // 2)
        pw_a = max(0, tw - w - pw_b)
        out = np.pad(out, ((ph_b, ph_a), (pw_b, pw_a)), mode="edge")
        h, w = out.shape
    if h > th or w > tw:
        sh = (h - th) // 2
        sw = (w - tw) // 2
        out = out[sh : sh + th, sw : sw + tw]
    return out.astype(np.float32, copy=False)


def _load_support_planes(
    support_fpath: str,
    target_inplane_res: Tuple[float, float],
    n_slices: int,
    strategy: str,
    match_target_spacing: bool,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> List[np.ndarray]:
    """Load HR 2D planes from an external 2D or 3D NIfTI support volume."""
    obj = nib.load(str(support_fpath))
    data = obj.get_fdata(dtype=np.float32)
    zooms = tuple(float(v) for v in obj.header.get_zooms()[: data.ndim])

    data, _, _ = normalize(data, a=0.0, b=1.0, clip_min=clip_min, clip_max=clip_max)

    if data.ndim == 2:
        planes = [data]
        inplane_zooms = (zooms[0], zooms[1])
    elif data.ndim == 3:
        # Choose the highest-resolution plane (through-plane = max zoom, or axis 2 if isotropic)
        lr_axis = int(np.argmax(zooms))
        vol_z = lr_axis_to_z(data, lr_axis)
        inplane_axes = [i for i in range(3) if i != lr_axis]
        inplane_zooms = (zooms[inplane_axes[0]], zooms[inplane_axes[1]])
        planes = select_hr_slices(vol_z, n_slices=n_slices, strategy=strategy)
    else:
        raise ValueError(f"Support volume {support_fpath} must be 2D or 3D, got shape {data.shape}")

    if match_target_spacing:
        # Resample support planes to match target HR physical spacing (mm)
        dx = target_inplane_res[0] / max(inplane_zooms[0], 1e-6)
        dy = target_inplane_res[1] / max(inplane_zooms[1], 1e-6)
        if not (np.isclose(dx, 1.0, atol=1e-2) and np.isclose(dy, 1.0, atol=1e-2)):
            planes = [resize_numpy(sl, (dx, dy), order=3) for sl in planes]

    return planes


def collect_training_planes(
    target_vol_z: Optional[np.ndarray],
    target_inplane_res: Tuple[float, float],
    cfg: SinGANConfig,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> torch.Tensor:
    """Collect HR in-plane slices from target and/or external support volume(s).

    Returns:
        Tensor of shape `(N_planes, 1, H, W)` normalized strictly to `[-1, 1]`.
    """
    planes: List[np.ndarray] = []

    if cfg.include_target and target_vol_z is not None:
        planes.extend(
            select_hr_slices(
                target_vol_z,
                n_slices=cfg.n_slices,
                slice_indices=cfg.slice_indices,
                strategy=cfg.slice_selection,
            )
        )

    for support_fpath in cfg.support_fpaths:
        if not Path(support_fpath).exists():
            raise FileNotFoundError(f"SinGAN support volume not found: {support_fpath}")
        planes.extend(
            _load_support_planes(
                support_fpath=support_fpath,
                target_inplane_res=target_inplane_res,
                n_slices=cfg.n_slices,
                strategy=cfg.slice_selection,
                match_target_spacing=cfg.match_target_spacing,
                clip_min=clip_min,
                clip_max=clip_max,
            )
        )

    if not planes:
        raise ValueError(
            "No HR planes collected for SinGAN training. Provide a target volume with "
            "`include_target=True` or at least one `--mdf-support-fpath`."
        )

    # Align all planes to a common 2D canvas (reference = first plane's shape)
    ref_hw = planes[0].shape
    aligned = [_center_crop_or_pad_2d(sl, ref_hw) for sl in planes]

    # Stack to (N, 1, H, W) in [0, 1] and map strictly to [-1, 1] for SinGAN
    arr = np.stack(aligned, axis=0)[:, None, :, :]
    arr = np.clip(arr, 0.0, 1.0)
    arr_neg1_1 = (arr * 2.0) - 1.0
    return torch.from_numpy(arr_neg1_1.astype(np.float32))
