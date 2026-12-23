"""Multi-volume thin-slice support dataset for 2D and 2.5D Hybrid SMORE training.

Loads 1 or more thin-slice / isotropic HR support volumes (or in-memory isotropic volumes),
matches their physical resolution to the target scan's HR in-plane spacing, and samples
2D slices or 2.5D multi-slice slabs `(in_slices, H, W)` degraded on-the-fly with the
target scan's exact PSF and slice separation.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..physics.blur import calc_extended_patch_size
from ..physics.io import lr_axis_to_z, normalize
from ..physics.resample import alias_tensor, resize_numpy, resize_torch, target_pad
from .sampling import build_patch_centers


def _prepare_support_orientations(
    vol: np.ndarray,
    zooms: Tuple[float, float, float],
    target_inplane_mm: float,
    match_spacing: bool = True,
    all_planes: bool = True,
) -> List[np.ndarray]:
    """Orient a support volume into 1 or 3 `(H_hr, W_hr, D_stack)` views matched to `target_inplane_mm`."""
    z_min, z_max = min(zooms), max(zooms)
    is_isotropic = (z_max / max(z_min, 1e-6)) <= 1.25

    if match_spacing:
        scales = tuple(target_inplane_mm / max(float(z), 1e-6) for z in zooms)
        if not all(np.isclose(s, 1.0, atol=0.05) for s in scales):
            vol = resize_numpy(vol, scales, order=3)

    if is_isotropic and all_planes:
        # All 3 orthogonal views have thin HR spacing on every axis:
        # view 0: (x, y, z) -> slab along z
        # view 1: (y, z, x) -> slab along x
        # view 2: (z, x, y) -> slab along y
        return [
            vol.astype(np.float32, copy=False),
            vol.transpose(1, 2, 0).astype(np.float32, copy=False),
            vol.transpose(2, 0, 1).astype(np.float32, copy=False),
        ]

    lr_axis = int(np.argmax(zooms))
    return [lr_axis_to_z(vol, lr_axis).astype(np.float32, copy=False)]


class SupportVolumeDataset(Dataset):
    """On-the-fly 2D or 2.5D `(in_slices, H, W) -> (1, H, W)` dataset over thin-slice support volumes."""

    def __init__(
        self,
        support_sources: Sequence[Union[str, Path, np.ndarray]],
        target_inplane_mm: float,
        slice_separation: float,
        blur_kernel: torch.Tensor,
        hr_patch_hw: Tuple[int, int],
        n_patches: int,
        in_slices: int = 1,
        mode: str = "SR",
        output_grid: str = "hr",
        sr_input_mode: str = "mixed",
        interp_order: int = 3,
        patch_sampling: str = "gradient",
        augment: bool = True,
        match_spacing: bool = True,
        all_planes: bool = True,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
    ):
        assert in_slices >= 1 and in_slices % 2 == 1, f"in_slices must be odd >= 1, got {in_slices}"
        self.in_slices = int(in_slices)
        self.half_s = self.in_slices // 2
        self.slice_separation = float(slice_separation)
        self.blur_kernel = blur_kernel.float().cpu()
        self.hr_patch_hw = (int(hr_patch_hw[0]), int(hr_patch_hw[1]))
        self.n_patches = int(n_patches)
        self.mode = mode.upper()
        self.output_grid = output_grid.lower()
        self.sr_input_mode = sr_input_mode.lower()
        self.interp_order = int(interp_order)
        self.augment = augment

        ext_hw, ext_crop_2d = calc_extended_patch_size(self.blur_kernel, self.hr_patch_hw)
        self.ext_hw = (int(ext_hw[0]), int(ext_hw[1]))
        self.ext_crop = (slice(None), slice(None), ext_crop_2d[0], ext_crop_2d[1])

        self.vols: List[np.ndarray] = []
        for src in support_sources:
            if isinstance(src, np.ndarray):
                arr = src.astype(np.float32, copy=False)
                zooms = (target_inplane_mm, target_inplane_mm, target_inplane_mm)
                # Assume in-memory array is already normalized [0, 1]
                views = _prepare_support_orientations(
                    arr, zooms, target_inplane_mm, match_spacing=False, all_planes=all_planes
                )
            else:
                obj = nib.load(str(src))
                raw = obj.get_fdata(dtype=np.float32)
                zooms = tuple(float(v) for v in obj.header.get_zooms()[:3])
                arr, _, _ = normalize(raw, a=0.0, b=1.0, clip_min=clip_min, clip_max=clip_max)
                views = _prepare_support_orientations(
                    arr, zooms, target_inplane_mm, match_spacing=match_spacing, all_planes=all_planes
                )

            for v in views:
                target_shape = (
                    max(v.shape[0] + self.ext_hw[0], self.ext_hw[0] + 4),
                    max(v.shape[1] + self.ext_hw[1], self.ext_hw[1] + 4),
                    v.shape[2],
                )
                v_pad, _ = target_pad(v, target_shape, mode="edge")
                # Pad depth along z by half_s so 2.5D slab indexing never goes out of bounds
                if self.half_s > 0:
                    v_pad = np.pad(v_pad, ((0, 0), (0, 0), (self.half_s, self.half_s)), mode="edge")
                self.vols.append(v_pad.astype(np.float32, copy=False))

        if not self.vols:
            raise ValueError("SupportVolumeDataset requires at least one support volume.")

        self.centers = build_patch_centers(
            vols=self.vols,
            patch_hw=self.ext_hw,
            n_patches=self.n_patches,
            weighted=(patch_sampling == "gradient"),
            lbls=None,
        )

    def set_mode(self, mode: str) -> None:
        self.mode = mode.upper()

    def __len__(self) -> int:
        return self.n_patches

    def _extract_slab(self, vol: np.ndarray, cx: int, cy: int, cz: int) -> np.ndarray:
        """Return `(in_slices, ext_h, ext_w)` slab centered at `(cx, cy, cz)`."""
        ph, pw = self.ext_hw
        st_x = max(0, min(cx - ph // 2, vol.shape[0] - ph))
        st_y = max(0, min(cy - pw // 2, vol.shape[1] - pw))
        cz_safe = max(self.half_s, min(cz, vol.shape[2] - 1 - self.half_s))
        slab = vol[
            st_x : st_x + ph,
            st_y : st_y + pw,
            cz_safe - self.half_s : cz_safe + self.half_s + 1,
        ]
        # (ext_h, ext_w, in_slices) -> (in_slices, ext_h, ext_w)
        return np.ascontiguousarray(slab.transpose(2, 0, 1))

    def __getitem__(self, idx: int):
        v_idx, cx, cy, cz = self.centers[idx]
        slab = self._extract_slab(self.vols[v_idx], cx, cy, cz).copy()

        if self.augment:
            if np.random.rand() < 0.5:
                slab = np.flip(slab, axis=1).copy()
            if np.random.rand() < 0.5:
                slab = np.flip(slab, axis=2).copy()
            if self.ext_hw[0] == self.ext_hw[1] and np.random.rand() < 0.5:
                slab = np.transpose(slab, (0, 2, 1)).copy()
            if self.in_slices > 1 and np.random.rand() < 0.5:
                slab = np.flip(slab, axis=0).copy()

        # Vectorized blur along dim H across all `in_slices` channels: (C, 1, H, W)
        hr_all = torch.from_numpy(slab).unsqueeze(1).float()
        blur_all = F.conv2d(hr_all, self.blur_kernel, padding="same")

        # Crop to exact HR patch size -> reshape to (1, C, P_h, P_w)
        hr_all = hr_all[self.ext_crop].transpose(0, 1)
        blur_all = blur_all[self.ext_crop].transpose(0, 1)

        if self.output_grid == "lr":
            inp = resize_torch(blur_all, (self.slice_separation, 1.0), order=self.interp_order)
            tgt = hr_all[:, self.half_s : self.half_s + 1]
        else:
            use_blur_input = (
                self.mode == "SR"
                and (
                    self.sr_input_mode == "blur"
                    or (self.sr_input_mode == "mixed" and np.random.rand() < 0.75)
                )
            )
            if use_blur_input:
                inp = blur_all
            else:
                inp = alias_tensor(
                    blur_all,
                    k=self.slice_separation,
                    axis=0,
                    down_order=self.interp_order,
                    up_order=self.interp_order,
                )
            if self.mode == "AA":
                tgt = blur_all[:, self.half_s : self.half_s + 1]
            else:
                tgt = hr_all[:, self.half_s : self.half_s + 1]

        return inp.squeeze(0), tgt.squeeze(0)
