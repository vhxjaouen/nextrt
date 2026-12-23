"""Unified memory-efficient on-the-fly SMORE training dataset.

Supports:
- Image-only and paired Joint Image+Label modes
- 2-stage (`AA` + `SR` on HR grid) and 1-stage (`HR` grid or `LR` grid pixel-shuffle)
- Extended patch extraction & interior cropping (zero blur boundary artifacts)
- Center-aligned `resize_torch` degradation matching test-time resampling exactly
"""

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..physics.blur import calc_extended_patch_size
from ..physics.resample import (
    alias_tensor,
    resize_numpy,
    resize_torch,
    rotate_vol_2d_numpy,
    target_pad,
)
from .membership import lbl_to_membership_torch
from .sampling import build_patch_centers


class UnifiedSMOREDataset(Dataset):
    """On-the-fly patch degradation dataset for image-only or joint image+label SMORE."""

    def __init__(
        self,
        vol_z: Union[np.ndarray, Sequence[np.ndarray]],
        slice_separation: float,
        blur_kernel: torch.Tensor,
        hr_patch_hw: Tuple[int, int],
        n_patches: int,
        mode: str = "SR",
        output_grid: str = "hr",  # "hr" (AA/SR interpolated grid) or "lr" (native LR grid)
        sr_input_mode: str = "cascade",  # "cascade", "mixed", "blur", "alias"
        lbl_z: Optional[np.ndarray] = None,
        n_lbl_classes: Optional[int] = None,
        n_aug_rots: int = 2,
        interp_order: int = 3,
        lbl_interp_order: int = 0,
        patch_sampling: str = "gradient",
        augment: bool = True,
    ):
        """
        Args:
            vol_z: Normalized `[0, 1]` 3D volume oriented as `(H_hr, W_hr, D_lr)`.
            slice_separation: Anisotropy factor `z_spacing / xy_spacing`.
            blur_kernel: 1D PSF kernel tensor of shape `(1, 1, L, 1)` on CPU.
            hr_patch_hw: Target high-resolution 2D patch size `(P_h, P_w)` after blur crop.
            n_patches: Number of training patches per stage.
            mode: `"AA"` (alias -> blur) or `"SR"` (alias/lr -> hr).
            output_grid: `"hr"` (input is aliased at HR grid) or `"lr"` (input is downsampled LR).
            lbl_z: Optional indexed integer label volume `(H_hr, W_hr, D_lr)` with values `0..C-1`.
            n_lbl_classes: Number of discrete label classes `C` when `lbl_z` is provided.
        """
        self.slice_separation = float(slice_separation)
        self.blur_kernel = blur_kernel.float().cpu()
        self.hr_patch_hw = (int(hr_patch_hw[0]), int(hr_patch_hw[1]))
        self.n_patches = int(n_patches)
        self.mode = mode.upper()
        self.output_grid = output_grid.lower()
        self.sr_input_mode = sr_input_mode.lower()
        self.has_label = lbl_z is not None
        self.n_lbl_classes = int(n_lbl_classes) if n_lbl_classes is not None else 0
        self.interp_order = int(interp_order)
        self.lbl_interp_order = int(lbl_interp_order)
        self.augment = augment

        if self.has_label:
            assert self.n_lbl_classes > 0, "n_lbl_classes must be > 0 when lbl_z is provided."
            self.lbl_blur_kernel = self.blur_kernel.repeat(self.n_lbl_classes, 1, 1, 1)
        else:
            self.lbl_blur_kernel = None

        ext_hw, ext_crop_2d = calc_extended_patch_size(self.blur_kernel, self.hr_patch_hw)
        self.ext_hw = (int(ext_hw[0]), int(ext_hw[1]))
        self.ext_crop = (slice(None), slice(None), ext_crop_2d[0], ext_crop_2d[1])

        # Build in-plane rotated copies of the HR volume (only 0..90 deg; flips/transposes on-the-fly)
        if n_aug_rots <= 1:
            angles = [0.0]
        elif n_aug_rots == 2:
            angles = [0.0, 90.0]
        else:
            angles = list(np.linspace(0.0, 90.0, num=n_aug_rots))

        self.vols: List[np.ndarray] = []
        self.lbls: Optional[List[np.ndarray]] = [] if self.has_label else None

        vol_list = list(vol_z) if isinstance(vol_z, (list, tuple)) else [vol_z]
        lbl_list = (
            (list(lbl_z) if isinstance(lbl_z, (list, tuple)) else [lbl_z])
            if (self.has_label and lbl_z is not None)
            else [None] * len(vol_list)
        )

        for v_src, l_src in zip(vol_list, lbl_list):
            for ang in angles:
                v_rot = rotate_vol_2d_numpy(v_src, ang, order=3, mode="nearest")
                target_shape = (
                    max(v_rot.shape[0] + self.ext_hw[0], self.ext_hw[0] + 4),
                    max(v_rot.shape[1] + self.ext_hw[1], self.ext_hw[1] + 4),
                    v_rot.shape[2],
                )
                v_pad, _ = target_pad(v_rot, target_shape, mode="edge")
                self.vols.append(v_pad.astype(np.float32, copy=False))

                if self.has_label and l_src is not None and self.lbls is not None:
                    l_rot = rotate_vol_2d_numpy(l_src, ang, order=0, mode="nearest")
                    l_pad, _ = target_pad(l_rot, target_shape, mode="edge")
                    self.lbls.append(l_pad.astype(np.int32, copy=False))

        self.centers = build_patch_centers(
            vols=self.vols,
            patch_hw=self.ext_hw,
            n_patches=self.n_patches,
            weighted=(patch_sampling == "gradient"),
            lbls=self.lbls,
        )

    def set_mode(self, mode: str) -> None:
        self.mode = mode.upper()

    def __len__(self) -> int:
        return self.n_patches

    def _extract_patch_2d(self, vol: np.ndarray, cx: int, cy: int, cz: int) -> np.ndarray:
        ph, pw = self.ext_hw
        st_x = max(0, min(cx - ph // 2, vol.shape[0] - ph))
        st_y = max(0, min(cy - pw // 2, vol.shape[1] - pw))
        return vol[st_x : st_x + ph, st_y : st_y + pw, cz]

    def __getitem__(self, idx: int):
        r_idx, cx, cy, cz = self.centers[idx]
        patch_img = self._extract_patch_2d(self.vols[r_idx], cx, cy, cz).copy()
        patch_lbl = (
            self._extract_patch_2d(self.lbls[r_idx], cx, cy, cz).copy()
            if (self.has_label and self.lbls is not None)
            else None
        )

        # In-plane geometric augmentations (identical for image and label)
        if self.augment:
            if np.random.rand() < 0.5:
                patch_img = np.flip(patch_img, axis=0).copy()
                if patch_lbl is not None:
                    patch_lbl = np.flip(patch_lbl, axis=0).copy()
            if np.random.rand() < 0.5:
                patch_img = np.flip(patch_img, axis=1).copy()
                if patch_lbl is not None:
                    patch_lbl = np.flip(patch_lbl, axis=1).copy()
            if self.ext_hw[0] == self.ext_hw[1] and np.random.rand() < 0.5:
                patch_img = patch_img.T.copy()
                if patch_lbl is not None:
                    patch_lbl = patch_lbl.T.copy()

        # Image degradation along axis H (dim 2)
        img_hr = torch.from_numpy(patch_img)[None, None, :, :].float()
        img_blur = F.conv2d(img_hr, self.blur_kernel, padding="same")

        # Crop away extended boundary padding
        img_hr = img_hr[self.ext_crop]
        img_blur = img_blur[self.ext_crop]

        if self.output_grid == "lr":
            img_in = resize_torch(
                img_blur, (self.slice_separation, 1.0), order=self.interp_order
            )
            img_tgt = img_hr
        else:
            use_blur_input = (
                self.mode == "SR"
                and (
                    self.sr_input_mode == "blur"
                    or (self.sr_input_mode == "mixed" and np.random.rand() < 0.7)
                )
            )
            if use_blur_input:
                img_in = img_blur
            else:
                img_in = alias_tensor(
                    img_blur,
                    k=self.slice_separation,
                    axis=0,
                    down_order=self.interp_order,
                    up_order=self.interp_order,
                )
            img_tgt = img_blur if self.mode == "AA" else img_hr

        if not self.has_label or patch_lbl is None:
            return img_in.squeeze(0), img_tgt.squeeze(0)

        # Paired label degradation on exact same coordinate grid
        lbl_hr_int = torch.from_numpy(patch_lbl).long()
        lbl_hr_oh = lbl_to_membership_torch(lbl_hr_int, self.n_lbl_classes).unsqueeze(0)
        lbl_blur = F.conv2d(
            lbl_hr_oh,
            self.lbl_blur_kernel,
            padding="same",
            groups=self.n_lbl_classes,
        )

        lbl_hr_oh = lbl_hr_oh[self.ext_crop]
        lbl_blur = lbl_blur[self.ext_crop]
        lbl_tgt_int = torch.argmax(lbl_hr_oh.squeeze(0), dim=0).long()

        if self.output_grid == "lr":
            lbl_ds = resize_torch(
                lbl_blur, (self.slice_separation, 1.0), order=self.lbl_interp_order
            )
            if self.lbl_interp_order == 0:
                lbl_in = lbl_to_membership_torch(
                    torch.argmax(lbl_ds.squeeze(0), dim=0), self.n_lbl_classes
                )
            else:
                lbl_in = lbl_ds.squeeze(0)
        else:
            lbl_alias = alias_tensor(
                lbl_blur,
                k=self.slice_separation,
                axis=0,
                down_order=self.lbl_interp_order,
                up_order=self.lbl_interp_order,
            )
            if self.lbl_interp_order == 0:
                lbl_in = lbl_to_membership_torch(
                    torch.argmax(lbl_alias.squeeze(0), dim=0), self.n_lbl_classes
                )
            else:
                lbl_in = lbl_alias.squeeze(0)

        return img_in.squeeze(0), lbl_in, img_tgt.squeeze(0), lbl_tgt_int


class ThroughPlanePatchSampler:
    """Fast GPU/NumPy sampler of REAL sagittal & coronal patches oriented with LR Z on dim 2.

    Pre-interpolates the original anisotropic volume `(H, W, D_lr)` along Z to `(H, W, D_hr)`
    using the exact same FOV-aligned `resize_numpy` used at test time, and samples
    foreground-gradient-weighted patches `(B, 1, P_h, P_w)` where:
      - dim 2 (`P_h`) is the blurred through-plane Z axis
      - dim 3 (`P_w`) is an in-plane HR axis (W for sagittal, H for coronal)
    """

    def __init__(
        self,
        orig_vol_z: np.ndarray,
        slice_separation: float,
        patch_hw: Tuple[int, int],
        interp_order: int = 3,
        device: torch.device = torch.device("cpu"),
        augment: bool = True,
    ):
        self.ph, self.pw = int(patch_hw[0]), int(patch_hw[1])
        self.device = device
        self.augment = bool(augment)

        # Interpolate Z to HR grid exactly matching inference.py
        vol_hr = resize_numpy(
            orig_vol_z.astype(np.float32, copy=False),
            dxyz=(1.0, 1.0, 1.0 / float(slice_separation)),
            order=int(interp_order),
        )
        # Edge-pad if any spatial dimension is smaller than patch size
        tgt_shape = (
            max(vol_hr.shape[0], self.pw + 2),
            max(vol_hr.shape[1], self.pw + 2),
            max(vol_hr.shape[2], self.ph + 2),
        )
        if tgt_shape != vol_hr.shape:
            vol_hr, _ = target_pad(vol_hr, tgt_shape, mode="edge")

        self.h, self.w, self.d = vol_hr.shape
        # Store sagittal view (H, D, W) and coronal view (W, D, H) on device for O(1) patch slicing
        self.sag_t = torch.from_numpy(np.ascontiguousarray(vol_hr.transpose(0, 2, 1))).to(device)
        self.cor_t = torch.from_numpy(np.ascontiguousarray(vol_hr.transpose(1, 2, 0))).to(device)

        # Build foreground-weighted candidate patch top-left coordinates for sagittal & coronal
        self.sag_coords = self._build_coords(vol_hr.transpose(0, 2, 1))
        self.cor_coords = self._build_coords(vol_hr.transpose(1, 2, 0))

    def _build_coords(self, vol_s_z_xy: np.ndarray) -> np.ndarray:
        ns, nz, nxy = vol_s_z_xy.shape
        max_z = max(1, nz - self.ph + 1)
        max_xy = max(1, nxy - self.pw + 1)

        # Foreground energy map per voxel (interior valid centers)
        fg = (vol_s_z_xy > 0.05).astype(np.float32)
        dz = np.abs(np.diff(vol_s_z_xy, axis=1, append=vol_s_z_xy[:, -1:, :]))
        dxy = np.abs(np.diff(vol_s_z_xy, axis=2, append=vol_s_z_xy[:, :, -1:]))
        energy = fg * (0.25 + dz + dxy)

        # Restrict to valid top-left corners centered around tissue
        e_valid = energy[:, self.ph // 2 : self.ph // 2 + max_z, self.pw // 2 : self.pw // 2 + max_xy]
        flat = e_valid.ravel()
        total = float(flat.sum())
        n_pool = min(50000, max(1024, flat.size))
        if total > 1e-8:
            probs = flat / total
            chosen = np.random.choice(flat.size, size=n_pool, replace=True, p=probs)
        else:
            chosen = np.random.randint(0, flat.size, size=n_pool)

        s_idx, z0, xy0 = np.unravel_index(chosen, e_valid.shape)
        return np.stack([s_idx, z0, xy0], axis=1).astype(np.int64)

    def sample(self, batch_size: int) -> torch.Tensor:
        n_sag = batch_size // 2
        n_cor = batch_size - n_sag
        patches = []

        if n_sag > 0:
            idxs = np.random.randint(0, len(self.sag_coords), size=n_sag)
            for s, z0, xy0 in self.sag_coords[idxs]:
                patches.append(self.sag_t[s, z0 : z0 + self.ph, xy0 : xy0 + self.pw])

        if n_cor > 0:
            idxs = np.random.randint(0, len(self.cor_coords), size=n_cor)
            for s, z0, xy0 in self.cor_coords[idxs]:
                patches.append(self.cor_t[s, z0 : z0 + self.ph, xy0 : xy0 + self.pw])

        out = torch.stack(patches, dim=0).unsqueeze(1)  # (B, 1, P_h, P_w)
        if self.augment:
            if np.random.rand() < 0.5:
                out = torch.flip(out, dims=(2,))
            if np.random.rand() < 0.5:
                out = torch.flip(out, dims=(3,))
        return out
