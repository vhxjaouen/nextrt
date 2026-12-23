"""Slice selection profile (PSF) kernels and extended-patch boundary handling.

Includes the SMORE v3.2.3 FWHM unit fix (mm -> voxel space) and SMORE v4.0
extended patch cropping so blur convolutions never suffer from border artifacts.
"""

from math import ceil
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.signal import windows

from .resample import resize_numpy


WINDOW_OPTIONS = [
    "rf-pulse-slr",
    "gaussian",
    "rect",
    "boxcar",
    "blackman",
    "hann",
    "hamming",
    "cosine",
    "parzen",
]


def std_to_fwhm(sigma: float) -> float:
    return float(2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma)


def fwhm_to_std(gamma: float) -> float:
    return float(gamma / (2.0 * np.sqrt(2.0 * np.log(2.0))))


def fwhm_mm_to_voxels(fwhm_mm: float, voxel_mm: float) -> float:
    """Convert physical FWHM (mm) into voxel units."""
    return float(fwhm_mm / voxel_mm)


def fwhm_needed(fwhm_hr: float, fwhm_lr: float) -> float:
    """Target blur FWHM (in same units as inputs) needed to degrade HR -> LR."""
    if fwhm_lr <= fwhm_hr:
        return 1e-3
    std_hr = fwhm_to_std(fwhm_hr)
    std_lr = fwhm_to_std(fwhm_lr)
    return std_to_fwhm(float(np.sqrt(max(std_lr**2 - std_hr**2, 1e-12))))


def _slr_slice_profile(window_size: int, slice_thickness_voxels: float) -> np.ndarray:
    """Physics-based RF-pulse SLR slice profile (uses `sigpy` if available, else smooth flat-top)."""
    try:
        import sigpy.mri.rf as rf  # type: ignore

        tb = 16
        num_samples = 128
        pulse = rf.slr.dzrf(num_samples, tb, "ex", "ls", 0.01, 0.01, False)
        t = np.linspace(-2 * tb, 2 * tb, num_samples * 4)
        a, b = rf.sim.abrm(pulse, t, balanced=True)
        mxy = 2 * np.multiply(np.conj(a), b)
        profile = np.abs(mxy).astype(np.float64)
        profile /= profile.sum()

        space = t * slice_thickness_voxels / tb
        dx = space[1] - space[0]
        kernel = resize_numpy(
            profile, dxyz=(1.0 / dx,), target_shape=(window_size,), order=5
        )
        kernel = np.clip(kernel, 0.0, None)
        if kernel.sum() > 0:
            kernel /= kernel.sum()
        return kernel.astype(np.float32)
    except Exception:
        # Smooth super-Gaussian / Tukey-like flat-top fallback closely matching SLR profile
        # when `sigpy` is not installed, with exact FWHM = slice_thickness_voxels.
        half = window_size // 2
        x = np.arange(-half, half + 1, dtype=np.float64)
        # Super-Gaussian exp(-ln(2) * (2*|x|/FWHM)^(2p)) has exact FWHM = slice_thickness_voxels
        p = 3.0  # steep flat-top transition characteristic of SLR excitation pulses
        fwhm = max(float(slice_thickness_voxels), 1e-3)
        kernel = np.exp(-np.log(2.0) * (2.0 * np.abs(x) / fwhm) ** (2.0 * p))
        kernel /= kernel.sum()
        return kernel.astype(np.float32)


def select_kernel(
    window_size: int,
    window_choice: str = "rf-pulse-slr",
    fwhm: Optional[float] = None,
    sym: bool = True,
) -> np.ndarray:
    """Create a 1D normalized blur kernel of length `window_size` (in voxels)."""
    window_size = max(3, int(window_size))
    if window_size % 2 == 0:
        window_size += 1

    if window_choice not in WINDOW_OPTIONS:
        raise ValueError(
            f"Unsupported kernel '{window_choice}'. Choose from {WINDOW_OPTIONS}."
        )

    if window_choice == "rf-pulse-slr":
        assert fwhm is not None, "fwhm (in voxels) required for rf-pulse-slr"
        kernel = _slr_slice_profile(window_size, fwhm)
    elif window_choice in ("rect", "boxcar"):
        assert fwhm is not None, "fwhm (in voxels) required for rect/boxcar"
        w = np.zeros(window_size, dtype=np.float64)
        center = window_size // 2
        for i in range(window_size):
            dist = abs(i - center)
            if dist < fwhm / 2.0:
                w[i] = 1.0
            elif np.isclose(dist, fwhm / 2.0):
                w[i] = 0.5
        kernel = w if w.sum() > 0 else np.eye(1, window_size, center).ravel()
    elif window_choice == "gaussian":
        assert fwhm is not None, "fwhm (in voxels) required for gaussian"
        std = max(fwhm_to_std(fwhm), 1e-3)
        kernel = windows.gaussian(window_size, std=std, sym=sym)
    else:
        win_fn = getattr(windows, window_choice)
        kernel = win_fn(window_size, sym=sym)

    kernel = np.asarray(kernel, dtype=np.float32).squeeze()
    kernel = kernel / np.sum(kernel)
    return kernel


def parse_blur_kernel(
    psf_mode: str,
    blur_fwhm_voxels: float,
    blur_kernel_fpath: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Return a 1D PSF blur kernel formatted as a `(1, 1, L, 1)` PyTorch conv2d kernel."""
    if blur_kernel_fpath is not None:
        kernel = np.load(str(blur_kernel_fpath)).astype(np.float32).squeeze()
        if kernel.ndim != 1:
            raise ValueError(f"Custom blur kernel must be 1D, got shape {kernel.shape}")
        kernel = kernel / np.sum(kernel)
    else:
        # Use generous support (3 * FWHM for smooth tails, >= 2 * FWHM + 1) to prevent truncation
        half_w = ceil(1.5 * blur_fwhm_voxels) if psf_mode == "gaussian" else round(blur_fwhm_voxels)
        window_size = max(5, int(2 * half_w + 1))
        kernel = select_kernel(window_size, window_choice=psf_mode, fwhm=blur_fwhm_voxels)

    return torch.from_numpy(kernel[None, None, :, None].copy()).float()


def estimate_kernel_fwhm_voxels(kernel: torch.Tensor) -> float:
    """Estimate FWHM (in voxels) of a 1D blur kernel via linear interpolation at half-max."""
    k = kernel.detach().cpu().squeeze().numpy().astype(np.float64)
    if k.ndim != 1 or k.size < 3:
        return 1.0
    half_max = 0.5 * float(k.max())
    above = np.where(k >= half_max)[0]
    if len(above) == 0:
        return 1.0
    lo, hi = int(above[0]), int(above[-1])
    left = float(lo)
    if lo > 0 and k[lo] > k[lo - 1]:
        left = (lo - 1) + (half_max - k[lo - 1]) / (k[lo] - k[lo - 1])
    right = float(hi)
    if hi < len(k) - 1 and k[hi] > k[hi + 1]:
        right = hi + (k[hi] - half_max) / (k[hi] - k[hi + 1])
    return max(1.0, right - left)


def calc_extended_patch_size(
    blur_kernel: torch.Tensor,
    patch_size: Sequence[int],
) -> Tuple[List[int], Tuple[slice, ...]]:
    """Compute extended patch shape and interior crop slices to avoid blur border artifacts.

    Fixes a subtle shape bug in SMORE v4 (`blur_kernel.shape[0]` was `1` instead of `L`
    because `blur_kernel` has shape `(1, 1, L, 1)`!). Here we correctly read `L = blur_kernel.shape[2]`.
    """
    if blur_kernel.ndim == 4:
        L = int(max(blur_kernel.shape[2], blur_kernel.shape[3]))
    else:
        L = int(blur_kernel.numel())

    pad_each_side = ceil(L / 2)
    ext_patch_size = [int(p) + 2 * pad_each_side if p != 1 else 1 for p in patch_size]
    crops = []
    for e, p in zip(ext_patch_size, patch_size):
        d = (e - int(p)) // 2
        if d > 0:
            crops.append(slice(d, -d))
        elif p != 1:
            crops.append(slice(None, None))
    return ext_patch_size, tuple(crops)
