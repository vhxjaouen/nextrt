"""NIfTI I/O, physical affine updating, orientation, and reversible normalization."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np

from .blur import fwhm_mm_to_voxels, fwhm_needed


@dataclass
class VolumeInfo:
    """Parsed anisotropic medical image metadata and normalized data."""

    image: np.ndarray
    slice_separation: float
    inplane_res: Tuple[float, float]
    throughplane_res: float
    lr_axis: int
    blur_fwhm_voxels: float
    scales_inplane: Tuple[float, float]
    header: nib.Nifti1Header
    affine: np.ndarray
    orig_min: float
    orig_max: float
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None


def normalize(
    x: np.ndarray,
    a: float = 0.0,
    b: float = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """Reversibly map intensities to `[a, b]` with optional window clipping (e.g. CT HU)."""
    work = x.astype(np.float32, copy=True)
    if clip_min is not None or clip_max is not None:
        lo = float(work.min()) if clip_min is None else float(clip_min)
        hi = float(work.max()) if clip_max is None else float(clip_max)
        work = np.clip(work, lo, hi)
        orig_min, orig_max = lo, hi
    else:
        orig_min = float(work.min())
        orig_max = float(work.max())

    denom = orig_max - orig_min
    if denom < 1e-12:
        return np.full_like(work, a, dtype=np.float32), orig_min, orig_max

    normed = a + (work - orig_min) * (b - a) / denom
    return normed.astype(np.float32), orig_min, orig_max


def inv_normalize(
    x: np.ndarray,
    orig_min: float,
    orig_max: float,
    a: float = 0.0,
    b: float = 1.0,
) -> np.ndarray:
    """Invert `normalize` back to original physical intensity range."""
    tmp = (x.astype(np.float32) - a) / (b - a)
    return (tmp * (orig_max - orig_min) + orig_min).astype(np.float32)


def update_affine(
    affine: np.ndarray,
    scales: Sequence[float],
    old_shape: Optional[Sequence[int]] = None,
    new_shape: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Update a 4x4 NIfTI affine matrix for new voxel scales while preserving FOV origin.

    For voxel-center indexing (`0..N-1`) with same-FOV boundaries `[-0.5, N-0.5]`,
    resampling with step `scales` shifts voxel 0 in old index space by:
        `delta_i = (old_shape - new_shape * scales) / 2 - (1 - scales) / 2`
    When `old_shape`/`new_shape` are omitted (exact ratio `N_new = N_old / scale`),
    this reduces to `delta_i = -(1 - scales) / 2`, matching `resize.affine.update_affine`
    exactly while also supporting general sheared affines without extra dependencies.
    """
    affine = np.asarray(affine, dtype=np.float64)
    scales_arr = np.asarray(scales, dtype=np.float64)
    assert affine.shape == (4, 4), f"Expected (4, 4) affine, got {affine.shape}"
    assert scales_arr.shape == (3,), f"Expected 3 scales, got {scales_arr.shape}"

    M = affine[:3, :3]
    t = affine[:3, 3]

    M_new = M @ np.diag(scales_arr)

    if old_shape is not None and new_shape is not None:
        old_s = np.asarray(old_shape, dtype=np.float64)
        new_s = np.asarray(new_shape, dtype=np.float64)
        delta_idx = (old_s - new_s * scales_arr) / 2.0 - (1.0 - scales_arr) / 2.0
    else:
        delta_idx = -(1.0 - scales_arr) / 2.0

    t_new = t + M @ delta_idx

    new_affine = np.eye(4, dtype=np.float64)
    new_affine[:3, :3] = M_new
    new_affine[:3, 3] = t_new
    return new_affine


def downsample_k_space_2d_inplane(
    volume: np.ndarray,
    lr_axis: int,
    target_inplane_shape: Tuple[int, int],
) -> np.ndarray:
    """Reduce in-plane resolution to acquired k-space resolution via centered FFT crop."""
    vol_z = lr_axis_to_z(volume, lr_axis)
    h, w, d = vol_z.shape
    th, tw = int(target_inplane_shape[0]), int(target_inplane_shape[1])

    kspace = np.fft.fftshift(np.fft.fftn(vol_z, axes=(0, 1)), axes=(0, 1))
    sh = max(0, (h - th) // 2)
    sw = max(0, (w - tw) // 2)
    kcrop = kspace[sh : sh + th, sw : sw + tw, :]
    scale_factor = (th * tw) / float(h * w)
    vol_out = np.abs(np.fft.ifftn(np.fft.ifftshift(kcrop, axes=(0, 1)), axes=(0, 1))) * scale_factor
    return z_axis_to_lr_axis(vol_out.astype(np.float32), lr_axis)


def lr_axis_to_z(img: np.ndarray, lr_axis: int) -> np.ndarray:
    """Transpose 3D `(X, Y, Z)` or 4D `(X, Y, Z, C)` array so `lr_axis` becomes axis 2."""
    if img.ndim == 3:
        if lr_axis == 0:
            return img.transpose(1, 2, 0)
        if lr_axis == 1:
            return img.transpose(2, 0, 1)
        if lr_axis == 2:
            return img
    elif img.ndim == 4:
        if lr_axis == 0:
            return img.transpose(1, 2, 0, 3)
        if lr_axis == 1:
            return img.transpose(2, 0, 1, 3)
        if lr_axis == 2:
            return img
    raise ValueError(f"Unsupported lr_axis={lr_axis} for ndim={img.ndim}")


def z_axis_to_lr_axis(img: np.ndarray, lr_axis: int) -> np.ndarray:
    """Inverse of `lr_axis_to_z`."""
    if img.ndim == 3:
        if lr_axis == 0:
            return img.transpose(2, 0, 1)
        if lr_axis == 1:
            return img.transpose(1, 2, 0)
        if lr_axis == 2:
            return img
    elif img.ndim == 4:
        if lr_axis == 0:
            return img.transpose(2, 0, 1, 3)
        if lr_axis == 1:
            return img.transpose(1, 2, 0, 3)
        if lr_axis == 2:
            return img
    raise ValueError(f"Unsupported lr_axis={lr_axis} for ndim={img.ndim}")


def load_volume(
    fpath: Union[str, Path],
    lr_axis: Optional[int] = None,
    slice_thickness: Optional[float] = None,
    slice_spacing: Optional[float] = None,
    inplane_acq_res: Optional[Tuple[float, float]] = None,
    normalize_image: bool = True,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    inplane_tol: float = 1e-2,
) -> VolumeInfo:
    """Load an anisotropic NIfTI volume and compute exact voxel-space physics."""
    obj = nib.load(str(fpath))
    voxel_size = tuple(float(v) for v in obj.header.get_zooms()[:3])
    image = obj.get_fdata(dtype=np.float32)

    if image.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {image.shape}")

    if lr_axis is None:
        lr_axis = int(np.argmax(voxel_size))

    z_res = float(voxel_size[lr_axis])
    inplane_axes = [i for i in range(3) if i != lr_axis]
    x_res, y_res = float(voxel_size[inplane_axes[0]]), float(voxel_size[inplane_axes[1]])

    scales_inplane = (1.0, 1.0)
    if inplane_acq_res is not None:
        sx = float(inplane_acq_res[0]) / x_res
        sy = float(inplane_acq_res[1]) / y_res
        scales_inplane = (sx, sy)
        vol_z = lr_axis_to_z(image, lr_axis)
        target_inplane = (
            max(1, int(round(vol_z.shape[0] / sx))),
            max(1, int(round(vol_z.shape[1] / sy))),
        )
        image = downsample_k_space_2d_inplane(image, lr_axis, target_inplane)
        x_res, y_res = float(inplane_acq_res[0]), float(inplane_acq_res[1])

    eff_spacing = float(slice_spacing) if slice_spacing is not None else z_res
    eff_thickness = float(slice_thickness) if slice_thickness is not None else eff_spacing
    inplane_min = min(x_res, y_res)

    if eff_spacing <= inplane_min and slice_spacing is None:
        raise ValueError(
            f"Volume appears isotropic (zooms={voxel_size}). "
            "Specify --slice-spacing / --slice-thickness explicitly to run on isotropic inputs."
        )

    if not np.isclose(x_res, y_res, atol=inplane_tol) and inplane_acq_res is None:
        # Warn via tolerance note but still proceed using min(x, y) like v4.0.9
        pass

    slice_separation = float(eff_spacing / inplane_min)
    # Fixed v3.2.3 unit conversion: mm -> voxels
    blur_fwhm_mm = fwhm_needed(inplane_min, eff_thickness)
    blur_fwhm_voxels = fwhm_mm_to_voxels(blur_fwhm_mm, inplane_min)

    if normalize_image:
        image, orig_min, orig_max = normalize(
            image, a=0.0, b=1.0, clip_min=clip_min, clip_max=clip_max
        )
    else:
        orig_min, orig_max = float(image.min()), float(image.max())

    return VolumeInfo(
        image=image,
        slice_separation=slice_separation,
        inplane_res=(x_res, y_res),
        throughplane_res=eff_spacing,
        lr_axis=lr_axis,
        blur_fwhm_voxels=blur_fwhm_voxels,
        scales_inplane=scales_inplane,
        header=obj.header.copy(),
        affine=obj.affine.copy(),
        orig_min=orig_min,
        orig_max=orig_max,
        clip_min=clip_min,
        clip_max=clip_max,
    )


def load_label_volume(
    fpath: Union[str, Path],
    expected_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Load an integer label NIfTI volume and verify spatial shape match."""
    obj = nib.load(str(fpath))
    lbl = np.rint(obj.get_fdata(dtype=np.float32)).astype(np.int32)
    if lbl.shape != expected_shape:
        raise ValueError(
            f"Label shape {lbl.shape} does not match image shape {expected_shape}."
        )
    return lbl


def save_nifti(
    data: np.ndarray,
    affine: np.ndarray,
    header: nib.Nifti1Header,
    out_fpath: Union[str, Path],
    dtype: Optional[np.dtype] = None,
) -> Path:
    """Save a 3D array as NIfTI with clean header dtype and updated affine."""
    out_path = Path(out_fpath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header.copy()
    if dtype is not None:
        data = data.astype(dtype, copy=False)
        hdr.set_data_dtype(dtype)
    else:
        hdr.set_data_dtype(data.dtype)
    out_obj = nib.Nifti1Image(data, affine=affine, header=hdr)
    nib.save(out_obj, str(out_path))
    return out_path
