"""Validation: run the model over whole held-out volumes, score in HU."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.metrics import MetricResult, format_result, volume_metrics


class OutputRangeError(RuntimeError):
    """Raised when the generator leaves the normalized [-1, 1] band by a lot."""
    pass


def _gaussian_window_2d(patch: int, sigma_scale: float = 0.125) -> np.ndarray:
    """2D Gaussian importance map matching MONAI's sliding_window_inference."""
    sigma = patch * sigma_scale
    coords = np.arange(patch, dtype=np.float32) - (patch - 1) / 2.0
    g = np.exp(-0.5 * (coords / sigma) ** 2)
    w = np.outer(g, g).astype(np.float32)
    return np.clip(w / w.max(), 1e-3, None)


def _grid_starts(length: int, patch: int, overlap: float) -> List[int]:
    if length <= patch:
        return [0]
    stride = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, length - patch, stride))
    if not starts or starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


@torch.no_grad()
def predict_volume_2d(model: torch.nn.Module, src_norm: np.ndarray, device,
                      batch_slices: int = 16, amp_dtype: Optional[torch.dtype] = None,
                      progress: bool = False, patch: int = 256,
                      overlap: float = 0.25, sliding_window: bool = True) -> np.ndarray:
    """Slice-wise 2D inference over a ``(Z, Y, X)`` normalized volume.

    When ``sliding_window=True`` (default), uses 256x256 Gaussian-blended
    sliding windows with replicate padding if a slice is smaller than ``patch``
    - matching both the VJ016 notebook's ``predict_val`` and the ``latimsnap_i2i``
    serving engine.
    """
    model.eval()
    z_total, h, w = src_norm.shape
    src_clipped = np.clip(src_norm, -1.0, 1.0).astype(np.float32)

    if not sliding_window or (h == patch and w == patch):
        out = np.zeros_like(src_clipped, dtype=np.float32)
        for z0 in range(0, z_total, batch_slices):
            chunk = src_clipped[z0:z0 + batch_slices]
            x = torch.from_numpy(np.ascontiguousarray(chunk)[:, None]).to(device)
            if amp_dtype is not None and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    y = model(x)
            else:
                y = model(x)
            out[z0:z0 + chunk.shape[0]] = y.float().cpu().numpy()[:, 0]
        return out

    pad_h = max(0, patch - h)
    pad_w = max(0, patch - w)
    if pad_h or pad_w:
        work = np.pad(src_clipped, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    else:
        work = src_clipped
    _, H, W = work.shape

    ys = _grid_starts(H, patch, overlap)
    xs = _grid_starts(W, patch, overlap)
    gauss = _gaussian_window_2d(patch)

    acc = np.zeros((z_total, H, W), dtype=np.float32)
    wgt = np.zeros((1, H, W), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            wgt[:, y0:y0 + patch, x0:x0 + patch] += gauss

    coords: List[Tuple[int, int, int]] = [
        (z, y0, x0) for z in range(z_total) for y0 in ys for x0 in xs
    ]
    batch_patches = max(batch_slices, 16)
    for i0 in range(0, len(coords), batch_patches):
        sub = coords[i0:i0 + batch_patches]
        tiles = np.stack([work[z, y0:y0 + patch, x0:x0 + patch]
                          for (z, y0, x0) in sub], axis=0)[:, None]
        xt = torch.from_numpy(np.ascontiguousarray(tiles)).to(device)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                yt = model(xt)
        else:
            yt = model(xt)
        preds = yt.float().cpu().numpy()[:, 0]
        for k, (z, y0, x0) in enumerate(sub):
            acc[z, y0:y0 + patch, x0:x0 + patch] += preds[k] * gauss

    out = acc / wgt
    return out[:, :h, :w]


@torch.no_grad()
def predict_volume_3d(model: torch.nn.Module, src_norm: np.ndarray, device,
                      amp_dtype: Optional[torch.dtype] = None,
                      patch: int = 256, patch_z: int = 16,
                      overlap: float = 0.25, batch_slabs: int = 2) -> np.ndarray:
    """3D Gaussian-blended sliding-window inference over a ``(Z, Y, X)`` volume."""
    model.eval()
    z_total, h, w = src_norm.shape
    src_clipped = np.clip(src_norm, -1.0, 1.0).astype(np.float32)

    pad_z = max(0, patch_z - z_total)
    pad_h = max(0, patch - h)
    pad_w = max(0, patch - w)
    if pad_z or pad_h or pad_w:
        work = np.pad(
            src_clipped, ((0, pad_z), (0, pad_h), (0, pad_w)), mode="edge")
    else:
        work = src_clipped
    Z, H, W = work.shape

    zs = _grid_starts(Z, patch_z, overlap)
    ys = _grid_starts(H, patch, overlap)
    xs = _grid_starts(W, patch, overlap)

    gauss_2d = _gaussian_window_2d(patch)
    t_z = np.linspace(-1.0, 1.0, patch_z, dtype=np.float32)
    gauss_z = np.exp(-0.5 * (t_z / 0.5) ** 2)[:, None, None]
    gauss_3d = (gauss_z * gauss_2d[None]).astype(np.float32)

    acc = np.zeros((Z, H, W), dtype=np.float32)
    wgt = np.zeros((Z, H, W), dtype=np.float32)
    coords: List[Tuple[int, int, int]] = [
        (z0, y0, x0) for z0 in zs for y0 in ys for x0 in xs
    ]
    for i0 in range(0, len(coords), batch_slabs):
        sub = coords[i0:i0 + batch_slabs]
        slabs = np.stack([
            work[z0:z0 + patch_z, y0:y0 + patch, x0:x0 + patch]
            for (z0, y0, x0) in sub
        ], axis=0)[:, None]
        xt = torch.from_numpy(np.ascontiguousarray(slabs)).to(device)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                yt = model(xt)
        else:
            yt = model(xt)
        preds = yt.float().cpu().numpy()[:, 0]
        for k, (z0, y0, x0) in enumerate(sub):
            acc[z0:z0 + patch_z, y0:y0 + patch, x0:x0 + patch] += preds[k] * gauss_3d
            wgt[z0:z0 + patch_z, y0:y0 + patch, x0:x0 + patch] += gauss_3d

    out = acc / np.maximum(wgt, 1e-8)
    return out[:z_total, :h, :w]


@torch.no_grad()
def predict_volume_2d5(model: torch.nn.Module, src_norm: np.ndarray, device,
                       n_slices: int = 5, batch_slices: int = 8,
                       amp_dtype: Optional[torch.dtype] = None,
                       patch: int = 256, overlap: float = 0.25) -> np.ndarray:
    """2.5D inference: each output slice sees ``n_slices`` stacked input slices.

    Same Gaussian sliding-window scheme as :func:`predict_volume_2d`, but every
    tile carries the ``2k+1`` neighbouring slices (replicate-padded at the
    volume's Z ends) as channels.
    """
    model.eval()
    half = n_slices // 2
    z_total, h, w = src_norm.shape
    src_clipped = np.clip(src_norm, -1.0, 1.0).astype(np.float32)

    pad_h = max(0, patch - h)
    pad_w = max(0, patch - w)
    if pad_h or pad_w:
        work = np.pad(src_clipped, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    else:
        work = src_clipped
    _, H, W = work.shape

    ys = _grid_starts(H, patch, overlap)
    xs = _grid_starts(W, patch, overlap)
    gauss = _gaussian_window_2d(patch)

    acc = np.zeros((z_total, H, W), dtype=np.float32)
    wgt = np.zeros((1, H, W), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            wgt[:, y0:y0 + patch, x0:x0 + patch] += gauss

    coords: List[Tuple[int, int, int]] = [
        (z, y0, x0) for z in range(z_total) for y0 in ys for x0 in xs
    ]
    batch_patches = max(batch_slices, 8)
    for i0 in range(0, len(coords), batch_patches):
        sub = coords[i0:i0 + batch_patches]
        tiles = []
        for (z, y0, x0) in sub:
            zs = [min(max(z + dz, 0), z_total - 1)
                  for dz in range(-half, half + 1)]
            tiles.append(work[zs, y0:y0 + patch, x0:x0 + patch])
        xt = torch.from_numpy(np.ascontiguousarray(np.stack(tiles, axis=0))).to(device)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                yt = model(xt)
        else:
            yt = model(xt)
        preds = yt.float().cpu().numpy()[:, 0]
        for k, (z, y0, x0) in enumerate(sub):
            acc[z, y0:y0 + patch, x0:x0 + patch] += preds[k] * gauss
    out = acc / np.maximum(wgt, 1e-8)
    return out[:, :h, :w]


def validate(cfg, model: torch.nn.Module, index: Dict[str, Any], device,
             split: str = "val", limit_per_anatomy: Optional[int] = None,
             save_nifti_dir: Optional[str] = None, verbose: bool = True,
             psnr_data_range: float = 4000.0) -> Dict[str, Any]:
    """Score ``model`` on held-out volumes; returns overall + per-anatomy means."""
    from nextrt.cbct.models.registry import is_3d_model
    from nextrt.cbct.utils import amp_dtype as _amp_dtype

    amp = _amp_dtype(cfg.train.amp_dtype) if cfg.train.amp else None
    model_is_3d = is_3d_model(cfg)
    # 2.5D: odd input-channel count > 1 means "stacked neighbouring slices".
    n_2d5 = (cfg.model.in_channels if (not model_is_3d
                                      and cfg.model.in_channels > 1
                                      and cfg.model.in_channels % 2 == 1) else 0)

    allowed_anat = set(cfg.data.anatomies) if cfg.data.anatomies else None
    recs = [r for r in index["subjects"].values()
            if r.get("split") == split
            and (not allowed_anat or r.get("anatomy") in allowed_anat)]
    by_anat: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_anat.setdefault(r["anatomy"], []).append(r)

    rows: List[MetricResult] = []
    subject_uids: List[str] = []
    per_anatomy: Dict[str, Dict[str, float]] = {}
    for anatomy in sorted(by_anat):
        pool = sorted(by_anat[anatomy], key=lambda r: r["uid"])
        if limit_per_anatomy:
            pool = pool[:limit_per_anatomy]
        an_rows: List[MetricResult] = []
        for rec in pool:
            reader = VolumeReader(rec)
            src = reader.src()
            ref_hu = reader.hu(reader.tgt())
            mask = reader.mask()

            if model_is_3d:
                pred_norm = predict_volume_3d(
                    model, src, device, amp_dtype=amp,
                    patch=cfg.train.patch, patch_z=cfg.model.patch_z)
            elif n_2d5:
                pred_norm = predict_volume_2d5(
                    model, src, device, n_slices=n_2d5, amp_dtype=amp,
                    patch=cfg.train.patch)
            else:
                pred_norm = predict_volume_2d(
                    model, src, device, amp_dtype=amp, progress=False,
                    patch=cfg.train.patch)
            ymin, ymax = float(pred_norm.min()), float(pred_norm.max())
            if not (np.isfinite(ymin) and np.isfinite(ymax)):
                raise OutputRangeError(
                    f"{rec['uid']}: non-finite generator output [{ymin}, {ymax}]")
            if max(abs(ymin), abs(ymax)) > 10.0:
                raise OutputRangeError(
                    f"{rec['uid']}: generator output exploded to "
                    f"[{ymin:.1f}, {ymax:.1f}] (normalized range is [-1,1]) "
                    f"- GAN collapse; check the loss balance")
            pred_hu = reader.hu(np.clip(pred_norm, -1.0, 1.0))
            m = volume_metrics(pred_hu, ref_hu, mask, psnr_data_range=psnr_data_range)
            an_rows.append(m)
            rows.append(m)
            subject_uids.append(rec["uid"])
            if verbose:
                print("   " + format_result(rec["uid"], m))
            if save_nifti_dir:
                reader.save_nifti(pred_norm, os.path.join(
                    save_nifti_dir, f"{rec['uid']}_fakeCT.nii.gz"))
        if an_rows:
            per_anatomy[anatomy] = {
                k: float(np.mean([getattr(r, k) for r in an_rows]))
                for k in ("mae_hu", "psnr_hu", "ssim")}

    overall = ({k: float(np.mean([getattr(r, k) for r in rows]))
                for k in ("mae_hu", "psnr_hu", "ssim")} if rows else
               {"mae_hu": float("nan"), "psnr_hu": float("nan"), "ssim": float("nan")})
    overall["n_subjects"] = len(rows)
    # Per-subject metrics, so callers can score an arbitrary frozen subset
    # (e.g. the VJ016 benchmark volumes) without a second forward pass.
    subjects = {}
    for uid, m in zip(subject_uids, rows):
        subjects[uid] = {k: float(getattr(m, k))
                         for k in ("mae_hu", "psnr_hu", "ssim")}
    return {"overall": overall, "per_anatomy": per_anatomy, "subjects": subjects}
