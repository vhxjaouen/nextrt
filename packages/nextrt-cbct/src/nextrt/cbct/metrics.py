"""Validation metrics in **physical HU space**, restricted to a body mask.

The notebooks scored PSNR/MAE on ``uint8`` renderings of the normalized data
(which mixes a rescaling and a ``data_range`` of 255 vs 256 into every number).
Here the prediction is denormalized back to HU first, so MAE is literally
"HU error" and is comparable across runs, papers and anatomies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class MetricResult:
    mae_hu: float = float("nan")
    psnr_hu: float = float("nan")
    ssim: float = float("nan")
    n_voxels: int = 0
    per_slice: Dict[str, list] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, float]:
        return {"mae_hu": self.mae_hu, "psnr_hu": self.psnr_hu,
                "ssim": self.ssim, "n_voxels": self.n_voxels}


def masked_mae(pred_hu: np.ndarray, ref_hu: np.ndarray,
               mask: Optional[np.ndarray] = None) -> float:
    m = np.isfinite(pred_hu) & np.isfinite(ref_hu)
    if mask is not None:
        m &= mask.astype(bool)
    if not m.any():
        return float("nan")
    return float(np.abs(pred_hu[m] - ref_hu[m]).mean())


def masked_psnr(pred_hu: np.ndarray, ref_hu: np.ndarray,
                mask: Optional[np.ndarray] = None,
                data_range: float = 4000.0) -> float:
    """PSNR over the HU window span (default 4000 HU for [-1000, 3000])."""
    m = np.isfinite(pred_hu) & np.isfinite(ref_hu)
    if mask is not None:
        m &= mask.astype(bool)
    if not m.any():
        return float("nan")
    mse = float(np.mean((pred_hu[m] - ref_hu[m]) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def volume_metrics(pred_hu: np.ndarray, ref_hu: np.ndarray,
                   mask: Optional[np.ndarray] = None,
                   ssim_stride: int = 4,
                   psnr_data_range: float = 4000.0) -> MetricResult:
    """MAE/PSNR in HU plus a slice-sampled SSIM (SSIM is computed in torch)."""
    res = MetricResult()
    m = mask.astype(bool) if mask is not None else np.ones(pred_hu.shape, bool)
    res.n_voxels = int(m.sum())
    res.mae_hu = masked_mae(pred_hu, ref_hu, m)
    res.psnr_hu = masked_psnr(pred_hu, ref_hu, m, psnr_data_range)

    zs = list(range(0, pred_hu.shape[0], max(int(ssim_stride), 1)))
    try:
        import torch
        from nextrt.cbct.losses import ssim as _ssim

        vals = []
        for z in zs:
            if not m[z].any():
                continue
            a, b = pred_hu[z], ref_hu[z]
            t = lambda v: torch.from_numpy(np.ascontiguousarray(v))[None, None].float()
            vals.append(float(_ssim(t(a), t(b), data_range=psnr_data_range).item()))
        if vals:
            res.ssim = float(np.mean(vals))
    except Exception:
        pass
    return res


def slice_coherence_metrics(pred_hu: np.ndarray, ref_hu: np.ndarray,
                            mask: Optional[np.ndarray] = None,
                            plane_stride: int = 8,
                            ss: float = 1.0,
                            psnr_data_range: float = 4000.0) -> Dict[str, float]:
    """Through-plane coherence + cross-plane structural scores.

    Per-slice MAE/PSNR/SSIM cannot see slice-to-slice flicker: a volume can be
    razor sharp on every axial slice and still be visually inconsistent in
    coronal/sagittal views. These four numbers make that property measurable.

    Keys
    ----
    ``z_grad_mae``
        mean |d/dz pred - d/dz ref| in HU (inside the mask). The quantity the
        training ``lambda_z_grad`` term optimises, reported rather than assumed.
    ``z_grad_ratio``
        mean|d/dz pred| / mean|d/dz ref| inside the mask. ~1.0 = same
        through-plane sharpness as the reference; <1 = smoother than truth
        (the "3D looks blurry" signature), >1 = noisier/flickering.
    ``ssim_coronal`` / ``ssim_sagittal``
        single-scale SSIM averaged over coronal (fixed y) and sagittal (fixed x)
        planes. Axial-plane SSIM is dominated by in-plane texture; these are the
        views where cross-slice inconsistency actually shows up.
    """
    m = mask.astype(bool) if mask is not None else np.ones(pred_hu.shape, bool)
    out = {"z_grad_mae": float("nan"), "z_grad_ratio": float("nan"),
           "ssim_coronal": float("nan"), "ssim_sagittal": float("nan")}

    if pred_hu.shape[0] >= 2:
        mz = m[1:] & m[:-1]
        if mz.any():
            dz_p = pred_hu[1:] - pred_hu[:-1]
            dz_r = ref_hu[1:] - ref_hu[:-1]
            out["z_grad_mae"] = float(np.abs(dz_p[mz] - dz_r[mz]).mean())
            denom = float(np.abs(dz_r[mz]).mean())
            num = float(np.abs(dz_p[mz]).mean())
            if denom > 1e-6:
                out["z_grad_ratio"] = num / denom

    try:
        import torch

        from nextrt.cbct.losses import ssim as _ssim

        def _plane_ssim(a: np.ndarray, b: np.ndarray) -> float:
            t = lambda v: torch.from_numpy(  # noqa: E731
                np.ascontiguousarray(v))[None, None].float()
            return float(_ssim(t(a), t(b), data_range=psnr_data_range).item())

        # coronal: fix y, image is (z, x); sagittal: fix x, image is (z, y).
        ny, nx = pred_hu.shape[1], pred_hu.shape[2]
        cor, sag = [], []
        for y in range(ny // 8, ny - ny // 8, max(int(plane_stride), 1)):
            if m[:, y, :].mean() > 0.2:
                cor.append(_plane_ssim(pred_hu[:, y, :], ref_hu[:, y, :]))
        for x in range(nx // 8, nx - nx // 8, max(int(plane_stride), 1)):
            if m[:, :, x].mean() > 0.2:
                sag.append(_plane_ssim(pred_hu[:, :, x], ref_hu[:, :, x]))
        if cor:
            out["ssim_coronal"] = float(np.mean(cor))
        if sag:
            out["ssim_sagittal"] = float(np.mean(sag))
    except Exception:
        pass
    return out


def _surface_area_mm2(vol: np.ndarray, thr: float,
                      spacing: tuple = (3.0, 1.0, 1.0)) -> float:
    """Voxel-face surface area of the ``vol > thr`` region, in mm^2.

    Jagged / slice-inconsistent boundaries create more faces than a smooth
    boundary enclosing the same volume, so this is a direct proxy for
    "plausible, continuous organ surface" without needing a mesh.
    """
    b = vol > thr
    if not b.any():
        return 0.0
    sz, sy, sx = spacing
    a_x = b[:, :, 1:] != b[:, :, :-1]      # faces normal to x: area dy*dz
    a_y = b[:, 1:, :] != b[:, :-1, :]      # faces normal to y: area dx*dz
    a_z = b[1:, :, :] != b[:-1, :, :]      # faces normal to z: area dx*dy
    return float(a_x.sum() * (sy * sz) + a_y.sum() * (sx * sz) + a_z.sum() * (sx * sy))


def _slice_perimeters(vol: np.ndarray, thr: float) -> np.ndarray:
    """Per-slice boundary length proxy (count of boundary voxels), axis 0 = z."""
    b = vol > thr
    out = np.zeros(b.shape[0], dtype=np.float64)
    for z in range(b.shape[0]):
        s = b[z]
        if not s.any():
            continue
        er = s.copy()
        er[1:, :] &= s[:-1, :]
        er[:-1, :] &= s[1:, :]
        er[:, 1:] &= s[:, :-1]
        er[:, :-1] &= s[:, 1:]
        out[z] = float((s & ~er).sum())
    return out


def _centroid_jitter(vol: np.ndarray, thr: float,
                     spacing: tuple = (3.0, 1.0, 1.0)) -> float:
    """Mean per-slice displacement of the ``vol > thr`` centroid, in mm.

    This is the closest cheap proxy for "the organ stays in one place through
    the volume": a prediction whose organ outline hops left/right between
    adjacent slices produces a large value, a smooth volume does not.
    """
    b = vol > thr
    sz, sy, sx = spacing
    cents = []
    for z in range(b.shape[0]):
        s = b[z]
        n = int(s.sum())
        if n < 20:
            continue
        ys, xs = np.nonzero(s)
        cents.append((ys.mean() * sy, xs.mean() * sx))
    if len(cents) < 2:
        return float("nan")
    d = np.abs(np.diff(np.asarray(cents), axis=0))
    return float(np.hypot(d[:, 0], d[:, 1]).mean())


def structure_metrics(pred_hu: np.ndarray, ref_hu: np.ndarray,
                      mask: Optional[np.ndarray] = None,
                      thresholds: tuple = (-500.0, 150.0),
                      spacing: tuple = (3.0, 1.0, 1.0)) -> Dict[str, float]:
    """Organ-surface continuity: jaggedness, size wobble and position jitter.

    Why these and not SSIM: a prediction can match the reference's *average*
    through-plane gradient while its organ boundaries jump between slices, and
    axial MAE/PSNR/SSIM are blind to that. Humans are very sensitive to the
    wobble, not to small blur.

    For each iso-level ``thr`` (default -500 HU = lung/soft-tissue, +150 HU =
    soft-tissue/bone):

    ``area_ratio_<thr>``
        surface area of ``pred > thr`` divided by that of ``ref > thr``.
        > 1 => boundaries are more jagged than the reference (flicker),
        < 1 => smoother than the reference.
    ``perim_cv_ratio_<thr>``
        coefficient of variation of the per-slice boundary length along Z,
        pred / ref (organ growing/shrinking abruptly slice to slice).
    ``centroid_jitter_ratio_<thr>``
        mean per-slice centroid displacement along Z, pred / ref, in mm/mm.
        The most direct "does the organ stay put through the volume" number.
    """
    m = mask.astype(bool) if mask is not None else None
    p = pred_hu if m is None else np.where(m, pred_hu, -2000.0).astype(np.float32)
    r = ref_hu if m is None else np.where(m, ref_hu, -2000.0).astype(np.float32)
    out: Dict[str, float] = {}
    for thr in thresholds:
        tag = f"{int(thr)}"
        pa, ra = _surface_area_mm2(p, thr, spacing), _surface_area_mm2(r, thr, spacing)
        out[f"area_ratio_{tag}"] = float(pa / ra) if ra > 1e-6 else float("nan")
        pp, rp = _slice_perimeters(p, thr), _slice_perimeters(r, thr)
        cavg = float(pp.mean()) if pp.mean() > 1e-9 else float("nan")
        ravg = float(rp.mean()) if rp.mean() > 1e-9 else float("nan")
        if np.isfinite(cavg) and np.isfinite(ravg):
            cp = float(pp.std() / cavg)
            cr = float(rp.std() / ravg)
            out[f"perim_cv_ratio_{tag}"] = float(cp / cr) if cr > 1e-9 else float("nan")
        else:
            out[f"perim_cv_ratio_{tag}"] = float("nan")
        pj, rj = _centroid_jitter(p, thr, spacing), _centroid_jitter(r, thr, spacing)
        out[f"centroid_jitter_mm_{tag}"] = float(pj)
        out[f"centroid_jitter_ratio_{tag}"] = (
            float(pj / rj) if (np.isfinite(pj) and np.isfinite(rj) and rj > 1e-6)
            else float("nan"))
    return out


def z_edge_coherence(pred_hu: np.ndarray, ref_hu: np.ndarray,
                     mask: Optional[np.ndarray] = None,
                     alpha: float = 20.0) -> Dict[str, float]:
    """Through-plane *edge-structure* consistency (scale-invariant).

    For each pair of adjacent slices, compare the in-plane image gradient of
    slice z with that of z+1 at the same (x, y):

        cos = mean( (g_z . g_z+1) / (|g_z| |g_z+1|) )   over shared-edge voxels

    Real anatomy has a smooth surface, so the gradient at a given (x, y) on
    consecutive slices points in the same direction -> cos2 close to 1. A
    prediction that flickers produces decorrelated gradients -> cos2 much lower.
    Unlike a magnitude-based metric this is invariant to overall sharpness, so
    it isolates *continuity* from *smoothness*.

    ``alpha`` (HU) floors the normalisation so quantum noise in flat regions
    does not dominate; 20 HU is the soft-tissue contrast scale.

    Returns ``cos2_pred``, ``cos2_ref`` and ``cos2_drop = cos2_ref - cos2_pred``
    (0 = as continuous as the reference, larger = more flicker).
    """
    m = mask.astype(bool) if mask is not None else np.ones(pred_hu.shape, bool)

    def _cos2(vol: np.ndarray) -> float:
        num, den, wsum = 0.0, 0.0, 0.0
        for z in range(vol.shape[0] - 1):
            a, b = vol[z], vol[z + 1]
            gax = a[1:-1, 2:] - a[1:-1, :-2]
            gay = a[2:, 1:-1] - a[:-2, 1:-1]
            gbx = b[1:-1, 2:] - b[1:-1, :-2]
            gby = b[2:, 1:-1] - b[:-2, 1:-1]
            mm = m[z, 1:-1, 1:-1] & m[z + 1, 1:-1, 1:-1]
            if not mm.any():
                continue
            mag_a = np.sqrt(gax ** 2 + gay ** 2)
            mag_b = np.sqrt(gbx ** 2 + gby ** 2)
            # Shared-edge voxels only (both slices carry a real gradient).
            # Note: cos^2 would average 0.5 for *random* directions, which makes
            # noisy predictions look coherent, so use the SIGNED cosine:
            # +1 = same edge direction, 0 = unrelated, -1 = opposite.
            mm &= (mag_a > alpha) & (mag_b > alpha)
            if not mm.any():
                continue
            dot = gax * gbx + gay * gby
            na = np.sqrt(mag_a ** 2 + alpha ** 2)
            nb = np.sqrt(mag_b ** 2 + alpha ** 2)
            num += float((dot / (na * nb))[mm].sum())
            wsum += float(mm.sum())
        return num / wsum if wsum > 0 else float("nan")

    cp, cr = _cos2(pred_hu), _cos2(ref_hu)
    return {"cos2_pred": cp, "cos2_ref": cr,
            "cos2_drop": float(cr - cp) if np.isfinite(cp) and np.isfinite(cr)
            else float("nan")}


def format_result(name: str, r: MetricResult) -> str:
    return (f"{name:24s} MAE={r.mae_hu:7.2f} HU  PSNR={r.psnr_hu:6.2f} dB "
            f"(HU window)  SSIM={r.ssim:5.3f}  n={r.n_voxels/1e6:6.1f}M")
