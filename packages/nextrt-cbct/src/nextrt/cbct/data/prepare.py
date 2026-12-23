"""One-off preprocessing: NIfTI -> float16 ``[-1, 1]`` volumes.

The heavy lifting (gzip decompression, reorientation, HU -> normalized
mapping) happens exactly once.  Training then only reads ``float16`` slices
with ``np.load(mmap_mode='r')``, which is what makes the precomputed cache worth
its disk: a slice of a ``(Z, Y, X)`` array is one contiguous, seek-free read.

Deliberate choice: values are **not clipped** here.  Clipping to the HU window
is a *training* transform, while evaluation needs the true HU outside the
window, so the cache keeps the full range and ``dataset.py`` clips on the fly.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np

CACHE_VERSION = 2


def hu_to_norm(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Physical HU -> ``[-1, 1]`` (same mapping as ScaleIntensityRanged)."""
    span = max(hi - lo, 1e-8)
    return ((values - lo) / span * 2.0 - 1.0).astype(np.float32)


def norm_to_hu(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-8)
    return ((values + 1.0) / 2.0 * span + lo).astype(np.float32)


def _load_xyz(path: str) -> np.ndarray:
    import nibabel as nib

    img = nib.load(path)
    return np.asanyarray(img.dataobj, dtype=np.float32)


def _to_zyx(arr_xyz: np.ndarray) -> np.ndarray:
    """NIfTI gives (X, Y, Z); storing (Z, Y, X) makes z-slices contiguous."""
    if arr_xyz.ndim == 4:                 # drop a trailing singleton t
        arr_xyz = arr_xyz[..., 0]
    return np.ascontiguousarray(np.transpose(arr_xyz, (2, 1, 0)))


def _body_fraction(mask_zyx: Optional[np.ndarray], src_zyx: np.ndarray) -> np.ndarray:
    """Fraction of non-air voxels per slice (used to drop empty slices)."""
    if mask_zyx is not None:
        return (mask_zyx > 0.5).mean(axis=(1, 2)).astype(np.float32)
    return (src_zyx > -400.0).mean(axis=(1, 2)).astype(np.float32)


def prepare_subject(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry point: normalize one subject and write the cache files."""
    cfg_dict = task["cfg"]
    lo, hi = cfg_dict["hu_clip"]
    uid = task["uid"]
    vol_dir = task["vol_dir"]
    os.makedirs(vol_dir, exist_ok=True)
    os.makedirs(task["geom_dir"], exist_ok=True)

    src = _to_zyx(_load_xyz(task["src"]))
    tgt = _to_zyx(_load_xyz(task["tgt"]))
    if src.shape != tgt.shape:
        raise RuntimeError(f"{uid}: CBCT {src.shape} != CT {tgt.shape} (not aligned)")

    mask = None
    if task["mask"] and os.path.isfile(task["mask"]):
        mask = _to_zyx(_load_xyz(task["mask"]))
        if mask.shape != src.shape:
            mask = None

    src_n = hu_to_norm(src, lo, hi)
    tgt_n = hu_to_norm(tgt, lo, hi)

    src_path = os.path.join(vol_dir, f"{uid}__src.npy")
    tgt_path = os.path.join(vol_dir, f"{uid}__tgt.npy")
    np.save(src_path, src_n.astype(np.float16))
    np.save(tgt_path, tgt_n.astype(np.float16))

    mask_path = ""
    if mask is not None and task["save_mask"]:
        mask_path = os.path.join(vol_dir, f"{uid}__mask.npy")
        np.save(mask_path, (mask > 0.5).astype(np.uint8))

    import nibabel as nib

    hdr = nib.load(task["tgt"])
    record = {
        "uid": uid,
        "anatomy": task["anatomy"],
        "split": task["split"],
        "shape_zyx": list(src.shape),
        "src": src_path,
        "tgt": tgt_path,
        "mask": mask_path,
        # Physical geometry, so predictions can be written back as a NIfTI.
        "spacing": [float(x) for x in hdr.header.get_zooms()[:3]],
        "affine": [[float(v) for v in row] for row in hdr.affine],
        "hu_clip": [float(lo), float(hi)],
        "body_frac": _body_fraction(mask, src_n).tolist(),
    }
    with open(os.path.join(task["geom_dir"], f"{uid}.json"), "w") as fh:
        json.dump(record, fh)
    return record


def prepare_all(cfg, workers: int = 8, force: bool = False,
                verbose: bool = True) -> Dict[str, Any]:
    """Build the full cache described by the manifest."""
    from nextrt.cbct.data.manifest import build_manifest

    man = build_manifest(cfg, force=False)
    root = cfg.cache_root
    vol_dir = os.path.join(root, "vols")
    geom_dir = os.path.join(root, "geom")
    os.makedirs(vol_dir, exist_ok=True)
    os.makedirs(geom_dir, exist_ok=True)

    tasks: List[Dict[str, Any]] = []
    done: Dict[str, Any] = {}
    for e in man["entries"]:
        uid = e["uid"]
        src_p = os.path.join(vol_dir, f"{uid}__src.npy")
        geom_p = os.path.join(geom_dir, f"{uid}.json")
        if not force and os.path.isfile(src_p) and os.path.isfile(geom_p):
            with open(geom_p) as fh:
                done[uid] = json.load(fh)
            continue
        tasks.append({
            "uid": uid, "anatomy": e["anatomy"], "split": e["split"],
            "src": e["src"], "tgt": e["tgt"], "mask": e["mask"],
            "vol_dir": vol_dir, "geom_dir": geom_dir,
            # Only held-out subjects need the mask (masked metrics / filtering).
            "save_mask": e["split"] in ("val", "test"),
            "cfg": {"hu_clip": tuple(cfg.data.hu_clip)},
        })

    if verbose and tasks:
        print(f"preparing {len(tasks)} subjects ({len(done)} already cached), "
              f"{workers} workers")

    t0 = time.time()
    for i, rec in enumerate(_map(prepare_subject, tasks, workers), start=1):
        done[rec["uid"]] = rec
        if verbose and (i % 25 == 0 or i == len(tasks)):
            rate = i / max(time.time() - t0, 1e-6)
            print(f"  {i}/{len(tasks)}  ({rate:.1f} subj/s)")

    index = {
        "version": CACHE_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hu_clip": [float(cfg.data.hu_clip[0]), float(cfg.data.hu_clip[1])],
        "subjects": done,
    }
    with open(cfg.index_path, "w") as fh:
        json.dump(index, fh)
    if verbose:
        print(f"cache index -> {cfg.index_path} ({len(done)} subjects)")
    return index


def _map(fn, tasks, workers):
    if workers <= 1 or not tasks:
        for t in tasks:
            yield fn(t)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for out in pool.map(fn, tasks, chunksize=1):
            yield out


def load_index(cfg) -> Dict[str, Any]:
    if not os.path.isfile(cfg.index_path):
        raise FileNotFoundError(
            f"no cache index at {cfg.index_path}; run `nextrt prepare` first")
    with open(cfg.index_path) as fh:
        idx = json.load(fh)
    if idx.get("version") != CACHE_VERSION:
        raise RuntimeError(
            f"cache {cfg.index_path} version {idx.get('version')} != "
            f"{CACHE_VERSION}; rebuild it")
    if list(idx["hu_clip"]) != [float(cfg.data.hu_clip[0]), float(cfg.data.hu_clip[1])]:
        raise RuntimeError("cache HU window differs from the config; rebuild it")
    return idx
