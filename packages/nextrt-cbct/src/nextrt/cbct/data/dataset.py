"""2D training samples read straight from the float16 volume cache."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

# Per-worker memmap cache: np.load(mmap_mode) is cheap but not free, and a
# DataLoader worker revisits the same subject many times.
_MMAP_CACHE: Dict[str, np.ndarray] = {}
_MMAP_CACHE_MAX = 24


def _mmap(path: str) -> np.ndarray:
    arr = _MMAP_CACHE.get(path)
    if arr is None:
        arr = np.load(path, mmap_mode="r")
        if len(_MMAP_CACHE) >= _MMAP_CACHE_MAX:
            _MMAP_CACHE.pop(next(iter(_MMAP_CACHE)))
        _MMAP_CACHE[path] = arr
    return arr


def _rand_crop(arr: np.ndarray, patch: int, rng: np.random.Generator
               ) -> np.ndarray:
    """Random ``patch x patch`` crop, edge-padding when the slice is smaller."""
    h, w = arr.shape
    if h < patch or w < patch:
        pad_h = max(patch - h, 0)
        pad_w = max(patch - w, 0)
        arr = np.pad(np.asarray(arr), ((0, pad_h), (0, pad_w)), mode="edge")
        h, w = arr.shape
    y = int(rng.integers(0, h - patch + 1))
    x = int(rng.integers(0, w - patch + 1))
    return arr[y:y + patch, x:x + patch]


class SlicePairDataset2D(Dataset):
    """Yields aligned (CBCT, CT) 2D patches from pre-normalized volumes.

    Values in the cache are unclipped ``[-1, 1]``-scaled HU; the clip is applied
    here so that training matches ``ScaleIntensityRanged(..., clip=True)``.
    """

    def __init__(self, index: Dict[str, Any], split: str = "train", patch: int = 256,
                 augment: bool = True, flip_prob: float = 0.5, rotate90: bool = False,
                 min_body_frac: float = 0.01, seed: int = 29100,
                 subjects: Optional[List[str]] = None,
                 anatomies: Optional[Tuple[str, ...]] = None):
        self.split = split
        self.patch = int(patch)
        self.augment = bool(augment) and split == "train"
        self.flip_prob = float(flip_prob)
        self.rotate90 = bool(rotate90)
        self.seed = int(seed)
        self.epoch = 0
        self.hu_clip = list(index.get("hu_clip", [-1000.0, 3000.0]))
        allowed_anat = set(anatomies) if anatomies else None

        self.items: List[Tuple[str, int]] = []
        self.subjects: Dict[str, Dict[str, Any]] = {}
        for uid, rec in index["subjects"].items():
            if rec.get("split") != split:
                continue
            if allowed_anat and rec.get("anatomy") not in allowed_anat:
                continue
            if subjects and uid not in subjects:
                continue
            bf = rec.get("body_frac") or []
            keep = [z for z, f in enumerate(bf) if f >= min_body_frac] or list(
                range(rec["shape_zyx"][0]))
            for z in keep:
                self.items.append((uid, z))
            self.subjects[uid] = rec

        if not self.items:
            raise RuntimeError(f"no {split} slices in the cache")

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        uid, z = self.items[i]
        rec = self.subjects[uid]
        rng = np.random.default_rng((self.seed, self.epoch, i))

        src = np.asarray(_mmap(rec["src"])[z], dtype=np.float32)
        tgt = np.asarray(_mmap(rec["tgt"])[z], dtype=np.float32)

        # Random crop applied identically to both images.
        h, w = src.shape
        p = self.patch
        if h < p or w < p:
            src = np.pad(src, ((0, max(p - h, 0)), (0, max(p - w, 0))), mode="edge")
            tgt = np.pad(tgt, ((0, max(p - h, 0)), (0, max(p - w, 0))), mode="edge")
            h = w = p
        y = int(rng.integers(0, h - p + 1))
        x = int(rng.integers(0, w - p + 1))
        src = src[y:y + p, x:x + p]
        tgt = tgt[y:y + p, x:x + p]

        if self.augment:
            if rng.random() < self.flip_prob:
                src = src[:, ::-1]
                tgt = tgt[:, ::-1]
            if rng.random() < self.flip_prob:
                src = src[::-1, :]
                tgt = tgt[::-1, :]
            if self.rotate90:
                k = int(rng.integers(0, 4))
                if k:
                    src = np.rot90(src, k)
                    tgt = np.rot90(tgt, k)

        lo, hi = self.hu_clip
        src = np.clip(src, -1.0, 1.0)[None].copy()
        tgt = np.clip(tgt, -1.0, 1.0)[None].copy()
        return {
            "src": torch.from_numpy(src),
            "tgt": torch.from_numpy(tgt),
            "uid": uid,
            "z": z,
        }


class PatchPairDataset3D(Dataset):
    """Yields aligned `(CBCT, CT)` 3D slabs `(1, D, H, W)` from the float16 cache.

    Each item is anchored on a valid body slice `z` and extracts a contiguous
    `patch_z` slab `[z0 : z0 + patch_z]` (replicate-padded along Z only if the
    volume itself has fewer than `patch_z` slices). Because the cached `.npy`
    arrays are stored in `(Z, Y, X)` order, reading a contiguous Z slab is a
    single sequential memmap slice.
    """

    def __init__(self, index: Dict[str, Any], split: str = "train",
                 patch: int = 256, patch_z: int = 16,
                 augment: bool = True, flip_prob: float = 0.0,
                 min_body_frac: float = 0.01, seed: int = 29100,
                 subjects: Optional[List[str]] = None,
                 anatomies: Optional[Tuple[str, ...]] = None,
                 load_orig: bool = False):
        self.split = split
        self.patch = int(patch)
        self.patch_z = int(patch_z)
        self.augment = bool(augment) and split == "train"
        self.flip_prob = float(flip_prob)
        self.seed = int(seed)
        self.epoch = 0
        self.load_orig = bool(load_orig)
        allowed_anat = set(anatomies) if anatomies else None

        self.items: List[Tuple[str, int]] = []
        self.subjects: Dict[str, Dict[str, Any]] = {}
        for uid, rec in index["subjects"].items():
            if rec.get("split") != split:
                continue
            if allowed_anat and rec.get("anatomy") not in allowed_anat:
                continue
            if subjects and uid not in subjects:
                continue
            z_total = int(rec["shape_zyx"][0])
            bf = rec.get("body_frac") or []
            keep = [z for z, f in enumerate(bf) if f >= min_body_frac] or list(
                range(z_total))
            # Convert center/anchor slice z into a valid slab start z0
            max_z0 = max(0, z_total - self.patch_z)
            seen_z0 = set()
            for z in keep:
                z0 = min(max(0, z - self.patch_z // 2), max_z0)
                if z0 not in seen_z0:
                    seen_z0.add(z0)
                    self.items.append((uid, z0))
            self.subjects[uid] = rec

        if not self.items:
            raise RuntimeError(f"no {split} 3D slabs in the cache")

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        uid, z0 = self.items[i]
        rec = self.subjects[uid]
        rng = np.random.default_rng((self.seed, self.epoch, i))

        src_vol = _mmap(rec["src"])
        tgt_vol = _mmap(rec["tgt"])
        orig_path = rec.get("orig") if self.load_orig else None
        orig_vol = _mmap(orig_path) if (orig_path and os.path.isfile(orig_path)) else None
        z_total, h, w = src_vol.shape
        pz = self.patch_z
        p = self.patch

        z_end = min(z_total, z0 + pz)
        src = np.asarray(src_vol[z0:z_end], dtype=np.float32)
        tgt = np.asarray(tgt_vol[z0:z_end], dtype=np.float32)
        orig = (np.asarray(orig_vol[z0:z_end], dtype=np.float32)
                if orig_vol is not None else None)
        if src.shape[0] < pz:
            pad_z = pz - src.shape[0]
            src = np.pad(src, ((0, pad_z), (0, 0), (0, 0)), mode="edge")
            tgt = np.pad(tgt, ((0, pad_z), (0, 0), (0, 0)), mode="edge")
            if orig is not None:
                orig = np.pad(orig, ((0, pad_z), (0, 0), (0, 0)), mode="edge")

        if h < p or w < p:
            pad_h = max(p - h, 0)
            pad_w = max(p - w, 0)
            src = np.pad(src, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            tgt = np.pad(tgt, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            if orig is not None:
                orig = np.pad(orig, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            _, h, w = src.shape

        y = int(rng.integers(0, h - p + 1))
        x = int(rng.integers(0, w - p + 1))
        src = src[:, y:y + p, x:x + p]
        tgt = tgt[:, y:y + p, x:x + p]
        if orig is not None:
            orig = orig[:, y:y + p, x:x + p]

        if self.augment:
            if rng.random() < self.flip_prob:
                src = src[:, :, ::-1]
                tgt = tgt[:, :, ::-1]
                if orig is not None:
                    orig = orig[:, :, ::-1]
            if rng.random() < self.flip_prob:
                src = src[:, ::-1, :]
                tgt = tgt[:, ::-1, :]
                if orig is not None:
                    orig = orig[:, ::-1, :]

        src = np.clip(src, -1.0, 1.0)[None].copy()
        tgt = np.clip(tgt, -1.0, 1.0)[None].copy()
        out = {
            "src": torch.from_numpy(src),
            "tgt": torch.from_numpy(tgt),
            "uid": uid,
            "z": z0,
        }
        if orig is not None:
            out["orig"] = torch.from_numpy(np.clip(orig, -1.0, 1.0)[None].copy())
        return out


class PatchPairDataset25D(Dataset):
    """2.5D samples: a stack of ``n_slices`` adjacent CT/CBCT slices as channels.

    Yields ``src`` of shape ``(n_slices, H, W)`` and ``tgt`` of shape ``(1, H, W)``
    (the centre slice only).  Edges of the volume are handled by replicate
    padding along Z, so every valid body slice can be a sample centre.
    """

    def __init__(self, index: Dict[str, Any], split: str = "train", patch: int = 256,
                 n_slices: int = 5, augment: bool = True, flip_prob: float = 0.0,
                 min_body_frac: float = 0.01, seed: int = 29100,
                 subjects: Optional[List[str]] = None,
                 anatomies: Optional[Tuple[str, ...]] = None):
        if n_slices % 2 != 1:
            raise ValueError(f"n_slices must be odd, got {n_slices}")
        self.split = split
        self.patch = int(patch)
        self.n_slices = int(n_slices)
        self.half = self.n_slices // 2
        self.augment = bool(augment) and split == "train"
        self.flip_prob = float(flip_prob)
        self.seed = int(seed)
        self.epoch = 0
        allowed_anat = set(anatomies) if anatomies else None

        self.items: List[Tuple[str, int]] = []
        self.subjects: Dict[str, Dict[str, Any]] = {}
        for uid, rec in index["subjects"].items():
            if rec.get("split") != split:
                continue
            if allowed_anat and rec.get("anatomy") not in allowed_anat:
                continue
            if subjects and uid not in subjects:
                continue
            bf = rec.get("body_frac") or []
            keep = [z for z, f in enumerate(bf) if f >= min_body_frac] or list(
                range(rec["shape_zyx"][0]))
            for z in keep:
                self.items.append((uid, z))
            self.subjects[uid] = rec

        if not self.items:
            raise RuntimeError(f"no {split} slices in the cache")

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        uid, z = self.items[i]
        rec = self.subjects[uid]
        rng = np.random.default_rng((self.seed, self.epoch, i))

        src_vol = _mmap(rec["src"])
        tgt_vol = _mmap(rec["tgt"])
        z_total = src_vol.shape[0]
        lo_z = z - self.half
        zs = [min(max(zz, 0), z_total - 1) for zz in range(lo_z, lo_z + self.n_slices)]

        src = np.asarray(src_vol[zs], dtype=np.float32)      # (n_slices, H, W)
        tgt = np.asarray(tgt_vol[z], dtype=np.float32)[None]  # (1, H, W)

        h, w = src.shape[-2:]
        p = self.patch
        if h < p or w < p:
            pad_h, pad_w = max(p - h, 0), max(p - w, 0)
            src = np.pad(src, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            tgt = np.pad(tgt, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            h, w = src.shape[-2:]

        y = int(rng.integers(0, h - p + 1))
        x = int(rng.integers(0, w - p + 1))
        src = src[:, y:y + p, x:x + p]
        tgt = tgt[:, y:y + p, x:x + p]

        if self.augment:
            if rng.random() < self.flip_prob:
                src, tgt = src[:, :, ::-1], tgt[:, :, ::-1]
            if rng.random() < self.flip_prob:
                src, tgt = src[:, ::-1, :], tgt[:, ::-1, :]

        src = np.clip(src, -1.0, 1.0).copy()
        tgt = np.clip(tgt, -1.0, 1.0).copy()
        return {
            "src": torch.from_numpy(src),
            "tgt": torch.from_numpy(tgt),
            "uid": uid,
            "z": z,
        }


class VolumeReader:
    """Whole-volume access for validation (HU-space metrics, NIfTI export)."""

    def __init__(self, rec: Dict[str, Any]):
        self.rec = rec

    def src(self) -> np.ndarray:
        return np.asarray(np.load(self.rec["src"], mmap_mode="r"), dtype=np.float32)

    def tgt(self) -> np.ndarray:
        return np.asarray(np.load(self.rec["tgt"], mmap_mode="r"), dtype=np.float32)

    def mask(self) -> Optional[np.ndarray]:
        p = self.rec.get("mask") or ""
        if not p or not os.path.isfile(p):
            return None
        return np.load(p, mmap_mode="r")[...] > 0.5

    def hu(self, arr: np.ndarray) -> np.ndarray:
        lo, hi = self.rec.get("hu_clip", [-1000.0, 3000.0])
        return ((arr + 1.0) / 2.0 * max(hi - lo, 1e-8) + lo).astype(np.float32)

    def save_nifti(self, arr_zyx: np.ndarray, path: str) -> None:
        """Write a (Z, Y, X) array back as NIfTI using the cached geometry."""
        import nibabel as nib

        aff = np.array(self.rec["affine"], dtype=np.float32)
        # The cached affine maps (X, Y, Z) -> world; our arrays are (Z, Y, X).
        img = nib.Nifti1Image(np.transpose(arr_zyx, (2, 1, 0)), aff)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        nib.save(img, path)
