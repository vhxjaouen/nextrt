"""Subject discovery and a frozen train/val/test split.

The split is patient-level (never slice-level) and seeded, and it is written to
``<cache>/manifest.json`` once.  Training always reads that file, so a run can
be reproduced long after the dataset was scanned.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

import numpy as np

MANIFEST_VERSION = 1


def _subject_dirs(root: str, anatomy: str) -> List[str]:
    base = os.path.join(root, anatomy)
    if not os.path.isdir(base):
        return []
    out = []
    for name in sorted(os.listdir(base)):
        d = os.path.join(base, name)
        if not os.path.isdir(d):
            continue
        out.append(name)
    return out


def discover(cfg) -> List[Dict[str, str]]:
    """Return every subject that actually has both a CBCT and a registered CT."""
    entries: List[Dict[str, str]] = []
    for anatomy in cfg.data.anatomies:
        base = os.path.join(cfg.data.root, anatomy)
        for name in _subject_dirs(cfg.data.root, anatomy):
            src = os.path.join(base, name, cfg.data.src_fname)
            tgt = os.path.join(base, name, cfg.data.tgt_fname)
            if not (os.path.isfile(src) and os.path.isfile(tgt)):
                continue
            mask = os.path.join(base, name, cfg.data.mask_fname)
            entries.append({
                "uid": f"{anatomy}_{name}",
                "anatomy": anatomy,
                "subject": name,
                "src": src,
                "tgt": tgt,
                "mask": mask if os.path.isfile(mask) else "",
            })
    return entries


def assign_splits(cfg, entries: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Deterministically label each entry train/val/test, per anatomy."""
    rng = np.random.default_rng(cfg.data.seed)
    by_anat: Dict[str, List[Dict[str, str]]] = {}
    for e in entries:
        by_anat.setdefault(e["anatomy"], []).append(e)

    for anatomy in sorted(by_anat):
        pool = list(by_anat[anatomy])
        idx = np.arange(len(pool))
        rng.shuffle(idx)
        pool = [pool[i] for i in idx]
        if cfg.data.max_subjects_per_anatomy:
            pool = pool[: cfg.data.max_subjects_per_anatomy]

        n_val = min(cfg.data.n_val_per_anatomy, max(0, len(pool) - 1))
        n_test = min(cfg.data.n_test_per_anatomy, max(0, len(pool) - 1 - n_val))

        for i, e in enumerate(pool):
            if i < n_val:
                e["split"] = "val"
            elif i < n_val + n_test:
                e["split"] = "test"
            else:
                e["split"] = "train"
        for e in by_anat[anatomy]:
            e.setdefault("split", "unused")
        by_anat[anatomy] = pool

    used = {e["uid"] for pool in by_anat.values() for e in pool}
    return [e for e in entries if e["uid"] in used]


def build_manifest(cfg, force: bool = False) -> Dict[str, Any]:
    if os.path.isfile(cfg.manifest_path) and not force:
        return load_manifest(cfg.manifest_path)

    entries = assign_splits(cfg, discover(cfg))
    counts: Dict[str, Dict[str, int]] = {}
    for e in entries:
        counts.setdefault(e["anatomy"], {}).setdefault(e["split"], 0)
        counts[e["anatomy"]][e["split"]] += 1

    man = {
        "version": MANIFEST_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": os.path.abspath(cfg.data.root),
        "seed": int(cfg.data.seed),
        "src_fname": cfg.data.src_fname,
        "tgt_fname": cfg.data.tgt_fname,
        "entries": entries,
        "counts": counts,
    }
    os.makedirs(os.path.dirname(cfg.manifest_path), exist_ok=True)
    with open(cfg.manifest_path, "w") as fh:
        json.dump(man, fh, indent=1)
    return man


def load_manifest(path: str) -> Dict[str, Any]:
    with open(path, "r") as fh:
        man = json.load(fh)
    if man.get("version") != MANIFEST_VERSION:
        raise RuntimeError(
            f"manifest {path} has version {man.get('version')}, "
            f"expected {MANIFEST_VERSION}; rebuild it")
    return man


def split_entries(man: Dict[str, Any], split: str) -> List[Dict[str, str]]:
    return [e for e in man["entries"] if e.get("split") == split]
