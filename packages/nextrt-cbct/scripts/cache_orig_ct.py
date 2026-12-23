"""Add un-warped `ct.nii.gz` (`{uid}__orig.npy`, float16 in `[-1, 1]`) to the
existing `nextrt_cache` so the Triplet Loss `L(CBCT, CT_orig)` vs `L(CBCT, CT_pTV)`
can read `(src, tgt, orig)` via fast memmap slices.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

from nextrt.cbct.data.prepare import _to_zyx, hu_to_norm


def _worker(task):
    uid, raw_ct_path, out_path, lo, hi, expected_shape = task
    if os.path.isfile(out_path):
        return uid, out_path
    arr_xyz = np.asanyarray(nib.load(raw_ct_path).dataobj, dtype=np.float32)
    arr_zyx = _to_zyx(arr_xyz)
    if list(arr_zyx.shape) != list(expected_shape):
        # Fallback if a subject's ct.nii.gz has a 1-voxel header mismatch
        raise RuntimeError(f"{uid}: ct.nii.gz {arr_zyx.shape} != {expected_shape}")
    norm = hu_to_norm(arr_zyx, lo, hi).astype(np.float16)
    np.save(out_path, norm)
    return uid, out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="/home/vincent/DATA/nextrt_cache/index.json")
    ap.add_argument(
        "--raw-root",
        default="/home/vincent/pCloudDrive/DATASETS/PUBLIC/SynthRAD2025/DATASET/synthRAD2025_Task2_Train/Task2",
    )
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    idx = json.load(open(args.index))
    lo, hi = idx.get("hu_clip", [-1000.0, 3000.0])
    vol_dir = os.path.join(os.path.dirname(os.path.abspath(args.index)), "vols")

    tasks = []
    for uid, rec in idx["subjects"].items():
        anat = rec["anatomy"]
        subj = uid.split("_", 1)[1]
        raw_ct = os.path.join(args.raw_root, anat, subj, "ct.nii.gz")
        out_p = os.path.join(vol_dir, f"{uid}__orig.npy")
        tasks.append((uid, raw_ct, out_p, lo, hi, rec["shape_zyx"]))

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for uid, out_p in pool.map(_worker, tasks, chunksize=4):
            idx["subjects"][uid]["orig"] = out_p
            done += 1
            if done % 100 == 0 or done == len(tasks):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  cached orig CT: {done}/{len(tasks)} ({rate:.1f} subj/s)", flush=True)

    json.dump(idx, open(args.index, "w"))
    print(f"updated {args.index} with 'orig' paths in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
