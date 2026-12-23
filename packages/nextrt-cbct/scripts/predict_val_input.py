"""Write a SynthRAD2025 Task-2 validation submission from a trained checkpoint.

Produces ``sct_<patient>.mha`` for every patient under ``--input-root``/``{ANAT}``/
``<patient>/cbct.mha``, using the same preprocessing (HU window -> [-1, 1]) and the
same sliding-window inference as training-time validation, then writes each
prediction back with the *input CBCT's* geometry (size/spacing/origin/direction)
so the leaderboard can compare voxel-for-voxel.

Example::

    python scripts/predict_val_input.py \
        -c /home/vincent/DATA/nextrt_runs/nafnet2d_lska_abth/config.yaml \
        --ckpt /home/vincent/DATA/nextrt_runs/nafnet2d_lska_abth/best.pt \
        --input-root /home/vincent/DATA/PUBLIC/SynthRAD2025/Task2 \
        --out-dir /home/vincent/DATA/nextrt_submissions/nafnet2d_lska/sct \
        --zip /home/vincent/DATA/nextrt_submissions/nafnet2d_lska.zip
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.prepare import hu_to_norm, norm_to_hu
from nextrt.cbct.models.registry import build_generator, is_3d_model
from nextrt.cbct.validate import (predict_volume_2d, predict_volume_2d5,
                             predict_volume_3d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input-root", required=True,
                    help="dir containing {AB,TH,HN}/<patient>/cbct.mha")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zip", default="")
    ap.add_argument("--anatomies", default="AB,TH,HN")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)

    import SimpleITK as sitk

    from nextrt.cbct.utils import resolve_device

    cfg = Config.from_yaml(args.config)
    device = resolve_device(args.device)
    gen = build_generator(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    gen.load_state_dict(ck["gen"])
    gen.to(device).eval()
    three_d = is_3d_model(cfg)
    # 2.5D: odd input-channel count > 1 means "stacked neighbouring slices".
    n_2d5 = (cfg.model.in_channels if (not three_d
                                      and cfg.model.in_channels > 1
                                      and cfg.model.in_channels % 2 == 1) else 0)
    ck_epoch = ck.get("epoch")
    print(f"model   : {cfg.model.name}  lska={cfg.model.lska_mode}  "
          f"{sum(p.numel() for p in gen.parameters()) / 1e6:.2f} M params")
    print(f"ckpt    : {args.ckpt} (epoch {ck_epoch}, "
          f"best={ck.get('best')})")
    mode = ("3D slabs " + str(cfg.model.patch_z) if three_d
            else (f"2.5D stack of {n_2d5} slices" if n_2d5 else "2D slices"))
    print(f"inference: {mode}")

    lo, hi = cfg.data.hu_clip
    patients = []
    for anat in [a.strip() for a in args.anatomies.split(",") if a.strip()]:
        for path in sorted(glob.glob(os.path.join(args.input_root, anat, "*", "cbct.mha"))):
            patients.append((anat, os.path.basename(os.path.dirname(path)), path))
    if args.limit:
        patients = patients[: args.limit]
    if not patients:
        raise SystemExit(f"no cbct.mha under {args.input_root}")
    print(f"patients: {len(patients)}  "
          f"({', '.join(f'{a}x{sum(1 for x in patients if x[0] == a)}' for a in sorted({p[0] for p in patients}))})")

    os.makedirs(args.out_dir, exist_ok=True)
    rows, t_all = [], time.time()
    for i, (anat, name, path) in enumerate(patients, 1):
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)   # (z, y, x) HU
        src_norm = hu_to_norm(arr, lo, hi)

        t0 = time.time()
        if three_d:
            pred = predict_volume_3d(gen, src_norm, device,
                                     patch=cfg.train.patch,
                                     patch_z=cfg.model.patch_z)
        elif n_2d5:
            pred = predict_volume_2d5(gen, src_norm, device, n_slices=n_2d5,
                                      batch_slices=args.batch,
                                      patch=cfg.train.patch)
        else:
            pred = predict_volume_2d(gen, src_norm, device, batch_slices=args.batch,
                                     patch=cfg.train.patch)
        pred_hu = norm_to_hu(np.clip(pred, -1.0, 1.0), lo, hi)
        pred_hu = np.clip(pred_hu, lo, hi).astype(np.float32)

        if pred_hu.shape != arr.shape:
            raise RuntimeError(f"{name}: prediction {pred_hu.shape} != input {arr.shape}")
        if not np.isfinite(pred_hu).all():
            raise RuntimeError(f"{name}: non-finite prediction")

        mask_path = os.path.join(os.path.dirname(path), "mask.mha")
        pred_i16 = np.rint(pred_hu).astype(np.int16)
        if os.path.isfile(mask_path):
            m_arr = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
            if m_arr.shape == pred_i16.shape:
                pred_i16[m_arr <= 0] = int(lo)

        out_img = sitk.GetImageFromArray(pred_i16)
        out_img.CopyInformation(img)
        out_path = os.path.join(args.out_dir, f"sct_{name}.mha")
        sitk.WriteImage(out_img, out_path, useCompression=True)

        d = np.abs(pred_hu - arr)
        rows.append({"patient": name, "anatomy": anat,
                     "mae_vs_cbct_hu": float(d.mean()),
                     "pred_mean_hu": float(pred_hu.mean()),
                     "pred_min": float(pred_hu.min()),
                     "pred_max": float(pred_hu.max()),
                     "shape_zyx": list(pred_hu.shape),
                     "sec": round(time.time() - t0, 1)})
        print(f"[{i}/{len(patients)}] {anat} {name}: {pred_hu.shape} "
              f"mean|dCBCT|={d.mean():6.1f} HU  mean={pred_hu.mean():7.1f} HU  "
              f"({time.time() - t0:.0f}s)", flush=True)

    meta = {"config": os.path.abspath(args.config), "ckpt": os.path.abspath(args.ckpt),
            "ckpt_epoch": ck_epoch, "model": cfg.model.name,
            "lska_mode": cfg.model.lska_mode, "hu_clip": [lo, hi],
            "n_patients": len(rows), "seconds": round(time.time() - t_all, 1),
            "patients": rows}
    with open(os.path.join(os.path.dirname(args.out_dir.rstrip("/")),
                           "submission_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)

    if args.zip:
        os.makedirs(os.path.dirname(os.path.abspath(args.zip)), exist_ok=True)
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for r in rows:
                p = os.path.join(args.out_dir, f"sct_{r['patient']}.mha")
                zf.write(p, arcname=os.path.basename(p))
        size = os.path.getsize(args.zip)
        print(f"\nzip: {args.zip}  ({size / 1e6:.0f} MB, {len(rows)} files)")

    mae = float(np.mean([r["mae_vs_cbct_hu"] for r in rows]))
    print(f"done: {len(rows)} patients in {time.time() - t_all:.0f}s  "
          f"mean|pred-CBCT| = {mae:.1f} HU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
