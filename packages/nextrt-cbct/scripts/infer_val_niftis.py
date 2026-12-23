"""Infer N challenge-validation patients and write them as .nii.gz for visual review.

Unlike the held-out training-cohort split, these are the actual SynthRAD2025
validation input patients (no reference CT available), so this shows exactly what
will be scored.

Usage::

    python scripts/infer_val_niftis.py --n 5 \
        --model best2d5:configs/nafnet2d59_sharp_abthhn.yaml:/path/best.pt \
        --in-root /home/vincent/DATA/PUBLIC/SynthRAD2025/Task2 \
        --out /home/vincent/DATA/nextrt_val_nifti
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.prepare import hu_to_norm, norm_to_hu
from nextrt.cbct.models.registry import build_generator, is_3d_model
from nextrt.cbct.utils import resolve_device
from nextrt.cbct.validate import (predict_volume_2d, predict_volume_2d5,
                             predict_volume_3d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name:config:ckpt")
    ap.add_argument("--in-root", default="/home/vincent/DATA/PUBLIC/SynthRAD2025/Task2")
    ap.add_argument("--out", default="/home/vincent/DATA/nextrt_val_nifti")
    ap.add_argument("--anatomies", default="AB,TH")
    ap.add_argument("--n", type=int, default=5, help="patients per anatomy")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    import SimpleITK as sitk

    name, cfg_p, ck_p = args.model.split(":")
    cfg = Config.from_yaml(cfg_p)
    device = resolve_device(args.device)
    gen = build_generator(cfg)
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    gen.load_state_dict(ck["gen"])
    gen.to(device).eval()

    three_d = is_3d_model(cfg)
    n2d5 = (cfg.model.in_channels if (not three_d and cfg.model.in_channels > 1
                                     and cfg.model.in_channels % 2 == 1) else 0)
    mode = "3D" if three_d else (f"2.5D({n2d5})" if n2d5 else "2D")
    print(f"{name}: {cfg.model.name} epoch={ck.get('epoch')} "
          f"best={ck.get('best')} mode={mode}")

    lo, hi = cfg.data.hu_clip
    patients = []
    for anat in [a.strip() for a in args.anatomies.split(",") if a.strip()]:
        pool = sorted(glob.glob(os.path.join(args.in_root, anat, "*", "cbct.mha")))
        patients.extend(pool[: args.n])
    os.makedirs(args.out, exist_ok=True)

    for i, path in enumerate(patients, 1):
        pat = os.path.basename(os.path.dirname(path))
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        norm = hu_to_norm(arr, lo, hi)
        if three_d:
            pred = predict_volume_3d(gen, norm, device, patch=cfg.train.patch,
                                     patch_z=cfg.model.patch_z, batch_slabs=2)
        elif n2d5:
            pred = predict_volume_2d5(gen, norm, device, n_slices=n2d5,
                                      batch_slices=8, patch=cfg.train.patch)
        else:
            pred = predict_volume_2d(gen, norm, device, batch_slices=16,
                                     patch=cfg.train.patch)
        out = norm_to_hu(np.clip(pred, -1.0, 1.0), lo, hi)
        out = np.clip(out, lo, hi).astype(np.int16)

        m_path = os.path.join(os.path.dirname(path), "mask.mha")
        if os.path.isfile(m_path):
            m = sitk.GetArrayFromImage(sitk.ReadImage(m_path))
            if m.shape == out.shape:
                out[m <= 0] = int(lo)

        o = sitk.GetImageFromArray(out)
        o.CopyInformation(img)
        dst = os.path.join(args.out, f"sct_{pat}.nii.gz")
        sitk.WriteImage(o, dst)
        print(f"  [{i}/{len(patients)}] {pat} {out.shape} -> {dst} "
              f"(mean|dCBCT|={np.abs(out.astype(np.float32) - arr).mean():.1f} HU)",
              flush=True)

    print(f"\n{len(patients)} NIfTIs in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
