"""Score through-plane coherence for several checkpoints on the held-out volumes.

Reports ``z_grad_mae`` / ``z_grad_ratio`` / ``ssim_coronal`` / ``ssim_sagittal``
(see ``nextrt.metrics.slice_coherence_metrics``) alongside the usual per-slice
MAE, so "visually consistent across slices" becomes a number instead of an
impression. 2D and 2.5D are expected to be crisp but incoherent in coronal /
sagittal views; a 3D model that is only "too smooth" will show ratio < 1.

Usage (on dual3090, one checkpoint per call so the GPU is not oversubscribed)::

    python scripts/eval_coherence.py --name 2d_final \
        -c configs/nafnet2d_sharp_abthhn.yaml \
        --ckpt /home/vincent/DATA/nextrt_runs/nafnet2d_sharp_abthhn_FINAL_best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.data.prepare import load_index
from nextrt.cbct.metrics import (slice_coherence_metrics, structure_metrics,
                            volume_metrics, z_edge_coherence)
from nextrt.cbct.models.registry import build_generator, is_3d_model
from nextrt.cbct.utils import resolve_device
from nextrt.cbct.validate import (predict_volume_2d, predict_volume_2d5,
                             predict_volume_3d)

OUT = "results/coherence.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--anatomies", default="AB,TH,HN")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plane-stride", type=int, default=8)
    ap.add_argument("--save-preds", default="", help="dir for pred .npy (reuse later)")
    args = ap.parse_args(argv)

    cfg = Config.from_yaml(args.config)
    index = load_index(cfg)
    device = resolve_device(args.device)
    gen = build_generator(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    gen.load_state_dict(ck["gen"])
    gen.to(device).eval()

    three_d = is_3d_model(cfg)
    n_2d5 = (cfg.model.in_channels if (not three_d and cfg.model.in_channels > 1
                                      and cfg.model.in_channels % 2 == 1) else 0)
    mode = ("3D" if three_d else (f"2.5D({n_2d5})" if n_2d5 else "2D"))
    anats = tuple(a.strip() for a in args.anatomies.split(",") if a.strip())
    recs = sorted([r for r in index["subjects"].values()
                   if r.get("split") == args.split
                   and r.get("anatomy") in anats],
                  key=lambda r: (r["anatomy"], r["uid"]))
    print(f"[{args.name}] {mode} epoch={ck.get('epoch')} best={ck.get('best')} "
          f"n={len(recs)} vols", flush=True)

    rows, t0 = [], time.time()
    for i, rec in enumerate(recs, 1):
        rdr = VolumeReader(rec)
        src, ref_hu, mask = rdr.src(), rdr.hu(rdr.tgt()), rdr.mask()
        if three_d:
            pred = predict_volume_3d(gen, src, device, patch=cfg.train.patch,
                                     patch_z=cfg.model.patch_z, batch_slabs=4)
        elif n_2d5:
            pred = predict_volume_2d5(gen, src, device, n_slices=n_2d5,
                                      batch_slices=8, patch=cfg.train.patch)
        else:
            pred = predict_volume_2d(gen, src, device, batch_slices=16,
                                     patch=cfg.train.patch)
        pred_hu = rdr.hu(np.clip(pred, -1.0, 1.0))
        if args.save_preds:
            os.makedirs(args.save_preds, exist_ok=True)
            np.save(os.path.join(args.save_preds, rec["uid"] + ".npy"),
                    pred_hu.astype(np.float32))
        vm = volume_metrics(pred_hu, ref_hu, mask)
        cm = slice_coherence_metrics(pred_hu, ref_hu, mask,
                                     plane_stride=args.plane_stride)
        cm.update(structure_metrics(pred_hu, ref_hu, mask))
        cm.update(z_edge_coherence(pred_hu, ref_hu, mask))
        rows.append({"uid": rec["uid"], "anatomy": rec["anatomy"],
                     "mae_hu": vm.mae_hu, "psnr_hu": vm.psnr_hu,
                     "ssim": vm.ssim, **cm})
        print(f"  [{i}/{len(recs)}] {rec['uid']:12s} MAE={vm.mae_hu:6.2f} "
              f"zGradMAE={cm['z_grad_mae']:6.2f} ratio={cm['z_grad_ratio']:.3f} "
              f"corSSIM={cm['ssim_coronal']:.3f} sagSSIM={cm['ssim_sagittal']:.3f}",
              flush=True)

    def mean_of(sel, k):
        return float(np.mean([r[k] for r in sel])) if sel else float("nan")

    summary = {"name": args.name, "mode": mode, "ckpt": args.ckpt,
               "epoch": ck.get("epoch"), "n": len(rows),
               "seconds": round(time.time() - t0, 1),
               "overall": {k: mean_of(rows, k) for k in
                           ("mae_hu", "psnr_hu", "ssim", "z_grad_mae",
                            "z_grad_ratio", "ssim_coronal", "ssim_sagittal",
                            "centroid_jitter_mm_-500", "centroid_jitter_mm_150",
                            "area_ratio_-500", "area_ratio_150",
                            "cos2_pred", "cos2_ref", "cos2_drop")},
               "per_anatomy": {a: {k: mean_of([r for r in rows
                                               if r["anatomy"] == a], k)
                                   for k in ("mae_hu", "z_grad_mae",
                                             "z_grad_ratio", "ssim_coronal",
                                             "ssim_sagittal",
                                             "centroid_jitter_mm_-500",
                                             "centroid_jitter_mm_150",
                                             "area_ratio_-500", "area_ratio_150")}
                               for a in sorted({r["anatomy"] for r in rows})},
               "subjects": rows}

    os.makedirs("results", exist_ok=True)
    store = {}
    if os.path.exists(OUT):
        store = json.load(open(OUT))
    store[args.name] = summary
    json.dump(store, open(OUT, "w"), indent=1)

    o = summary["overall"]
    print(f"\n[{args.name}] OVERALL ({mode}, n={len(rows)}): "
          f"MAE={o['mae_hu']:.2f} HU | zGradMAE={o['z_grad_mae']:.2f} HU | "
          f"zGradRatio={o['z_grad_ratio']:.3f} | corSSIM={o['ssim_coronal']:.3f} | "
          f"sagSSIM={o['ssim_sagittal']:.3f}\n"
          f"    organ continuity: centroidJitterSoft={o['centroid_jitter_mm_-500']:.2f} mm "
          f"(ref-like=0) | centroidJitterBone={o['centroid_jitter_mm_150']:.2f} mm | "
          f"areaRatioSoft={o['area_ratio_-500']:.3f} areaRatioBone={o['area_ratio_150']:.3f}\n"
          f"    z-edge coherence: cos2_pred={o['cos2_pred']:.4f} "
          f"cos2_ref={o['cos2_ref']:.4f} drop={o['cos2_drop']:+.4f}")
    for a, m in summary["per_anatomy"].items():
        print(f"    {a}: MAE={m['mae_hu']:6.2f} zGradMAE={m['z_grad_mae']:6.2f} "
              f"ratio={m['z_grad_ratio']:.3f} corSSIM={m['ssim_coronal']:.3f} "
              f"sagSSIM={m['ssim_sagittal']:.3f}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
