"""Dump per-volume HU predictions from a checkpoint, for ensembling offline.

Inference only - no metrics here. Each member writes ``<out>/<name>/<uid>.npy``
(float16 HU) so the blend can be re-fitted and re-scored on CPU without touching
a GPU again.

Example::

    python scripts/dump_preds.py -c <run>/config.yaml --ckpt <run>/best.pt \
        --name softwin_ep6 --split val --out /home/vincent/DATA/nextrt_ens

Run the same command with ``--split test`` to get the held-out split, which is
the honest place to score a blend weight fitted on ``val``.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.export import load_generator
from nextrt.cbct.models.registry import is_3d_model
from nextrt.cbct.utils import resolve_device
from nextrt.cbct.validate import (predict_volume_2d, predict_volume_2d5,
                             predict_volume_3d)


def predict(cfg, model, reader, device, amp):
    src = reader.src()
    n_2d5 = (cfg.model.in_channels if (not is_3d_model(cfg)
                                      and cfg.model.in_channels > 1
                                      and cfg.model.in_channels % 2 == 1) else 0)
    if is_3d_model(cfg):
        pred_norm = predict_volume_3d(model, src, device, amp_dtype=amp,
                                      patch=cfg.train.patch,
                                      patch_z=cfg.model.patch_z)
    elif n_2d5:
        pred_norm = predict_volume_2d5(model, src, device, n_slices=n_2d5,
                                       amp_dtype=amp, patch=cfg.train.patch)
    else:
        pred_norm = predict_volume_2d(model, src, device, amp_dtype=amp,
                                      patch=cfg.train.patch)
    return reader.hu(np.clip(pred_norm, -1.0, 1.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True, help="member name (output subdir)")
    ap.add_argument("--split", default="val", choices=("val", "test", "train"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="/home/vincent/DATA/nextrt_cache/index.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-per-anatomy", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-ema", action="store_true",
                    help="dump the raw weights instead of the EMA shadow")
    args = ap.parse_args(argv)

    import json

    cfg = Config.from_yaml(args.config)
    device = resolve_device(args.device)
    # ck["gen"] is the RAW model; the training log's val number is the EMA score.
    # Use load_generator so a member is exactly the model we measured.
    gen = load_generator(cfg, args.ckpt, use_ema=not args.no_ema)
    gen = gen.to(device).eval()
    amp = None
    if cfg.train.amp:
        from nextrt.cbct.utils import amp_dtype as _ad
        amp = _ad(cfg.train.amp_dtype)

    index = json.load(open(args.index))
    allowed = set(cfg.data.anatomies) if cfg.data.anatomies else None
    recs = [r for r in index["subjects"].values()
            if r.get("split") == args.split
            and (not allowed or r.get("anatomy") in allowed)]
    by: dict = {}
    for r in recs:
        by.setdefault(r["anatomy"], []).append(r)
    outdir = os.path.join(args.out, args.name)
    os.makedirs(outdir, exist_ok=True)

    print(f"member {args.name}: {len(recs)} {args.split} volumes -> {outdir}")
    t0 = time.time()
    for anat in sorted(by):
        pool = sorted(by[anat], key=lambda r: r["uid"])
        if args.limit_per_anatomy:
            pool = pool[:args.limit_per_anatomy]
        for rec in pool:
            dst = os.path.join(outdir, f"{rec['uid']}.npy")
            if args.skip_existing and os.path.isfile(dst):
                print(f"   {rec['uid']}  (exists, skipped)")
                continue
            t = time.time()
            pred_hu = predict(cfg, gen, VolumeReader(rec), device, amp)
            np.save(dst, pred_hu.astype(np.float16))
            print(f"   {anat}/{rec['uid']}  {pred_hu.shape}  {time.time()-t:.1f}s")
    print(f"done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
