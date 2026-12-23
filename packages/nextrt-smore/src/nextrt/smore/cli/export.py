"""Export a saved NextRT-SMORE weight directory as a LaTIM-SNAP model card JSON (`nextrt smore export`)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

import torch

from nextrt.core.spec import write_smore_spec


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nextrt-smore-export",
        description=(
            "Export a saved NextRT-SMORE weight directory into a self-describing "
            "LaTIM-SNAP model card JSON (and optionally bundle weights next to it)."
        ),
    )
    parser.add_argument("--weight-dir", type=str, required=True, help="Directory with AA_best_weights.pt / SR_best_weights.pt.")
    parser.add_argument("--id", dest="model_id", type=str, required=True, help="Unique model ID (e.g. smore_abdo_mri_nafnet).")
    parser.add_argument("--name", type=str, default="", help="Human-readable display name for LaTIM-SNAP.")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory for <id>.json (default: parent of --weight-dir).")
    parser.add_argument("--copy-weights", action="store_true", default=False, help="Copy weights into <out-dir>/<id>/ so the bundle is portable.")
    parser.add_argument("--mode", type=str, default="infer", choices=["infer", "self_train"], help="infer (~5s pretrained) or self_train (~5m patient-specific).")
    parser.add_argument("--dc-iters", type=int, default=5)
    parser.add_argument("--psf-mode", type=str, default="gaussian", choices=["gaussian", "espreso", "rf-pulse-slr", "saved"])
    parser.add_argument("--n-rots", type=int, default=4)
    parser.add_argument("--clip-min", type=float, default=None)
    parser.add_argument("--clip-max", type=float, default=None)
    parser.add_argument("--clamp-floor", type=float, default=0.0)
    parser.add_argument("--description", type=str, default="")

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    wdir = Path(args.weight_dir).resolve()
    sr_ckpt = wdir / "SR_best_weights.pt"
    if not sr_ckpt.exists():
        raise FileNotFoundError(f"SR_best_weights.pt not found in {wdir}")

    meta = torch.load(str(sr_ckpt), map_location="cpu", weights_only=False)
    mcfg = meta.get("model_cfg") or {}
    backbone = str(mcfg.get("backbone", "nafnet"))
    pipeline = str(mcfg.get("pipeline", "aa_sr"))
    in_slices = int(mcfg.get("in_slices", 1))
    n_lbl_classes = meta.get("n_lbl_classes")
    trained_sep = meta.get("slice_separation")

    out_dir = Path(args.out_dir).resolve() if args.out_dir else wdir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.copy_weights:
        bundle_dir = out_dir / args.model_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("AA_best_weights.pt", "SR_best_weights.pt", "blur_kernel.npy"):
            src = wdir / fname
            if src.exists():
                shutil.copy2(src, bundle_dir / fname)
        weight_dir_rel = args.model_id
    else:
        try:
            weight_dir_rel = str(wdir.relative_to(out_dir))
        except ValueError:
            weight_dir_rel = str(wdir)

    spec_path = out_dir / f"{args.model_id}.json"
    write_smore_spec(
        out_path=str(spec_path),
        model_id=args.model_id,
        name=args.name or args.model_id,
        weight_dir_rel=weight_dir_rel,
        backbone=backbone,
        pipeline=pipeline,
        in_slices=in_slices,
        n_lbl_classes=n_lbl_classes,
        trained_slice_separation=float(trained_sep) if trained_sep is not None else None,
        dc_iters=args.dc_iters,
        psf_mode=args.psf_mode,
        n_rots=args.n_rots,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        clamp_floor=args.clamp_floor,
        mode=args.mode,
        description=args.description,
    )
    print(f"[nextrt-smore-export] Model card -> {spec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
