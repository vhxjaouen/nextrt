"""End-to-end CLI entry point (`nextrt-smore`)."""

import argparse
import sys

from ..engine.pipeline import run_pipeline
from .common import (
    add_infer_args,
    add_loss_args,
    add_model_args,
    add_physics_args,
    add_singan_args,
    add_train_args,
    configs_from_args,
)

EXAMPLES_EPILOG = """
Recommended Production Commands (~5 min on RTX 5090 with default --preset fast):

  1) Default Fast Production Sweet Spot (2-stage NAFNet w=48, ESPRESO PSF,
     Kornia L1-MS-SSIM + Sobel + FFT, iSMORE x2, Back-Projection DC, 4-angle FBA):

     nextrt-smore \\
       --in-fpath scan.nii.gz \\
       --out-dir ./out_fast \\
       --clamp-floor 0.0 \\
       --gpu-id 0

  2) Fast Production + NGF Contrast-Invariant Edge Alignment Loss:

     nextrt-smore \\
       --in-fpath scan.nii.gz \\
       --out-dir ./out_fast_ngf \\
       --lambda-ngf 0.25 --alpha-ngf 0.015 --ngf-variant standard \\
       --clamp-floor 0.0 \\
       --gpu-id 0

  3) Fast Production + NGF + Joint Image & Label Super-Resolution
     (soft-probability AA -> SR -> channel-wise FBA label enhancement):

     nextrt-smore \\
       --in-fpath scan.nii.gz \\
       --in-lbl mask.nii.gz \\
       --out-dir ./out_fast_joint_ngf \\
       --lambda-ngf 0.25 --alpha-ngf 0.015 --ngf-variant standard \\
       --clamp-floor 0.0 \\
       --gpu-id 0

  4) Zero-Retraining Inference / Cross-Domain Generalization (~5s per scan):
     (Weights are automatically saved in <out-dir>/weights or --weight-dir)

     nextrt-smore-infer \\
       --in-fpath new_scan.nii.gz \\
       --weight-dir ./out_fast/weights \\
       --out-dir ./preds_new_domain \\
       --clamp-floor 0.0 \\
       --gpu-id 0

  (Tip: --preset turbo (~50 s) or --preset eclare (~65 s, sremedios/ECLARE WDSR-B)
   for ultra-fast runs; --preset quality (~17 min) for NAFNet w=64, p=64;
   --output-dtype match (default) keeps .nii.gz size proportional to slice ratio;
   --clip-min -1000 --clip-max 3000 for CT HU windowing.)
"""


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="nextrt-smore",
        description=(
            "NextRT-SMORE: Fast, Physically Aligned Self-Super-Resolution "
            "(2-Stage Live-Cascade NAFNet/EDSR, ESPRESO PSF, Back-Projection DC, "
            "Kornia L1-MS-SSIM + NGF + FFT, Joint Labels & Multi-Slice SinGAN-MDF)."
        ),
        epilog=EXAMPLES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--in-fpath", type=str, required=True, help="Input anisotropic NIfTI image.")
    parser.add_argument("--in-lbl", type=str, default=None, help="Optional paired integer label NIfTI.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory.")
    parser.add_argument(
        "--weight-dir",
        type=str,
        default=None,
        help="Optional directory to save trained weights (default: <out-dir>/weights), or load from with --infer-only.",
    )
    parser.add_argument(
        "--infer-only",
        action="store_true",
        default=False,
        help="Skip training and infer directly on --in-fpath using saved weights from --weight-dir.",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU index (-1 for CPU).")
    parser.add_argument("--quiet", action="store_true", default=False)

    add_physics_args(parser)
    add_model_args(parser)
    add_loss_args(parser)
    add_singan_args(parser)
    add_train_args(parser)
    add_infer_args(parser)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    physics_cfg, model_cfg, loss_cfg, singan_cfg, train_cfg, infer_cfg = configs_from_args(args)

    if args.infer_only:
        if args.weight_dir is None:
            parser.error("--infer-only requires --weight-dir pointing to saved NextRT-SMORE weights.")
        from ..engine.pipeline import run_inference

        run_inference(
            in_fpath=args.in_fpath,
            weight_dir=args.weight_dir,
            out_dir=args.out_dir,
            in_lbl_fpath=args.in_lbl,
            physics_cfg=physics_cfg,
            infer_cfg=infer_cfg,
            gpu_id=args.gpu_id,
            verbose=not args.quiet,
        )
        return

    run_pipeline(
        in_fpath=args.in_fpath,
        out_dir=args.out_dir,
        in_lbl_fpath=args.in_lbl,
        physics_cfg=physics_cfg,
        model_cfg=model_cfg,
        loss_cfg=loss_cfg,
        singan_cfg=singan_cfg,
        train_cfg=train_cfg,
        infer_cfg=infer_cfg,
        save_weight_dir=args.weight_dir,
        gpu_id=args.gpu_id,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
