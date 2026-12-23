"""Standalone zero-retraining inference CLI (`nextrt-smore-infer` / `nextrt-smore-test`).

Supports single-scan inference (`--out-fpath` or `--out-dir`) as well as multi-scan
or directory batch inference for cross-domain generalization studies.
"""

import argparse
import sys
from pathlib import Path
from typing import List

from ..engine.pipeline import run_inference
from .common import add_infer_args, add_physics_args, configs_from_args

INFER_EXAMPLES = """
Zero-Retraining Cross-Domain Inference Examples (~5s per scan on RTX 5090):

  1) Infer on a single new scan using saved weights (with scan-adaptive DC):

     nextrt-smore-infer \\
       --in-fpath new_patient.nii.gz \\
       --weight-dir ./out_fast/weights \\
       --out-dir ./preds_cross_domain \\
       --clamp-floor 0.0 \\
       --gpu-id 0

  2) Pure raw network generalization test (disable Back-Projection DC):

     nextrt-smore-infer \\
       --in-fpath new_patient.nii.gz \\
       --weight-dir ./out_fast/weights \\
       --out-fpath ./pred_raw_no_dc.nii.gz \\
       --dc-iters 0 \\
       --gpu-id 0

  3) Batch-infer an entire folder of new NIfTI scans:

     nextrt-smore-infer \\
       --in-fpath ./new_cohort_niftis/ \\
       --weight-dir ./out_fast/weights \\
       --out-dir ./cohort_preds \\
       --clamp-floor 0.0 \\
       --gpu-id 0
"""


def _collect_input_paths(inputs: List[str]) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        p = Path(item).resolve()
        if p.is_dir():
            found = sorted(
                f for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".nii.gz") or f.name.endswith(".nii"))
            )
            if not found:
                raise FileNotFoundError(f"No .nii / .nii.gz files found in directory: {p}")
            paths.extend(found)
        else:
            if not p.exists():
                raise FileNotFoundError(f"Input file not found: {p}")
            paths.append(p)
    return paths


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="nextrt-smore-infer",
        description=(
            "Run zero-retraining inference on new scan(s) using saved NextRT-SMORE weights "
            "(auto-reconstructs architecture and applies optional scan-adaptive Back-Projection DC)."
        ),
        epilog=INFER_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--in-fpath",
        type=str,
        nargs="+",
        required=True,
        help="Input NIfTI file(s) or a directory of .nii/.nii.gz scans.",
    )
    parser.add_argument(
        "--weight-dir",
        type=str,
        required=True,
        help="Directory containing saved AA_best_weights.pt / SR_best_weights.pt.",
    )
    parser.add_argument("--out-fpath", type=str, default=None, help="Output NIfTI file path (single scan).")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (single or batch scans).")
    parser.add_argument("--in-lbl", type=str, default=None, help="Optional paired label NIfTI (single scan, joint weights).")
    parser.add_argument("--out-lbl", type=str, default=None, help="Optional output label NIfTI path.")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)

    add_physics_args(parser)
    add_infer_args(parser)
    # Default DC PSF to fast header-based "gaussian" during zero-retraining inference
    # (users can still explicitly pass --psf-mode espreso, --psf-mode saved, or --dc-iters 0)
    parser.set_defaults(psf_mode="gaussian")

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    if args.out_fpath is None and args.out_dir is None:
        parser.error("Must provide either --out-fpath (single scan) or --out-dir (single or batch).")

    in_paths = _collect_input_paths(args.in_fpath)
    if len(in_paths) > 1 and args.out_dir is None:
        parser.error("Batch inference with multiple inputs requires --out-dir (not --out-fpath).")
    if len(in_paths) > 1 and args.in_lbl is not None:
        parser.error("--in-lbl is only supported for single-scan inference.")

    physics_cfg, _, _, _, _, infer_cfg = configs_from_args(args)

    for idx, ip in enumerate(in_paths, start=1):
        if len(in_paths) > 1 and not args.quiet:
            print(f"\n[NextRT-SMORE Batch {idx}/{len(in_paths)}] {ip.name}")
        run_inference(
            in_fpath=ip,
            weight_dir=args.weight_dir,
            out_fpath=args.out_fpath if len(in_paths) == 1 else None,
            out_dir=args.out_dir,
            in_lbl_fpath=args.in_lbl,
            out_lbl_fpath=args.out_lbl,
            physics_cfg=physics_cfg,
            infer_cfg=infer_cfg,
            gpu_id=args.gpu_id,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()
