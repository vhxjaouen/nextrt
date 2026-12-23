"""Unified top-level `nextrt` CLI router (`nextrt cbct ... | nextrt smore ... | nextrt info`)."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from typing import List, Optional


HELP_TEXT = """\
NextRT — Unified Deep Learning Suite for Radiotherapy Imaging (LaTIM)

Usage:
  nextrt info                         Show installed NextRT packages & GPU/CUDA status
  nextrt cbct <subcommand> [args...]  CBCT -> CT synthesis (manifest|prepare|train|validate|train-ae|eval-ae|export|benchmark)
  nextrt smore <subcommand> [args...] Through-plane Super-Resolution & Joint Labels (run|infer|train|export|mdf)

Direct CLI aliases (when respective packages are installed):
  nextrt-cbct                         Same as `nextrt cbct`
  nextrt-smore                        Same as `nextrt smore run`
  nextrt-smore-infer                  Same as `nextrt smore infer` (zero-retraining cross-domain inference)
  nextrt-smore-export                 Same as `nextrt smore export` (emit LaTIM-SNAP model card)

Examples:
  nextrt info
  nextrt cbct train -c packages/nextrt-cbct/configs/smoke.yaml
  nextrt smore run --in-fpath scan.nii.gz --out-dir ./out_fast --clamp-floor 0.0
  nextrt smore infer --in-fpath new_scan.nii.gz --weight-dir ./out_fast/weights --out-dir ./preds
  nextrt smore export --weight-dir ./out_fast/weights --id smore_abdo_mri
"""

SMORE_HELP = """\
Usage: nextrt smore <subcommand> [args...]

Subcommands:
  run      End-to-end self-super-resolution (train + predict + save reusable weights)
  infer    Zero-retraining inference on new scan(s) or folder using saved weights
  train    Train weights only without running final prediction
  export   Emit a LaTIM-SNAP model card JSON for a saved weight directory
  mdf      Train standalone task-specific MDF discriminators
"""


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _cmd_info() -> int:
    print("NextRT Suite Status")
    print("-------------------")
    for dist in ("nextrt", "nextrt-core", "nextrt-cbct", "nextrt-smore"):
        print(f"  {dist:14s}: {_pkg_version(dist)}")
    print(f"  {'python':14s}: {sys.version.split()[0]}")
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        print(f"  {'torch':14s}: {torch.__version__} (cuda={torch.version.cuda}, device={dev})")
    except ImportError:
        print(f"  {'torch':14s}: not installed")
    return 0


def _dispatch_cbct(argv: List[str]) -> int:
    try:
        mod = importlib.import_module("nextrt.cbct.cli")
    except ImportError as exc:
        print(
            "Error: `nextrt-cbct` is not installed.\n"
            "Install it with: uv pip install -e packages/nextrt-cbct",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return int(mod.main(argv) or 0)


def _dispatch_smore(argv: List[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(SMORE_HELP)
        return 0

    sub = argv[0]
    rest = argv[1:]
    submap = {
        "run": "nextrt.smore.cli.run",
        "infer": "nextrt.smore.cli.test",
        "test": "nextrt.smore.cli.test",
        "train": "nextrt.smore.cli.train",
        "export": "nextrt.smore.cli.export",
        "mdf": "nextrt.smore.cli.train_mdf",
    }
    if sub not in submap:
        print(f"Unknown `nextrt smore` subcommand: {sub!r}\n", file=sys.stderr)
        print(SMORE_HELP, file=sys.stderr)
        return 2

    try:
        mod = importlib.import_module(submap[sub])
    except ImportError as exc:
        print(
            "Error: `nextrt-smore` is not installed.\n"
            "Install it with: uv pip install -e packages/nextrt-smore",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    res = mod.main(rest)
    return int(res or 0)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(HELP_TEXT)
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "info":
        return _cmd_info()
    if cmd == "cbct":
        return _dispatch_cbct(rest)
    if cmd == "smore":
        return _dispatch_smore(rest)

    print(f"Unknown command: {cmd!r}\n", file=sys.stderr)
    print(HELP_TEXT, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
