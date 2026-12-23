"""Standalone Multi-Slice SinGAN-MDF training CLI (`nextrt-smore-mdf`)."""

import argparse
import sys
from pathlib import Path

from ..engine.trainer import parse_device
from ..physics.io import load_volume, lr_axis_to_z
from ..singan.slice_selector import collect_training_planes
from ..singan.trainer import train_multislice_singan
from .common import add_physics_args, add_singan_args, configs_from_args


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="nextrt-smore-mdf",
        description="Train a multi-slice SinGAN discriminator cascade on target HR plane(s) and/or external support volume(s).",
    )
    parser.add_argument("--in-fpath", type=str, default=None, help="Target NIfTI volume (optional if --mdf-support-fpath is given).")
    parser.add_argument("--out-fpath", type=str, required=True, help="Output .pt path for trained SinGAN-MDF checkpoint.")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", default=False)

    add_physics_args(parser)
    add_singan_args(parser)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    physics_cfg, _, _, singan_cfg, _, _ = configs_from_args(args)
    device = parse_device(args.gpu_id)

    vol_z = None
    inplane_res = (1.0, 1.0)
    if args.in_fpath is not None:
        vol_info = load_volume(
            args.in_fpath,
            lr_axis=physics_cfg.lr_axis,
            slice_thickness=physics_cfg.slice_thickness,
            slice_spacing=physics_cfg.slice_spacing,
            normalize_image=True,
            clip_min=physics_cfg.clip_min,
            clip_max=physics_cfg.clip_max,
        )
        vol_z = lr_axis_to_z(vol_info.image, vol_info.lr_axis)
        inplane_res = vol_info.inplane_res
    else:
        singan_cfg.include_target = False
        singan_cfg.match_target_spacing = False

    planes = collect_training_planes(
        target_vol_z=vol_z,
        target_inplane_res=inplane_res,
        cfg=singan_cfg,
        clip_min=physics_cfg.clip_min,
        clip_max=physics_cfg.clip_max,
    )

    _, elapsed = train_multislice_singan(
        planes_neg1_1=planes,
        cfg=singan_cfg,
        device=device,
        save_path=Path(args.out_fpath),
        verbose=not args.quiet,
    )
    if not args.quiet:
        print(f"[nextrt-smore-mdf] Saved {args.out_fpath} ({elapsed:.2f}s)")


if __name__ == "__main__":
    main()
