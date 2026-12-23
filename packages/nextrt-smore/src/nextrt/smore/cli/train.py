"""Standalone training CLI entry point (`nextrt-smore-train`)."""

import argparse
import sys
from pathlib import Path

from ..data.membership import apply_relabel, index_labels
from ..engine.trainer import parse_device, train_models
from ..losses.mdfloss import MDFLoss
from ..physics.blur import parse_blur_kernel
from ..physics.espreso import estimate_psf_espreso
from ..physics.io import load_label_volume, load_volume, lr_axis_to_z
from ..singan.slice_selector import collect_training_planes
from ..singan.trainer import train_multislice_singan
from .common import (
    add_loss_args,
    add_model_args,
    add_physics_args,
    add_singan_args,
    add_train_args,
    configs_from_args,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="nextrt-smore-train",
        description=(
            "Train reusable NextRT-SMORE weights on 1 or multiple same-protocol scans "
            "(accepts file(s) or a directory for multi-patient cohort pretraining)."
        ),
    )
    parser.add_argument("--in-fpath", type=str, nargs="+", required=True, help="Input NIfTI file(s) or directory.")
    parser.add_argument("--max-scans", type=int, default=0, help="If >0, cap number of scans loaded from a directory.")
    parser.add_argument("--in-lbl", type=str, default=None)
    parser.add_argument("--weight-dir", type=str, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", default=False)

    add_physics_args(parser)
    add_model_args(parser)
    add_loss_args(parser)
    add_singan_args(parser)
    add_train_args(parser)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    physics_cfg, model_cfg, loss_cfg, singan_cfg, train_cfg, _ = configs_from_args(args)
    device = parse_device(args.gpu_id)
    weight_dir = Path(args.weight_dir).resolve()
    weight_dir.mkdir(parents=True, exist_ok=True)

    # Collect 1 or multiple NIfTI paths
    in_paths = []
    for item in args.in_fpath:
        p = Path(item).resolve()
        if p.is_dir():
            in_paths.extend(sorted(f for f in p.iterdir() if f.is_file() and (f.name.endswith(".nii.gz") or f.name.endswith(".nii"))))
        else:
            in_paths.append(p)
    if args.max_scans and args.max_scans > 0:
        in_paths = in_paths[: args.max_scans]
    if not in_paths:
        raise FileNotFoundError("No input NIfTI files found.")

    vol_infos = [
        load_volume(
            p,
            lr_axis=physics_cfg.lr_axis,
            slice_thickness=physics_cfg.slice_thickness,
            slice_spacing=physics_cfg.slice_spacing,
            inplane_acq_res=physics_cfg.inplane_acq_res,
            normalize_image=True,
            clip_min=physics_cfg.clip_min,
            clip_max=physics_cfg.clip_max,
            norm_mode=physics_cfg.norm_mode,
        )
        for p in in_paths
    ]
    vol_info = vol_infos[0]
    vols_z = [lr_axis_to_z(vi.image, vi.lr_axis) for vi in vol_infos]
    vol_z_arg = vols_z[0] if len(vols_z) == 1 else vols_z

    lbl_z = None
    label_map = None
    if args.in_lbl is not None:
        if len(in_paths) > 1:
            raise ValueError("--in-lbl is only supported for single-scan training.")
        raw_lbl = load_label_volume(args.in_lbl, expected_shape=vol_info.image.shape)
        label_map = index_labels(raw_lbl)
        lbl_z = lr_axis_to_z(apply_relabel(raw_lbl, label_map), vol_info.lr_axis)

    if physics_cfg.psf_mode.lower() == "espreso":
        blur_kernel, _ = estimate_psf_espreso(
            vols_z[0],
            vol_info.slice_separation,
            device=device,
            n_taps=physics_cfg.n_taps_espreso,
            n_adv_steps=physics_cfg.espreso_steps,
            max_fwhm_ratio=physics_cfg.espreso_max_fwhm_ratio,
        )
    else:
        blur_kernel = parse_blur_kernel(
            physics_cfg.psf_mode, vol_info.blur_fwhm_voxels, physics_cfg.blur_kernel_fpath
        )

    mdf_loss_obj = None
    if loss_cfg.lambda_mdf > 0.0:
        if loss_cfg.mdf_weight_path is not None:
            mdf_loss_obj = MDFLoss(
                loss_cfg.mdf_weight_path,
                device=device,
                distance=loss_cfg.mdf_distance,
                input_range="0_1",
            )
        elif singan_cfg.enabled:
            planes = collect_training_planes(
                vols_z[0],
                vol_info.inplane_res,
                singan_cfg,
                clip_min=physics_cfg.clip_min,
                clip_max=physics_cfg.clip_max,
            )
            discs, _ = train_multislice_singan(
                planes, singan_cfg, device=device, save_path=weight_dir / "singan_mdf.pt"
            )
            mdf_loss_obj = MDFLoss(
                discs, device=device, distance=loss_cfg.mdf_distance, input_range="0_1"
            )

    if not args.quiet:
        print(f"[NextRT-SMORE Train] Training on {len(in_paths)} scan(s), sep={vol_info.slice_separation:.3f} -> {weight_dir}")

    train_models(
        vol_z=vol_z_arg,
        slice_separation=vol_info.slice_separation,
        blur_kernel=blur_kernel,
        physics_cfg=physics_cfg,
        model_cfg=model_cfg,
        loss_cfg=loss_cfg,
        train_cfg=train_cfg,
        weight_dir=weight_dir,
        device=device,
        lbl_z=lbl_z,
        label_map=label_map,
        mdf_loss_obj=mdf_loss_obj,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
