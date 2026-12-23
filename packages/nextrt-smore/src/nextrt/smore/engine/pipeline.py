"""End-to-end NextRT-SMORE pipeline orchestrator (PSF -> SinGAN-MDF -> Train -> Test -> iSMORE)."""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from ..config import (
    InferenceConfig,
    LossConfig,
    ModelConfig,
    PhysicsConfig,
    SinGANConfig,
    TrainConfig,
)
from ..data.membership import apply_relabel, index_labels
from ..data.support_dataset import SupportVolumeDataset
from ..losses.mdfloss import MDFLoss
from ..physics.blur import estimate_kernel_fwhm_voxels, parse_blur_kernel
from ..physics.dc import backproject_dc
from ..physics.espreso import estimate_psf_espreso
from ..physics.io import (
    inv_normalize,
    load_label_volume,
    load_volume,
    lr_axis_to_z,
    normalize,
    resolve_output_array,
    save_nifti,
    update_affine,
)
from ..singan.slice_selector import collect_training_planes
from ..singan.trainer import train_multislice_singan
from .inference import predict_volume
from .trainer import parse_device, train_models


def _resolve_output_scales(vol_info, init_interp: bool) -> list[float]:
    scales = [1.0, 1.0, 1.0]
    inplane_axes = [i for i in range(3) if i != vol_info.lr_axis]
    scales[inplane_axes[0]] = vol_info.scales_inplane[0]
    scales[inplane_axes[1]] = vol_info.scales_inplane[1]
    if init_interp:
        scales[vol_info.lr_axis] = 1.0 / vol_info.slice_separation
    return scales


def run_pipeline(
    in_fpath: Union[str, Path],
    out_dir: Union[str, Path],
    in_lbl_fpath: Optional[Union[str, Path]] = None,
    physics_cfg: Optional[PhysicsConfig] = None,
    model_cfg: Optional[ModelConfig] = None,
    loss_cfg: Optional[LossConfig] = None,
    singan_cfg: Optional[SinGANConfig] = None,
    train_cfg: Optional[TrainConfig] = None,
    infer_cfg: Optional[InferenceConfig] = None,
    save_weight_dir: Optional[Union[str, Path]] = None,
    gpu_id: int = 0,
    verbose: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """Run the complete NextRT-SMORE pipeline and write aligned NIfTI outputs."""
    t0 = time.time()
    physics_cfg = physics_cfg or PhysicsConfig()
    model_cfg = model_cfg or ModelConfig()
    loss_cfg = loss_cfg or LossConfig()
    singan_cfg = singan_cfg or SinGANConfig()
    train_cfg = train_cfg or TrainConfig()
    infer_cfg = infer_cfg or InferenceConfig()

    device = parse_device(gpu_id)
    in_path = Path(in_fpath).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    weight_dir = Path(save_weight_dir).resolve() if save_weight_dir is not None else (out_root / "weights")
    weight_dir.mkdir(parents=True, exist_ok=True)

    stem = in_path.name.split(".nii")[0]
    ext = ".nii.gz" if in_path.name.endswith(".nii.gz") else ".nii"
    out_img_path = out_root / f"{stem}{infer_cfg.suffix}{ext}"

    # ---- 1. Load image (& optional label) ----
    vol_info = load_volume(
        in_path,
        lr_axis=physics_cfg.lr_axis,
        slice_thickness=physics_cfg.slice_thickness,
        slice_spacing=physics_cfg.slice_spacing,
        inplane_acq_res=physics_cfg.inplane_acq_res,
        normalize_image=True,
        clip_min=physics_cfg.clip_min,
        clip_max=physics_cfg.clip_max,
        norm_mode=physics_cfg.norm_mode,
    )
    orig_shape = vol_info.image.shape

    lbl_indexed: Optional[np.ndarray] = None
    label_map: Optional[Dict[int, int]] = None
    out_lbl_path: Optional[Path] = None
    if in_lbl_fpath is not None:
        lbl_path = Path(in_lbl_fpath).resolve()
        raw_lbl = load_label_volume(lbl_path, expected_shape=orig_shape)
        label_map = index_labels(raw_lbl)
        lbl_indexed = apply_relabel(raw_lbl, label_map)
        lbl_stem = lbl_path.name.split(".nii")[0]
        if lbl_stem == stem:
            out_lbl_path = out_root / f"{lbl_stem}{infer_cfg.suffix}_lbl{ext}"
        else:
            out_lbl_path = out_root / f"{lbl_stem}{infer_cfg.suffix}{ext}"

    vol_z = lr_axis_to_z(vol_info.image, vol_info.lr_axis)
    lbl_z = lr_axis_to_z(lbl_indexed, vol_info.lr_axis) if lbl_indexed is not None else None

    if verbose:
        print(
            f"[NextRT-SMORE] Input={in_path.name} shape={orig_shape} "
            f"lr_axis={vol_info.lr_axis} sep={vol_info.slice_separation:.3f} "
            f"blur_fwhm_vox={vol_info.blur_fwhm_voxels:.3f} device={device}"
        )

    # ---- 2. PSF Kernel (ESPRESO or Physics) ----
    if physics_cfg.psf_mode.lower() == "espreso":
        blur_kernel, espreso_sec = estimate_psf_espreso(
            vol_z=vol_z,
            slice_separation=vol_info.slice_separation,
            device=device,
            n_taps=physics_cfg.n_taps_espreso,
            n_adv_steps=physics_cfg.espreso_steps,
            max_fwhm_ratio=physics_cfg.espreso_max_fwhm_ratio,
            save_fpath=out_root / f"{stem}_espreso_psf.npy",
            verbose=verbose,
        )
        est_fwhm_vox = estimate_kernel_fwhm_voxels(blur_kernel)
        if verbose:
            print(
                f"[NextRT-SMORE] ESPRESO finished in {espreso_sec:.2f}s | "
                f"estimated PSF FWHM = {est_fwhm_vox:.2f} vox ({est_fwhm_vox * min(vol_info.inplane_res):.2f} mm)"
            )
    else:
        blur_kernel = parse_blur_kernel(
            psf_mode=physics_cfg.psf_mode,
            blur_fwhm_voxels=vol_info.blur_fwhm_voxels,
            blur_kernel_fpath=physics_cfg.blur_kernel_fpath,
        )
        est_fwhm_vox = estimate_kernel_fwhm_voxels(blur_kernel)
        if verbose:
            print(
                f"[NextRT-SMORE] PSF mode={physics_cfg.psf_mode} | "
                f"kernel len={blur_kernel.shape[2]} | FWHM = {est_fwhm_vox:.2f} vox ({est_fwhm_vox * min(vol_info.inplane_res):.2f} mm)"
            )

    # ---- 3. Optional Multi-Slice SinGAN-MDF Feature Loss ----
    mdf_loss_obj: Optional[MDFLoss] = None
    defer_singan_to_iter1 = (
        singan_cfg.enabled
        and singan_cfg.train_on_iter1
        and loss_cfg.mdf_weight_path is None
        and train_cfg.n_iters >= 2
        and not train_cfg.support_fpaths
    )
    if (loss_cfg.lambda_mdf > 0.0 or loss_cfg.lambda_mdf_adv > 0.0) and not defer_singan_to_iter1:
        if loss_cfg.mdf_weight_path is not None:
            mdf_loss_obj = MDFLoss(
                loss_cfg.mdf_weight_path,
                device=device,
                distance=loss_cfg.mdf_distance,
                start_scale=loss_cfg.mdf_start_scale,
                adv_scales=loss_cfg.mdf_adv_scales,
                is_ascending=loss_cfg.mdf_is_ascending,
                reweight=loss_cfg.mdf_reweight,
                reweight_center=loss_cfg.mdf_reweight_center,
                reweight_sharpness=loss_cfg.mdf_reweight_sharpness,
                layers=loss_cfg.mdf_layers,
                input_range="0_1",
            )
        elif singan_cfg.enabled:
            planes = collect_training_planes(
                target_vol_z=vol_z,
                target_inplane_res=vol_info.inplane_res,
                cfg=singan_cfg,
                clip_min=physics_cfg.clip_min,
                clip_max=physics_cfg.clip_max,
            )
            mdf_ckpt_path = weight_dir / f"{stem}_singan_mdf.pt"
            discs, sg_sec = train_multislice_singan(
                planes_neg1_1=planes,
                cfg=singan_cfg,
                device=device,
                save_path=mdf_ckpt_path,
                blur_kernel=blur_kernel,
                slice_separation=vol_info.slice_separation,
                verbose=verbose,
            )
            if verbose:
                print(f"[NextRT-SMORE] SinGAN-MDF trained in {sg_sec:.2f}s -> {mdf_ckpt_path}")
            mdf_loss_obj = MDFLoss(
                discs,
                device=device,
                distance=loss_cfg.mdf_distance,
                start_scale=loss_cfg.mdf_start_scale,
                adv_scales=loss_cfg.mdf_adv_scales,
                is_ascending=loss_cfg.mdf_is_ascending,
                reweight=loss_cfg.mdf_reweight,
                reweight_center=loss_cfg.mdf_reweight_center,
                reweight_sharpness=loss_cfg.mdf_reweight_sharpness,
                layers=loss_cfg.mdf_layers,
                input_range="0_1",
            )
        else:
            raise ValueError(
                "lambda_mdf > 0 requires either `--mdf-weight-path` or `--use-mdf` (SinGAN training)."
            )

    # Original LR image in physical intensity scale for optional Back-Projection DC
    lr_phys = inv_normalize(vol_info.image, vol_info.orig_min, vol_info.orig_max, a=0.0, b=1.0)

    # ---- 4. Train & Predict (Hybrid Support-Volume OR Pure Self-Supervised + optional iSMORE) ----
    prev_states: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    final_img: Optional[np.ndarray] = None
    final_lbl: Optional[np.ndarray] = None

    if train_cfg.support_fpaths and lbl_z is None:
        # ---- Phase 1: Thin-Slice Support-Volume Pretraining (2D or 2.5D) ----
        target_inplane_mm = float(min(vol_info.inplane_res))
        output_grid = (
            model_cfg.single_grid.lower() if model_cfg.pipeline == "single" else "hr"
        )
        sup_sr_mode = (
            train_cfg.sr_input_mode if model_cfg.in_slices == 1 else "mixed"
        )
        if verbose:
            print(
                f"[NextRT-SMORE] Hybrid Phase 1: training {model_cfg.in_slices}D-slab "
                f"{model_cfg.backbone} on {len(train_cfg.support_fpaths)} thin-slice support volume(s)..."
            )

        support_ds = SupportVolumeDataset(
            support_sources=train_cfg.support_fpaths,
            target_inplane_mm=target_inplane_mm,
            slice_separation=vol_info.slice_separation,
            blur_kernel=blur_kernel,
            hr_patch_hw=(train_cfg.patch_size, train_cfg.patch_size),
            n_patches=train_cfg.n_patches,
            in_slices=model_cfg.in_slices,
            mode="AA" if model_cfg.pipeline == "aa_sr" else "SR",
            output_grid=output_grid,
            sr_input_mode=sup_sr_mode,
            interp_order=physics_cfg.interp_order,
            patch_sampling=train_cfg.patch_sampling,
            augment=train_cfg.augment,
            match_spacing=train_cfg.support_match_spacing,
            all_planes=train_cfg.support_all_planes,
            clip_min=physics_cfg.clip_min,
            clip_max=physics_cfg.clip_max,
        )

        phase1_wdir = (
            weight_dir / "support_pretrained"
            if train_cfg.finetune_patches > 0
            else weight_dir
        )
        models, _ = train_models(
            vol_z=vol_z,
            slice_separation=vol_info.slice_separation,
            blur_kernel=blur_kernel,
            physics_cfg=physics_cfg,
            model_cfg=model_cfg,
            loss_cfg=loss_cfg,
            train_cfg=train_cfg,
            weight_dir=phase1_wdir,
            device=device,
            mdf_loss_obj=mdf_loss_obj,
            dataset_override=support_ds,
            verbose=verbose,
        )

        final_img, final_lbl = predict_volume(
            vol_info=vol_info,
            models=models,
            physics_cfg=physics_cfg,
            model_cfg=model_cfg,
            infer_cfg=infer_cfg,
            device=device,
            verbose=verbose,
        )

        # ---- Phase 2: Optional Scan-Specific Fine-Tuning on Target Volume ----
        if train_cfg.finetune_patches > 0:
            if verbose:
                print(
                    f"[NextRT-SMORE] Hybrid Phase 2: scan-specific adaptation "
                    f"({train_cfg.finetune_patches} patches @ lr={train_cfg.finetune_lr:.1e})..."
                )
            prev_states = {k: m.state_dict() for k, m in models.items()}
            ft_ds = None
            if model_cfg.in_slices > 1:
                phase1_norm, _, _ = normalize(
                    final_img,
                    a=0.0,
                    b=1.0,
                    clip_min=physics_cfg.clip_min,
                    clip_max=physics_cfg.clip_max,
                )
                ft_ds = SupportVolumeDataset(
                    support_sources=[phase1_norm],
                    target_inplane_mm=target_inplane_mm,
                    slice_separation=vol_info.slice_separation,
                    blur_kernel=blur_kernel,
                    hr_patch_hw=(train_cfg.patch_size, train_cfg.patch_size),
                    n_patches=train_cfg.finetune_patches,
                    in_slices=model_cfg.in_slices,
                    mode="AA" if model_cfg.pipeline == "aa_sr" else "SR",
                    output_grid=output_grid,
                    sr_input_mode="mixed",
                    interp_order=physics_cfg.interp_order,
                    patch_sampling=train_cfg.patch_sampling,
                    augment=train_cfg.augment,
                    match_spacing=False,
                    all_planes=True,
                )

            models, _ = train_models(
                vol_z=vol_z,
                slice_separation=vol_info.slice_separation,
                blur_kernel=blur_kernel,
                physics_cfg=physics_cfg,
                model_cfg=model_cfg,
                loss_cfg=loss_cfg,
                train_cfg=train_cfg,
                weight_dir=weight_dir,
                device=device,
                mdf_loss_obj=mdf_loss_obj,
                prev_states=prev_states,
                n_patches_override=train_cfg.finetune_patches,
                lr_override=train_cfg.finetune_lr,
                dataset_override=ft_ds,
                verbose=verbose,
            )

            final_img, final_lbl = predict_volume(
                vol_info=vol_info,
                models=models,
                physics_cfg=physics_cfg,
                model_cfg=model_cfg,
                infer_cfg=infer_cfg,
                device=device,
                verbose=verbose,
            )
    else:
        train_vol_z = vol_z
        train_lbl_z = lbl_z

        for it in range(1, train_cfg.n_iters + 1):
            sub_p = (
                train_cfg.n_subsequent_patches
                if train_cfg.n_subsequent_patches is not None
                else max(1, int(round(0.75 * train_cfg.n_patches)))
            )
            n_patches = train_cfg.n_patches if it == 1 else sub_p
            iter_wdir = weight_dir if (train_cfg.n_iters == 1 or it == train_cfg.n_iters) else (weight_dir / f"iter{it}")

            models, timings = train_models(
                vol_z=train_vol_z,
                slice_separation=vol_info.slice_separation,
                blur_kernel=blur_kernel,
                physics_cfg=physics_cfg,
                model_cfg=model_cfg,
                loss_cfg=loss_cfg,
                train_cfg=train_cfg,
                weight_dir=iter_wdir,
                device=device,
                lbl_z=train_lbl_z,
                label_map=label_map,
                mdf_loss_obj=mdf_loss_obj,
                prev_states=prev_states,
                n_patches_override=n_patches,
                orig_vol_z=vol_z,
                verbose=verbose,
            )
            prev_states = {k: m.state_dict() for k, m in models.items()}

            # Always apply model to the ORIGINAL anisotropic volume
            final_img, final_lbl = predict_volume(
                vol_info=vol_info,
                models=models,
                physics_cfg=physics_cfg,
                model_cfg=model_cfg,
                infer_cfg=infer_cfg,
                device=device,
                lbl_indexed=lbl_indexed,
                label_map=label_map,
                verbose=verbose,
            )

            if physics_cfg.dc_iters > 0:
                final_img = backproject_dc(
                    sr_vol=final_img,
                    lr_vol=lr_phys,
                    blur_kernel=blur_kernel,
                    lr_axis=vol_info.lr_axis,
                    slice_separation=vol_info.slice_separation,
                    n_iters=physics_cfg.dc_iters,
                    order=physics_cfg.interp_order,
                    clamp_floor=physics_cfg.clamp_floor,
                    clamp_ceil=physics_cfg.clamp_ceil,
                )

            if train_cfg.save_intermediate and train_cfg.n_iters > 1:
                scales = _resolve_output_scales(vol_info, physics_cfg.init_interp)
                new_aff = update_affine(vol_info.affine, scales, old_shape=orig_shape, new_shape=final_img.shape)
                inter_arr, inter_dt, inter_si = resolve_output_array(final_img, vol_info, physics_cfg.output_dtype)
                save_nifti(
                    inter_arr, new_aff, vol_info.header, out_root / f"{stem}_iter{it}{ext}",
                    dtype=inter_dt, slope_inter=inter_si,
                )

            if it < train_cfg.n_iters:
                # Prepare thinner-slice training volume for next iSMORE iteration
                next_norm, _, _ = normalize(
                    final_img,
                    a=0.0,
                    b=1.0,
                    clip_min=physics_cfg.clip_min,
                    clip_max=physics_cfg.clip_max,
                    norm_mode=physics_cfg.norm_mode,
                )
                train_vol_z = lr_axis_to_z(next_norm, vol_info.lr_axis)
                if final_lbl is not None and label_map is not None:
                    train_lbl_z = lr_axis_to_z(apply_relabel(final_lbl, label_map), vol_info.lr_axis)

                # Optionally train SinGAN-MDF on THINNED Iter-1 axial slices before Iter 2+
                if it == 1 and defer_singan_to_iter1:
                    if verbose:
                        print("[NextRT-SMORE] Training Single-Patient Thinned SinGAN-MDF on Iter-1 axial slices...")
                    planes = collect_training_planes(
                        target_vol_z=train_vol_z,
                        target_inplane_res=vol_info.inplane_res,
                        cfg=singan_cfg,
                        clip_min=physics_cfg.clip_min,
                        clip_max=physics_cfg.clip_max,
                    )
                    mdf_ckpt_path = weight_dir / f"{stem}_iter1_thinned_singan_mdf.pt"
                    discs, sg_sec = train_multislice_singan(
                        planes_neg1_1=planes,
                        cfg=singan_cfg,
                        device=device,
                        save_path=mdf_ckpt_path,
                        blur_kernel=blur_kernel,
                        slice_separation=vol_info.slice_separation,
                        verbose=verbose,
                    )
                    if verbose:
                        print(f"[NextRT-SMORE] Thinned SinGAN-MDF trained in {sg_sec:.2f}s -> {mdf_ckpt_path}")
                    mdf_loss_obj = MDFLoss(
                        discs,
                        device=device,
                        distance=loss_cfg.mdf_distance,
                        start_scale=loss_cfg.mdf_start_scale,
                        adv_scales=loss_cfg.mdf_adv_scales,
                        is_ascending=loss_cfg.mdf_is_ascending,
                        reweight=loss_cfg.mdf_reweight,
                        reweight_center=loss_cfg.mdf_reweight_center,
                        reweight_sharpness=loss_cfg.mdf_reweight_sharpness,
                        layers=loss_cfg.mdf_layers,
                        input_range="0_1",
                    )

    assert final_img is not None

    # ---- 5. Save Final Outputs with Origin-Corrected Affine ----
    scales = _resolve_output_scales(vol_info, physics_cfg.init_interp)
    new_affine = update_affine(
        vol_info.affine,
        scales,
        old_shape=orig_shape,
        new_shape=final_img.shape,
    )
    out_arr, out_dt, out_si = resolve_output_array(final_img, vol_info, physics_cfg.output_dtype)
    save_nifti(out_arr, new_affine, vol_info.header, out_img_path, dtype=out_dt, slope_inter=out_si)

    if final_lbl is not None and out_lbl_path is not None:
        save_nifti(final_lbl, new_affine, vol_info.header, out_lbl_path, dtype=np.int16)

    if verbose:
        sz_mb = out_img_path.stat().st_size / 1e6 if out_img_path.exists() else 0.0
        print(f"[NextRT-SMORE] Done in {time.time() - t0:.2f}s -> {out_img_path} ({out_dt}, {sz_mb:.2f} MB)")
        print(f"[NextRT-SMORE] Reusable weights -> {weight_dir}")
        if out_lbl_path is not None:
            print(f"[NextRT-SMORE] Enhanced label -> {out_lbl_path}")

    return out_img_path, out_lbl_path


def _resolve_dc_blur_kernel(
    vol_info,
    vol_z: np.ndarray,
    physics_cfg: PhysicsConfig,
    weight_dir: Path,
    device: torch.device,
    verbose: bool = True,
) -> torch.Tensor:
    """Resolve the PSF blur kernel used for optional Back-Projection DC during inference."""
    mode = physics_cfg.psf_mode.lower()
    if mode == "saved":
        saved_npy = weight_dir / "blur_kernel.npy"
        if saved_npy.exists():
            return parse_blur_kernel("gaussian", vol_info.blur_fwhm_voxels, blur_kernel_fpath=saved_npy)
        # Fallback: inspect checkpoint metadata
        for stage in ("SR", "AA"):
            ckpt_p = weight_dir / f"{stage}_best_weights.pt"
            if ckpt_p.exists():
                ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and ckpt.get("blur_kernel") is not None:
                    arr = np.asarray(ckpt["blur_kernel"], dtype=np.float32).squeeze()
                    arr = arr / max(float(arr.sum()), 1e-12)
                    return torch.from_numpy(arr[None, None, :, None].copy()).float()
        if verbose:
            print("[NextRT-SMORE] Saved blur kernel not found in weight_dir; falling back to gaussian header PSF.")
        return parse_blur_kernel("gaussian", vol_info.blur_fwhm_voxels)

    if mode == "espreso":
        k, _ = estimate_psf_espreso(
            vol_z=vol_z,
            slice_separation=vol_info.slice_separation,
            device=device,
            n_taps=physics_cfg.n_taps_espreso,
            n_adv_steps=physics_cfg.espreso_steps,
            max_fwhm_ratio=physics_cfg.espreso_max_fwhm_ratio,
            verbose=verbose,
        )
        return k

    return parse_blur_kernel(
        psf_mode=physics_cfg.psf_mode,
        blur_fwhm_voxels=vol_info.blur_fwhm_voxels,
        blur_kernel_fpath=physics_cfg.blur_kernel_fpath,
    )


def run_inference(
    in_fpath: Union[str, Path],
    weight_dir: Union[str, Path],
    out_fpath: Optional[Union[str, Path]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    in_lbl_fpath: Optional[Union[str, Path]] = None,
    out_lbl_fpath: Optional[Union[str, Path]] = None,
    physics_cfg: Optional[PhysicsConfig] = None,
    infer_cfg: Optional[InferenceConfig] = None,
    gpu_id: int = 0,
    verbose: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """Zero-retraining inference on any new NIfTI volume using saved NextRT-SMORE weights.

    Automatically reconstructs the exact model architecture (`AA`/`SR`, `NAFNet`/`EDSR`/`WDSR`,
    2D or 2.5D, image-only or joint image+label) from `weight_dir`, adapts cleanly to new
    volume dimensions/spacing/lr_axis, and applies optional Back-Projection DC (`dc_iters`).
    """
    from .inference import load_trained_models

    t0 = time.time()
    physics_cfg = physics_cfg or PhysicsConfig(psf_mode="gaussian")
    infer_cfg = infer_cfg or InferenceConfig()
    device = parse_device(gpu_id)

    in_path = Path(in_fpath).resolve()
    wdir = Path(weight_dir).resolve()

    if out_fpath is not None:
        out_img_path = Path(out_fpath).resolve()
        out_img_path.parent.mkdir(parents=True, exist_ok=True)
    elif out_dir is not None:
        odir = Path(out_dir).resolve()
        odir.mkdir(parents=True, exist_ok=True)
        stem = in_path.name.split(".nii")[0]
        ext = ".nii.gz" if in_path.name.endswith(".nii.gz") else ".nii"
        out_img_path = odir / f"{stem}{infer_cfg.suffix}{ext}"
    else:
        raise ValueError("Provide either `out_fpath` or `out_dir` for inference.")

    vol_info = load_volume(
        in_path,
        lr_axis=physics_cfg.lr_axis,
        slice_thickness=physics_cfg.slice_thickness,
        slice_spacing=physics_cfg.slice_spacing,
        inplane_acq_res=physics_cfg.inplane_acq_res,
        normalize_image=True,
        clip_min=physics_cfg.clip_min,
        clip_max=physics_cfg.clip_max,
        norm_mode=physics_cfg.norm_mode,
    )
    orig_shape = vol_info.image.shape

    models, model_cfg, output_grid, label_map = load_trained_models(wdir, device=device)

    # Inform user if LR-grid pixel-shuffle weights are applied to a different anisotropy ratio
    sr_ckpt_p = wdir / "SR_best_weights.pt"
    if output_grid == "lr" and sr_ckpt_p.exists() and verbose:
        ckpt_meta = torch.load(str(sr_ckpt_p), map_location="cpu", weights_only=False)
        trained_sep = ckpt_meta.get("slice_separation")
        if trained_sep is not None and abs(float(trained_sep) - vol_info.slice_separation) > 0.15:
            print(
                f"[NextRT-SMORE] Note: LR-grid weights were trained for sep={float(trained_sep):.2f} "
                f"while input has sep={vol_info.slice_separation:.2f} (HR-grid AA+SR weights generalize freely across sep)."
            )

    lbl_indexed = None
    if in_lbl_fpath is not None:
        raw_lbl = load_label_volume(in_lbl_fpath, expected_shape=orig_shape)
        if label_map is None:
            raise ValueError(
                "Label input provided (`--in-lbl`), but loaded weights are not a joint image+label model."
            )
        lbl_indexed = apply_relabel(raw_lbl, label_map)
    elif label_map is not None:
        raise ValueError(
            "Loaded weights are a joint image+label model (`n_lbl_classes` > 0); please provide `--in-lbl`."
        )

    if verbose:
        print(
            f"[NextRT-SMORE Infer] Input={in_path.name} shape={orig_shape} "
            f"lr_axis={vol_info.lr_axis} sep={vol_info.slice_separation:.3f} "
            f"weights={wdir.name} ({model_cfg.backbone}/{model_cfg.pipeline}) dc_iters={physics_cfg.dc_iters}"
        )

    sr_img, sr_lbl = predict_volume(
        vol_info=vol_info,
        models=models,
        physics_cfg=physics_cfg,
        model_cfg=model_cfg,
        infer_cfg=infer_cfg,
        device=device,
        lbl_indexed=lbl_indexed,
        label_map=label_map,
        verbose=verbose,
    )

    if physics_cfg.dc_iters > 0:
        vol_z = lr_axis_to_z(vol_info.image, vol_info.lr_axis)
        blur_kernel = _resolve_dc_blur_kernel(
            vol_info=vol_info,
            vol_z=vol_z,
            physics_cfg=physics_cfg,
            weight_dir=wdir,
            device=device,
            verbose=verbose,
        )
        lr_phys = inv_normalize(vol_info.image, vol_info.orig_min, vol_info.orig_max, a=0.0, b=1.0)
        sr_img = backproject_dc(
            sr_vol=sr_img,
            lr_vol=lr_phys,
            blur_kernel=blur_kernel,
            lr_axis=vol_info.lr_axis,
            slice_separation=vol_info.slice_separation,
            n_iters=physics_cfg.dc_iters,
            order=physics_cfg.interp_order,
            clamp_floor=physics_cfg.clamp_floor,
            clamp_ceil=physics_cfg.clamp_ceil,
        )

    scales = _resolve_output_scales(vol_info, physics_cfg.init_interp)
    new_affine = update_affine(vol_info.affine, scales, old_shape=orig_shape, new_shape=sr_img.shape)
    out_arr, out_dt, out_si = resolve_output_array(sr_img, vol_info, physics_cfg.output_dtype)
    save_nifti(out_arr, new_affine, vol_info.header, out_img_path, dtype=out_dt, slope_inter=out_si)

    out_lbl_path: Optional[Path] = None
    if sr_lbl is not None:
        if out_lbl_fpath is not None:
            out_lbl_path = Path(out_lbl_fpath).resolve()
        else:
            out_lbl_path = out_img_path.with_name(out_img_path.name.replace(".nii", "_lbl.nii"))
        out_lbl_path.parent.mkdir(parents=True, exist_ok=True)
        save_nifti(sr_lbl, new_affine, vol_info.header, out_lbl_path, dtype=np.int16)

    if verbose:
        sz_mb = out_img_path.stat().st_size / 1e6 if out_img_path.exists() else 0.0
        print(f"[NextRT-SMORE Infer] Done in {time.time() - t0:.2f}s -> {out_img_path} ({out_dt}, {sz_mb:.2f} MB)")
        if out_lbl_path is not None:
            print(f"[NextRT-SMORE Infer] Enhanced label -> {out_lbl_path}")

    return out_img_path, out_lbl_path
