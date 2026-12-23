"""Shared CLI argument groups for NextRT-SMORE entry points."""

import argparse
from typing import Tuple

from ..config import (
    InferenceConfig,
    LossConfig,
    ModelConfig,
    PhysicsConfig,
    SinGANConfig,
    TrainConfig,
)


def add_physics_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Physics & Normalization")
    grp.add_argument("--lr-axis", type=int, default=None)
    grp.add_argument("--slice-thickness", type=float, default=None)
    grp.add_argument("--slice-spacing", type=float, default=None)
    grp.add_argument("--inplane-acq-res", type=float, nargs=2, default=None)
    grp.add_argument(
        "--psf-mode",
        type=str,
        default="espreso",
        choices=["espreso", "rf-pulse-slr", "gaussian", "rect", "boxcar", "hann", "hamming", "blackman", "cosine", "parzen", "saved"],
    )
    grp.add_argument("--blur-kernel-fpath", type=str, default=None)
    grp.add_argument("--n-taps-espreso", type=int, default=21)
    grp.add_argument("--espreso-steps", type=int, default=None)
    grp.add_argument("--espreso-max-fwhm-ratio", type=float, default=None, help="Upper bound on ESPRESO PSF FWHM in multiples of slice_separation (default 1.65; 1.90 with --sharper).")
    grp.add_argument("--sharper", action="store_true", default=False, help="Crisper through-plane restoration: raises ESPRESO FWHM ceiling (1.65->1.90), boosts Sobel/FFT/NGF edge weights, and uses magnitude-weighted FBA (p=2).")
    grp.add_argument("--interp-order", type=int, default=3)
    grp.add_argument("--lbl-interp-order", type=int, default=0)
    grp.add_argument("--no-init-interp", action="store_true", default=False)
    grp.add_argument("--norm-mode", type=str, default="percentile", choices=["percentile", "minmax"], help="percentile=unclipped [min,p99_fg]->[0,1] (keeps MRI organs well-scaled); minmax=[min,max]->[0,1].")
    grp.add_argument("--clip-min", type=float, default=None, help="e.g. -1000 for CT HU")
    grp.add_argument("--clip-max", type=float, default=None, help="e.g. 3000 for CT HU")
    grp.add_argument("--clamp-floor", type=float, default=None)
    grp.add_argument("--clamp-ceil", type=float, default=None)
    grp.add_argument(
        "--output-dtype",
        type=str,
        default="match",
        choices=["match", "int16", "uint16", "int32", "float16", "float32"],
        help="Output NIfTI dtype: 'match' preserves source integer/float precision for compact .nii.gz files.",
    )
    grp.add_argument("--dc-iters", type=int, default=5, help="Iterative back-projection DC steps enforcing A(x)=y.")


def add_model_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Model & Pipeline")
    grp.add_argument(
        "--preset",
        type=str,
        default="fast",
        choices=["eclare_nafnet", "eclare", "turbo", "fast", "quality"],
        help=(
            "Speed/quality preset (4x T1w MRI gain vs cubic baseline 28.52 dB on RTX 5090): "
            "eclare_nafnet (~36 s, +1.98 dB / 30.49 dB: 1-stage LR NAFNet w=48); "
            "eclare (~50 s, +2.17 dB / 30.68 dB: faithful ECLARE LR WDSR-B 16x256 + L1+Sobel); "
            "turbo (~98 s, +2.86 dB / 31.37 dB: 1-stage HR NAFNet w=32, p=48, iSMORE x3, FBA4); "
            "fast [default] (~5 min, +3.15 dB / 31.66 dB: 1-stage HR NAFNet w=64, p=64, iSMORE x3, FBA4, 2x faster infer); "
            "quality (~9.5 min, ~+3.5 dB / ~32.0 dB: 1-stage HR NAFNet w=64, p=64, 128k->96kx2, iSMORE x3)."
        ),
    )
    grp.add_argument("--backbone", type=str, default=None, choices=["nafnet", "edsr", "wdsr", "eclare", "eclare_nafnet"])
    grp.add_argument("--pipeline", type=str, default=None, choices=["aa_sr", "single"])
    grp.add_argument("--single-grid", type=str, default=None, choices=["hr", "lr"])
    grp.add_argument("--joint-mode", type=str, default="dual_head", choices=["dual_head", "explicit"])
    grp.add_argument("--n-resblocks", type=int, default=32)
    grp.add_argument("--n-filters", type=int, default=256)
    grp.add_argument("--kernel-size", type=int, default=3)
    grp.add_argument("--naf-width", type=int, default=None)
    grp.add_argument("--naf-enc-blocks", type=int, nargs="+", default=None)
    grp.add_argument("--naf-middle-blocks", type=int, default=None)
    grp.add_argument("--naf-dec-blocks", type=int, nargs="+", default=None)
    grp.add_argument("--in-slices", type=int, default=1, help="2.5D slab depth (1=2D, odd>1 e.g. 5=2.5D).")
    grp.add_argument("--wdsr-blocks", type=int, default=16)
    grp.add_argument("--wdsr-channels", type=int, default=None)
    grp.add_argument("--pretrain-weight-dir", type=str, default=None)


def add_loss_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Loss Functions")
    grp.add_argument("--lambda-l1", type=float, default=None)
    grp.add_argument("--lambda-l2", type=float, default=0.0)
    grp.add_argument("--lambda-sobel", type=float, default=None)
    grp.add_argument("--lambda-ngf", type=float, default=None)
    grp.add_argument("--alpha-ngf", type=float, default=0.015)
    grp.add_argument("--ngf-variant", type=str, default="standard", choices=["standard", "leclerc"])
    grp.add_argument("--lambda-mssim", type=float, default=0.0)
    grp.add_argument("--lambda-ssim", type=float, default=0.0)
    grp.add_argument("--ssim-window-size", type=int, default=11)
    grp.add_argument("--lambda-l1-mssim", type=float, default=None)
    grp.add_argument("--l1-mssim-alpha", type=float, default=0.84)
    grp.add_argument("--lambda-fft", type=float, default=None)
    grp.add_argument("--lambda-ax-cons", type=float, default=0.0, help="Forward-physics cycle consistency ||A(G(y_ax)) - y_ax||_1 on axial batches.")
    grp.add_argument("--lambda-tp-cons", type=float, default=0.0, help="Dual-domain real sagittal/coronal physics cycle ||A(G(y_tp)) - y_tp||_1.")
    grp.add_argument("--lambda-tp-s2", type=float, default=0.0, help="Directional 1D-Z S2 sharpness CDF matching between real through-plane and HR axial.")
    grp.add_argument("--tp-batch-ratio", type=float, default=0.5, help="Fraction of batch_size sampled for real through-plane patches.")
    grp.add_argument("--lambda-mdf", type=float, default=0.0)
    grp.add_argument("--lambda-mdf-adv", type=float, default=0.0)
    grp.add_argument("--mdf-adv-scales", type=int, nargs=2, default=None, help="Scale slice [lo, hi) for critic realism loss, e.g. 0 6.")
    grp.add_argument("--mdf-weight-path", type=str, default=None)
    grp.add_argument("--mdf-on", type=str, default="sr", choices=["sr", "both"])
    grp.add_argument("--mdf-distance", type=str, default="rmse", choices=["rmse", "l1", "l2"])
    grp.add_argument("--mdf-start-scale", type=int, default=0)
    grp.add_argument("--mdf-reweight", action="store_true", default=False)
    grp.add_argument("--mdf-reweight-center", type=float, default=0.5)
    grp.add_argument("--mdf-reweight-sharpness", type=float, default=1.0)
    grp.add_argument("--lambda-img", type=float, default=10.0)
    grp.add_argument("--lambda-lbl", type=float, default=1.0)
    grp.add_argument("--lambda-ce", type=float, default=1.0)
    grp.add_argument("--lambda-dice", type=float, default=0.5)
    grp.add_argument("--lambda-focal", type=float, default=0.0)
    grp.add_argument("--no-class-weights", action="store_true", default=False)


def add_singan_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Multi-Slice SinGAN-MDF")
    grp.add_argument("--use-mdf", action="store_true", default=False, help="Train task-specific MDF discriminators automatically if no --mdf-weight-path is provided.")
    grp.add_argument("--mdf-mode", type=str, default="sisr", choices=["sisr", "smore_sr", "singan"], help="sisr=gfxdisp/mdf SISR (z=0, alpha=100), smore_sr=SMORE 1D-PSF task MDF, singan=unconditional.")
    grp.add_argument("--mdf-train-on-iter1", action="store_true", default=False, help="With --n-iters >= 2, train MDF on thinned Iter-1 axial slices instead of original thick slices.")
    grp.add_argument("--mdf-support-fpath", type=str, action="append", default=[], help="External HR support NIfTI volume(s) (repeatable).")
    grp.add_argument("--mdf-exclude-target", action="store_true", default=False, help="Train SinGAN strictly on support volume(s), excluding target slices.")
    grp.add_argument("--mdf-n-slices", type=int, default=8)
    grp.add_argument("--mdf-slices", type=int, nargs="+", default=None)
    grp.add_argument("--mdf-slice-selection", type=str, default="gradient", choices=["gradient", "uniform"])
    grp.add_argument("--mdf-no-spacing-match", action="store_true", default=False)
    grp.add_argument("--mdf-scale-factor", type=float, default=0.75)
    grp.add_argument("--mdf-min-size", type=int, default=25)
    grp.add_argument("--mdf-max-size", type=int, default=256)
    grp.add_argument("--mdf-niter", type=int, default=1000)
    grp.add_argument("--mdf-batch-size", type=int, default=4)


def add_train_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Training")
    grp.add_argument("--n-patches", type=int, default=None)
    grp.add_argument("--n-subsequent-patches", type=int, default=None)
    grp.add_argument("--batch-size", type=int, default=None)
    grp.add_argument("--patch-size", type=int, default=None)
    grp.add_argument("--n-aug-rots", type=int, default=None)
    grp.add_argument("--learning-rate", type=float, default=None)
    grp.add_argument("--weight-decay", type=float, default=0.0)
    grp.add_argument("--scheduler", type=str, default="onecycle", choices=["onecycle", "cosine", "none"])
    grp.add_argument("--sr-input-mode", type=str, default="cascade", choices=["cascade", "mixed", "blur", "alias"])
    grp.add_argument("--no-amp", action="store_true", default=False)
    grp.add_argument("--patch-sampling", type=str, default="gradient", choices=["gradient", "uniform"])
    grp.add_argument("--no-augment", action="store_true", default=False)
    grp.add_argument("--num-workers", type=int, default=4)
    grp.add_argument("--seed", type=int, default=0)
    grp.add_argument("--n-iters", type=int, default=None)
    grp.add_argument("--support-fpath", type=str, action="append", default=[], help="Thin-slice HR support volume(s) for Hybrid SMORE (repeatable).")
    grp.add_argument("--finetune-patches", type=int, default=0, help="Phase 2 scan-specific fine-tuning patches after support pretraining.")
    grp.add_argument("--finetune-lr", type=float, default=5e-5)
    grp.add_argument("--save-intermediate", action="store_true", default=False)


def add_infer_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Inference & FBA")
    grp.add_argument("--n-rots", type=int, default=None)
    grp.add_argument("--infer-batch-size", type=int, default=4)
    grp.add_argument("--img-fba-p", type=str, default=None)
    grp.add_argument("--lbl-fba-p", type=str, default="0")
    grp.add_argument("--hard-label-propagation", action="store_true", default=False)
    grp.add_argument("--suffix", type=str, default="_nextrt_smore")


def configs_from_args(
    args: argparse.Namespace,
) -> Tuple[PhysicsConfig, ModelConfig, LossConfig, SinGANConfig, TrainConfig, InferenceConfig]:
    preset = getattr(args, "preset", "fast") or "fast"
    if preset == "turbo":
        def_bb, def_pipe, def_grid = "nafnet", "single", "hr"
        def_w, def_enc, def_mid, def_dec = 32, (2, 2, 2), 2, (2, 2, 2)
        def_wdsr_ch = 32
        def_patches, def_sub_patches, def_psize, def_bs, def_lr = 48000, 32000, 48, 32, 6e-4
        def_iters, def_aug_rots, def_rots, def_espreso = 3, 4, 4, 800
    elif preset == "eclare_nafnet":
        def_bb, def_pipe, def_grid = "eclare_nafnet", "single", "lr"
        def_w, def_enc, def_mid, def_dec = 48, (2,), 4, (2,)
        def_wdsr_ch = 256
        def_patches, def_sub_patches, def_psize, def_bs, def_lr = 192000, None, 16, 64, 2e-3
        def_iters, def_aug_rots, def_rots, def_espreso = 1, 2, 2, 800
    elif preset == "eclare":
        def_bb, def_pipe, def_grid = "eclare", "single", "lr"
        def_w, def_enc, def_mid, def_dec = 48, (2, 2, 4), 4, (2, 2, 2)
        def_wdsr_ch = 256
        def_patches, def_sub_patches, def_psize, def_bs, def_lr = 256000, None, 12, 128, 3e-4
        def_iters, def_aug_rots, def_rots, def_espreso = 1, 2, 2, 800
    elif preset == "quality":
        def_bb, def_pipe, def_grid = "nafnet", "single", "hr"
        def_w, def_enc, def_mid, def_dec = 64, (2, 2, 4, 6), 6, (2, 2, 2, 2)
        def_wdsr_ch = 32
        def_patches, def_sub_patches, def_psize, def_bs, def_lr = 128000, 96000, 64, 32, 4e-4
        def_iters, def_aug_rots, def_rots, def_espreso = 3, 4, 4, 800
    else:  # "fast" default (~5 min, +3.15 dB over cubic, 1-stage HR NAFNet w=64, p=64, iSMORE x3)
        def_bb, def_pipe, def_grid = "nafnet", "single", "hr"
        def_w, def_enc, def_mid, def_dec = 64, (2, 2, 4, 6), 6, (2, 2, 2, 2)
        def_wdsr_ch = 32
        def_patches, def_sub_patches, def_psize, def_bs, def_lr = 64000, 48000, 64, 32, 4e-4
        def_iters, def_aug_rots, def_rots, def_espreso = 3, 4, 4, 800

    sharper = bool(getattr(args, "sharper", False))
    def_max_fwhm = 1.90 if sharper else 1.65
    def_fba_p = "2" if sharper else "0"

    physics_cfg = PhysicsConfig(
        lr_axis=getattr(args, "lr_axis", None),
        slice_thickness=getattr(args, "slice_thickness", None),
        slice_spacing=getattr(args, "slice_spacing", None),
        inplane_acq_res=tuple(args.inplane_acq_res) if getattr(args, "inplane_acq_res", None) else None,
        psf_mode=getattr(args, "psf_mode", "espreso"),
        blur_kernel_fpath=getattr(args, "blur_kernel_fpath", None),
        n_taps_espreso=getattr(args, "n_taps_espreso", 21),
        espreso_steps=getattr(args, "espreso_steps", None) or def_espreso,
        espreso_max_fwhm_ratio=(
            getattr(args, "espreso_max_fwhm_ratio", None)
            if getattr(args, "espreso_max_fwhm_ratio", None) is not None
            else def_max_fwhm
        ),
        interp_order=getattr(args, "interp_order", 3),
        lbl_interp_order=getattr(args, "lbl_interp_order", 0),
        init_interp=not getattr(args, "no_init_interp", False),
        norm_mode=getattr(args, "norm_mode", "percentile"),
        clip_min=getattr(args, "clip_min", None),
        clip_max=getattr(args, "clip_max", None),
        clamp_floor=getattr(args, "clamp_floor", None),
        clamp_ceil=getattr(args, "clamp_ceil", None),
        output_dtype=getattr(args, "output_dtype", "match"),
        dc_iters=getattr(args, "dc_iters", 5),
    )

    model_cfg = ModelConfig(
        backbone=getattr(args, "backbone", None) or def_bb,
        pipeline=getattr(args, "pipeline", None) or def_pipe,
        single_grid=getattr(args, "single_grid", None) or def_grid,
        joint_mode=getattr(args, "joint_mode", "dual_head"),
        n_resblocks=getattr(args, "n_resblocks", 32),
        n_filters=getattr(args, "n_filters", 256),
        kernel_size=getattr(args, "kernel_size", 3),
        naf_width=getattr(args, "naf_width", None) or def_w,
        naf_enc_blocks=tuple(getattr(args, "naf_enc_blocks", None) or def_enc),
        naf_middle_blocks=getattr(args, "naf_middle_blocks", None) or def_mid,
        naf_dec_blocks=tuple(getattr(args, "naf_dec_blocks", None) or def_dec),
        in_slices=getattr(args, "in_slices", 1),
        wdsr_blocks=getattr(args, "wdsr_blocks", 16),
        wdsr_channels=getattr(args, "wdsr_channels", None) or def_wdsr_ch,
        pretrain_weight_dir=getattr(args, "pretrain_weight_dir", None),
    )

    lambda_mdf = getattr(args, "lambda_mdf", 0.0)
    use_mdf = getattr(args, "use_mdf", False)
    if use_mdf and lambda_mdf <= 0.0:
        lambda_mdf = 0.1  # sensible default when user sets --use-mdf without explicit weight

    if preset in ("eclare", "eclare_nafnet"):
        def_l1 = 1.0
        def_sobel = 1.0 if sharper else 0.5
        def_l1_mssim = 0.0
        def_fft = 0.25 if sharper else 0.0
    else:
        def_l1 = 0.0
        def_sobel = 1.0 if sharper else 0.5
        def_l1_mssim = 1.0
        def_fft = 1.0 if sharper else 0.5
    def_ngf = 0.25 if sharper else 0.0

    def _opt(name: str, default: float) -> float:
        v = getattr(args, name, None)
        return default if v is None else float(v)

    loss_cfg = LossConfig(
        lambda_l1=_opt("lambda_l1", def_l1),
        lambda_l2=getattr(args, "lambda_l2", 0.0),
        lambda_sobel=_opt("lambda_sobel", def_sobel),
        lambda_ngf=_opt("lambda_ngf", def_ngf),
        alpha_ngf=getattr(args, "alpha_ngf", 0.015),
        ngf_variant=getattr(args, "ngf_variant", "standard"),
        lambda_mssim=getattr(args, "lambda_mssim", 0.0),
        lambda_ssim=getattr(args, "lambda_ssim", 0.0),
        ssim_window_size=getattr(args, "ssim_window_size", 11),
        lambda_l1_mssim=_opt("lambda_l1_mssim", def_l1_mssim),
        l1_mssim_alpha=getattr(args, "l1_mssim_alpha", 0.84),
        lambda_fft=_opt("lambda_fft", def_fft),
        lambda_ax_cons=getattr(args, "lambda_ax_cons", 0.0),
        lambda_tp_cons=getattr(args, "lambda_tp_cons", 0.0),
        lambda_tp_s2=getattr(args, "lambda_tp_s2", 0.0),
        tp_batch_ratio=getattr(args, "tp_batch_ratio", 0.5),
        lambda_mdf=lambda_mdf,
        lambda_mdf_adv=getattr(args, "lambda_mdf_adv", 0.0),
        mdf_adv_scales=tuple(args.mdf_adv_scales) if getattr(args, "mdf_adv_scales", None) else None,
        mdf_weight_path=getattr(args, "mdf_weight_path", None),
        mdf_on=getattr(args, "mdf_on", "sr"),
        mdf_distance=getattr(args, "mdf_distance", "rmse"),
        mdf_start_scale=getattr(args, "mdf_start_scale", 0),
        mdf_reweight=getattr(args, "mdf_reweight", False),
        mdf_reweight_center=getattr(args, "mdf_reweight_center", 0.5),
        mdf_reweight_sharpness=getattr(args, "mdf_reweight_sharpness", 1.0),
        lambda_img=getattr(args, "lambda_img", 10.0),
        lambda_lbl=getattr(args, "lambda_lbl", 1.0),
        lambda_ce=getattr(args, "lambda_ce", 1.0),
        lambda_dice=getattr(args, "lambda_dice", 0.5),
        lambda_focal=getattr(args, "lambda_focal", 0.0),
        use_class_weights=not getattr(args, "no_class_weights", False),
    )

    singan_cfg = SinGANConfig(
        enabled=use_mdf,
        mode=getattr(args, "mdf_mode", "sisr"),
        train_on_iter1=getattr(args, "mdf_train_on_iter1", False),
        support_fpaths=list(getattr(args, "mdf_support_fpath", []) or []),
        include_target=not getattr(args, "mdf_exclude_target", False),
        n_slices=getattr(args, "mdf_n_slices", 8),
        slice_indices=getattr(args, "mdf_slices", None),
        slice_selection=getattr(args, "mdf_slice_selection", "gradient"),
        match_target_spacing=not getattr(args, "mdf_no_spacing_match", False),
        scale_factor=getattr(args, "mdf_scale_factor", 0.75),
        min_size=getattr(args, "mdf_min_size", 25),
        max_size=getattr(args, "mdf_max_size", 256),
        niter=getattr(args, "mdf_niter", 1000),
        batch_size=getattr(args, "mdf_batch_size", 4),
        seed=getattr(args, "seed", 0),
    )

    train_cfg = TrainConfig(
        n_patches=getattr(args, "n_patches", None) or def_patches,
        n_subsequent_patches=(
            getattr(args, "n_subsequent_patches", None)
            if getattr(args, "n_subsequent_patches", None) is not None
            else def_sub_patches
        ),
        batch_size=getattr(args, "batch_size", None) or def_bs,
        patch_size=getattr(args, "patch_size", None) or def_psize,
        n_aug_rots=getattr(args, "n_aug_rots", None) or def_aug_rots,
        learning_rate=getattr(args, "learning_rate", None) or def_lr,
        weight_decay=getattr(args, "weight_decay", 0.0),
        scheduler=getattr(args, "scheduler", "onecycle"),
        sr_input_mode=getattr(args, "sr_input_mode", "cascade"),
        use_amp=not getattr(args, "no_amp", False),
        patch_sampling=getattr(args, "patch_sampling", "gradient"),
        augment=not getattr(args, "no_augment", False),
        num_workers=getattr(args, "num_workers", 4),
        seed=getattr(args, "seed", 0),
        n_iters=getattr(args, "n_iters", None) or def_iters,
        support_fpaths=list(getattr(args, "support_fpath", []) or []),
        finetune_patches=getattr(args, "finetune_patches", 0),
        finetune_lr=getattr(args, "finetune_lr", 5e-5),
        save_intermediate=getattr(args, "save_intermediate", False),
    )

    infer_cfg = InferenceConfig(
        n_rots=getattr(args, "n_rots", None) or def_rots,
        batch_size=getattr(args, "infer_batch_size", 4),
        use_amp=not getattr(args, "no_amp", False),
        img_fba_p=getattr(args, "img_fba_p", None) or def_fba_p,
        lbl_fba_p=getattr(args, "lbl_fba_p", "0"),
        soft_label_propagation=not getattr(args, "hard_label_propagation", False),
        suffix=getattr(args, "suffix", "_nextrt_smore"),
    )

    return physics_cfg, model_cfg, loss_cfg, singan_cfg, train_cfg, infer_cfg
