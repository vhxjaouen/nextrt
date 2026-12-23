"""Configuration dataclasses for NextRT-SMORE."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class PhysicsConfig:
    """Acquisition physics, PSF, and normalization settings."""

    lr_axis: Optional[int] = None
    slice_thickness: Optional[float] = None
    slice_spacing: Optional[float] = None
    inplane_acq_res: Optional[Tuple[float, float]] = None

    # PSF kernel mode: "espreso" (recommended auto-PSF), "rf-pulse-slr", "gaussian", "custom", or scipy window
    psf_mode: str = "espreso"
    blur_kernel_fpath: Optional[str] = None
    n_taps_espreso: int = 21
    espreso_steps: int = 800
    espreso_max_fwhm_ratio: float = 1.65

    # Interpolation order for through-plane / in-plane image resampling
    interp_order: int = 3
    # Label degradation interpolation order (0 = nearest neighbor, 1 = linear soft membership)
    lbl_interp_order: int = 0
    # Whether input is already interpolated through-plane
    init_interp: bool = True

    # Reversible intensity normalization:
    # "percentile" = unclipped [min, p99_fg] -> [0, 1] (keeps MRI organs in [0.15, 0.85] across patients)
    # "minmax"     = classic [min, max] -> [0, 1]
    norm_mode: str = "percentile"
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None
    clamp_floor: Optional[float] = None
    clamp_ceil: Optional[float] = None
    # Output NIfTI dtype: "match" (preserves source integer/float precision & compact gzip),
    # "int16", "uint16", "int32", "float16", or "float32"
    output_dtype: str = "match"
    # Iterative Back-Projection Data Consistency (default 5 steps enforcing A(x) = y)
    dc_iters: int = 5


@dataclass
class ModelConfig:
    """Backbone and pipeline architecture settings."""

    # Backbone: "nafnet" (default), "edsr", "wdsr", "eclare", "eclare_nafnet"
    backbone: str = "nafnet"
    # Pipeline: "single" (1-stage HR default, Pareto-optimal with iSMORE x3) or "aa_sr" (2-stage cascade)
    pipeline: str = "single"
    # For single-stage pipeline: "hr" (pre-interpolated grid, default) or "lr" (LR-grid + pixel shuffle)
    single_grid: str = "hr"

    # EDSR hyperparameters
    n_resblocks: int = 32
    n_filters: int = 256
    kernel_size: int = 3
    res_scale: float = 0.1

    # NAFNet hyperparameters (default --preset fast: 1-stage w=64, p=64, iSMORE x3, ~5 min on RTX 5090)
    naf_width: int = 64
    naf_enc_blocks: Tuple[int, ...] = (2, 2, 4, 6)
    naf_middle_blocks: int = 6
    naf_dec_blocks: Tuple[int, ...] = (2, 2, 2, 2)

    # 2.5D multi-slice input slab depth (1 = standard 2D; odd > 1 e.g. 5 = 2.5D adjacent slices -> center)
    in_slices: int = 1

    # WDSR hyperparameters
    wdsr_blocks: int = 16
    wdsr_channels: int = 32

    # Optional joint architecture variant: "dual_head" (default) or "explicit"
    joint_mode: str = "dual_head"

    # Pretrained weights directory (optional)
    pretrain_weight_dir: Optional[str] = None


@dataclass
class LossConfig:
    """Composite loss weights for image, MDF feature loss, and label supervision."""

    # Image losses (proven single-patient champion: Kornia L1-MS-SSIM + 0.5 Sobel + 0.5 FFT)
    lambda_l1: float = 0.0
    lambda_l2: float = 0.0
    lambda_sobel: float = 0.5
    lambda_ngf: float = 0.0
    alpha_ngf: float = 0.015  # Calibrated for [0, 1] normalized medical images
    ngf_variant: str = "standard"  # "standard" or "leclerc"
    lambda_mssim: float = 0.0
    lambda_ssim: float = 0.0
    ssim_window_size: int = 11
    lambda_l1_mssim: float = 1.0
    l1_mssim_alpha: float = 0.84  # Zhao et al. 2017 MS-SSIM vs Gaussian-L1 weight
    lambda_fft: float = 0.5

    # Differentiable forward-physics cycle consistency & Dual-Domain real through-plane SelfSR
    lambda_ax_cons: float = 0.0  # ||A(G(y_ax)) - y_ax||_1 on paired axial batches
    lambda_tp_cons: float = 0.0  # ||A(G(y_tp)) - y_tp||_1 on real sagittal/coronal patches
    lambda_tp_s2: float = 0.0    # Directional 1D-Z S2 sharpness CDF matching vs HR axial
    tp_batch_ratio: float = 0.5  # Fraction of batch_size for real through-plane patches

    # SinGAN MDF perceptual/feature loss (+ optional unpaired critic realism term)
    lambda_mdf: float = 0.0
    lambda_mdf_adv: float = 0.0
    mdf_adv_scales: Optional[Tuple[int, int]] = None  # e.g. (0, 6) for positive-margin scales 0..5
    mdf_weight_path: Optional[str] = None
    mdf_on: str = "sr"  # "sr" or "both"
    mdf_distance: str = "rmse"  # "rmse" (linear scaling, default), "l1", or "l2"
    mdf_start_scale: int = 0  # 0 = all scales; negative (e.g. -4) = finest 4 scales only
    mdf_is_ascending: bool = True
    mdf_reweight: bool = False
    mdf_reweight_center: float = 0.5  # Normalized scale position in [0, 1]
    mdf_reweight_sharpness: float = 1.0
    mdf_layers: Tuple[str, ...] = ("head", "body", "tail")

    # Label losses (active when label volume is provided)
    lambda_img: float = 10.0
    lambda_lbl: float = 1.0
    lambda_ce: float = 1.0
    lambda_dice: float = 0.5
    lambda_focal: float = 0.0
    focal_gamma: float = 2.0
    use_class_weights: bool = True


@dataclass
class SinGANConfig:
    """Multi-slice SinGAN / Task-Specific MDF pyramid training configuration."""

    enabled: bool = False
    # Task-specific mode (Mustafa et al., WACV 2022):
    # "sisr"     = exact gfxdisp/mdf SISR (z^k=0, alpha=100, upscaled prev -> G_k)
    # "smore_sr" = SMORE-specific MDF (z^k=0, alpha=100, 1D PSF-blur + aliasing distortion)
    # "singan"   = unconditional random-noise multi-slice SinGAN
    mode: str = "sisr"
    # If True and n_iters >= 2, defer training until after Iter 1 so it learns from THINNED axial slices!
    train_on_iter1: bool = False
    # External high-resolution support volume(s) (NIfTI paths)
    support_fpaths: List[str] = field(default_factory=list)
    # Include target volume's HR in-plane slices alongside support volumes
    include_target: bool = True
    # Number of HR slices sampled per volume
    n_slices: int = 4
    # Explicit slice indices (if set, overrides automatic selection)
    slice_indices: Optional[List[int]] = None
    # Slice selection strategy: "gradient" (top-K gradient energy) or "uniform"
    slice_selection: str = "gradient"
    # Resample support volume(s) in-plane to match target HR physical spacing (mm)
    match_target_spacing: bool = True

    # Pyramid parameters
    scale_factor: float = 0.75
    min_size: int = 25
    max_size: int = 192

    # Network architecture (matches SinGAN / gfxdisp WDiscriminator & Generator)
    nfc: int = 32
    min_nfc: int = 32
    ker_size: int = 3
    num_layer: int = 5
    padd_size: int = 0

    # Optimization parameters
    niter: int = 1000
    batch_size: int = 4
    lr_g: float = 5e-4
    lr_d: float = 5e-4
    beta1: float = 0.5
    gamma: float = 0.1
    g_steps: int = 3
    d_steps: int = 3
    lambda_grad: float = 0.1
    alpha_rec: float = 100.0
    noise_amp_init: float = 0.1
    seed: int = 0


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    n_patches: int = 64000
    n_subsequent_patches: Optional[int] = None  # Defaults to 0.75 * n_patches (48k for fast, 96k for quality)
    batch_size: int = 32
    patch_size: int = 64
    n_aug_rots: int = 4  # Multi-angle in-plane rotations in [0, 90] during training
    learning_rate: float = 4e-4
    weight_decay: float = 0.0
    scheduler: str = "onecycle"  # "onecycle", "cosine", "none"
    # How Stage 2 (SR) inputs are formed in 2-stage aa_sr mode:
    # "cascade" (pass alias through frozen AA -> matches test time!), "mixed" (70% blur / 30% alias), "blur", "alias"
    sr_input_mode: str = "cascade"
    use_amp: bool = True
    patch_sampling: str = "gradient"  # "gradient" or "uniform"
    bg_tolerance: float = 0.1
    augment: bool = True
    num_workers: int = 4
    seed: int = 0
    n_iters: int = 3  # iSMORE iterations (3 closes the thick-slice gap on single-patient scans)
    # Hybrid Thin-Slice Support-Volume Training (Phase 1 on support volumes -> optional Phase 2 scan adaptation)
    support_fpaths: List[str] = field(default_factory=list)
    support_match_spacing: bool = True
    support_all_planes: bool = True  # For isotropic support volumes, sample axial + sagittal + coronal
    finetune_patches: int = 0  # >0 enables Phase 2 scan-specific adaptation on the target volume
    finetune_lr: float = 5e-5
    log_interval: int = 100
    save_intermediate: bool = False


@dataclass
class InferenceConfig:
    """Test-time inference and FBA settings."""

    n_rots: int = 4  # 2 = [0, 90] exact rot90; 4 = [0, 30, 60, 90] multi-angle FBA
    batch_size: int = 4
    use_amp: bool = True
    img_fba_p: str = "0"  # "0" (mean), "inf", or integer p
    lbl_fba_p: str = "0"  # "0" (mean of soft probabilities) or integer p
    soft_label_propagation: bool = True  # Keep softmax probs through AA->SR->FBA
    save_per_angle: bool = False
    suffix: str = "_nextrt_smore"
