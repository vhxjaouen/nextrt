"""Typed, YAML-driven configuration.

No absolute path is ever hardcoded in the library: every path is either
relative to ``DataCfg.root`` / ``TrainCfg.out_dir`` or given explicitly by the
caller.  A run is fully described by one YAML file, which is snapshotted into
the run directory so that every result is reproducible.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Dict, List, Tuple, get_args, get_origin, get_type_hints


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

@dataclass
class DataCfg:
    """Where the raw SynthRAD2025 data lives and how it is turned into a cache."""

    # Root holding ``{AB,TH,HN}/<subject>/`` folders.
    root: str = ""
    src_fname: str = "cbct.nii.gz"
    tgt_fname: str = "ct_pTVreg_v2.nii.gz"      # registered CT == the target
    mask_fname: str = "mask.nii.gz"
    anatomies: Tuple[str, ...] = ("AB", "TH", "HN")

    # HU window used by the original work; mapping is clip(HU) -> [-1, 1].
    hu_clip: Tuple[float, float] = (-1000.0, 3000.0)

    seed: int = 29100
    n_val_per_anatomy: int = 10
    n_test_per_anatomy: int = 10
    # Frozen subject list used for the headline number (the exact volumes the
    # VJ016 reference was scored on). They must sit in the val split; the run
    # then logs both the full-val mean and this subset's mean, so a larger
    # validation set never breaks comparability with the old benchmark.
    benchmark_subjects: Tuple[str, ...] = (
        "AB_2ABB011", "AB_2ABB037",
        "TH_2THB019", "TH_2THC095",
        "HN_2HNB060", "HN_2HNB106",
    )
    # Cap the dataset (0 = use everything). Useful for smoke runs.
    max_subjects_per_anatomy: int = 0
    # Minimum body-mask fraction for a 2D slice to be trainable.
    min_body_frac: float = 0.01
    # Random flip probability during training (0.0 matches VJ016 notebook).
    flip_prob: float = 0.0
    # Cache directory, relative to ``root`` when not absolute.
    cache_dir: str = "nextrt_cache"


@dataclass
class ModelCfg:
    name: str = "rrdb2d"
    in_channels: int = 1
    out_channels: int = 1
    feature_channels: int = 64
    num_rrdb: int = 9
    num_dense_layers: int = 2
    growth_rate: int = 32
    num_rdb: int = 3
    residual_scale: float = 0.2
    # Recompute each RRDB in backward: big VRAM saving, ~30% slower.
    checkpoint_blocks: bool = False
    # LSKA + SE placement ("none" | "stem" | "blocks" | "hybrid" | "stem_v2" | "hybrid_v2").
    lska_mode: str = "none"
    use_se: bool = False
    # NAFNet-LSKA multi-scale U-Net block counts per scale:
    enc_blk_nums: Tuple[int, ...] = (2, 2, 4, 4)
    middle_blk_num: int = 4
    dec_blk_nums: Tuple[int, ...] = (2, 2, 2, 2)
    # 3D (rrdb3d / nafnet3d): anisotropic kernels / factorized (2+1)D blocks.
    block: str = "p3d"
    kernel: Tuple[int, int, int] = (3, 3, 1)
    depth_kernel: int = 3
    patch_z: int = 16
    # Whether nafnet3d downsamples Z in deeper scales (False keeps full Z resolution!).
    z_downsample: bool = True


@dataclass
class DiscCfg:
    num_d: int = 2
    num_filters: int = 64
    num_layers: int = 3
    gan_mode: str = "bce"


@dataclass
class LossCfg:
    lambda_gan: float = 1.0
    lambda_ngf: float = 100.0
    alpha_ngf: float = 0.25
    # NGF against the TARGET CT (`real`) instead of the streaky CBCT (`src`).
    lambda_ngf_target: float = 0.0
    alpha_ngf_target: float = 0.01
    lambda_gf: float = 0.0
    lambda_sobel: float = 0.0
    lambda_l1: float = 0.0
    lambda_l1_msssim: float = 100.0   # kornia-equivalent (≈ L1 at defaults)
    lambda_ms_ssim: float = 0.0       # canonical Wang MS-SSIM in [0,1] (pure)
    lambda_identity: float = 0.0
    # Perceptual loss on CT-domain autoencoder features (enc(fake) vs enc(real)).
    lambda_perceptual: float = 0.0
    # Path to a trained CTAutoEncoder checkpoint (see `nextrt train-ae`).
    perceptual_ae: str = ""
    # 3D through-plane Z-gradient continuity loss (penalizes slice-to-slice flicker).
    lambda_z_grad: float = 0.0
    # 1x1 pixel-exact Charbonnier L1 on full [-1000, 3000] HU (un-blurred vs 33x33 Gaussian L1).
    lambda_charb: float = 0.0
    # Multi-window Soft-Tissue L1 + Sobel (clamps to soft_window_hu, giving 8x
    # gradient resolution on internal organs [-200, 300] HU).
    lambda_soft_l1: float = 0.0
    lambda_soft_sobel: float = 0.0
    soft_window_hu: Tuple[float, float] = (-200.0, 300.0)
    # Triplet (CBCT, CT_orig, CT_pTV) Registration-Gain Confidence + Un-interpolated
    # CT_orig Sharpness Restoration.
    use_triplet_loss: bool = False
    triplet_min_weight: float = 0.2
    triplet_edge_boost_max: float = 1.25


@dataclass
class AECfg:
    """Configuration for the CT-domain autoencoder (perceptual loss source)."""
    base: int = 32
    depth: int = 3
    epochs: int = 60
    lr: float = 2e-4
    # cosine decay to min_lr_ratio*base over epochs (fixed 2e-4 with no decay
    # made the recon loss oscillate and rise at the end -- 0.47 best vs 1.03
    # final on the first 5090 run).
    lr_schedule: str = "cosine"
    min_lr_ratio: float = 0.01
    batch_size: int = 8
    patch: int = 128
    lambda_l1: float = 1.0
    lambda_msssim: float = 1.0
    # High NGF + Sobel against the source CT so the AE preserves sharp edges & NGF!
    lambda_ngf: float = 0.0
    alpha_ngf: float = 0.01
    lambda_sobel: float = 0.0
    # Where train-ae saves state_dict by default.
    out_path: str = ""
    # Optional warm-start checkpoint for the AE.
    init_from: str = ""
    # Amp is deliberately OFF for the AE: bf16 autocast was corrupting the
    # gradient of the deep RRDB backbone (recon loss stuck ~1.0-1.5, val MAE-HU
    # 335 -> 1149 worsening). In fp32 the same training reaches recon 0.0022 and
    # val MAE-HU 4.1 (PSNR 50.5 dB) - a proper CT autoencoder. The AE is small
    # and fast; precision >> speed here.
    amp: bool = False
    amp_dtype: str = "bfloat16"
    channels_last: bool = True
    # Held-out (val) reconstruction evaluation: every N epochs, score the AE on
    # real CT slices it never trained on and report recon MAE/PSNR in HU.
    val_every: int = 5
    val_slices: int = 8
    max_steps_per_epoch: int = 0
    # HU window used to report recon metrics.
    hu_range: Tuple[float, float] = (-1000.0, 3000.0)


@dataclass
class TrainCfg:
    experiment: str = "rrdb2d_abthhn"
    out_dir: str = "runs"

    patch: int = 256
    batch_size: int = 8
    num_workers: int = 8
    epochs: int = 100
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    # PyTorch default (0.9, 0.999) matches the VJ016 notebook optimizer.
    betas: Tuple[float, float] = (0.9, 0.999)

    # First N epochs train an autoencoder to stabilise GAN+NGF.
    # warmup_mode: "ct_ae" (input=tgt, target=tgt — autoencode CT domain) or
    #              "cbct_ae" (input=src, target=src).
    warmup_epochs: int = 0
    warmup_mode: str = "ct_ae"
    warmup_lambda_l1: float = 100.0
    # Optional path to a pre-trained CT autoencoder checkpoint (from `train-ae`)
    # to initialize the generator weights at epoch 0 (loads with strict=False so
    # zero-init LSKA gates are preserved).
    init_from_ae: str = ""

    # fp32 by default: bf16 autocast corrupts small residual updates in the
    # 54-conv norm-free RRDB stack (proven in train_ae: 335 HU bf16 vs 1.5 HU fp32).
    amp: bool = False
    amp_dtype: str = "bfloat16"
    channels_last: bool = True
    # torch.compile the generator (+ discriminator). Big win on Blackwell
    # (sm_120 / RTX 5090) with bf16 + channels_last. Skips gracefully if
    # torch.compile is unavailable (older torch / no GPU supports it).
    compile: bool = False
    compile_fullgraph: bool = False
    compile_dynamic: bool = False
    compile_mode: str = "default"    # default | reduce-overhead | max-autotune
    ema_decay: float = 0.999
    grad_clip: float = 0.0
    grad_accum_steps: int = 1
    lr_schedule: str = "constant"      # constant | cosine
    min_lr_ratio: float = 0.1

    val_every: int = 1
    val_subjects_per_anatomy: int = 3
    # 0 = full epoch; small values make smoke runs fast.
    max_steps_per_epoch: int = 0
    log_every: int = 50
    save_every: int = 5
    resume: str = ""


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    disc: DiscCfg = field(default_factory=DiscCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    ae: AECfg = field(default_factory=AECfg)

    # -- (de)serialisation ---------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Config":
        return _build(Config, raw or {})

    @staticmethod
    def from_yaml(path: str) -> "Config":
        import yaml

        with open(path, "r") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = Config.from_dict(raw)
        cfg._source_yaml = os.path.abspath(path)
        return cfg

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_yaml(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(self.to_yaml())

    # -- resolved paths ------------------------------------------------------

    @property
    def cache_root(self) -> str:
        c = self.data.cache_dir
        return c if os.path.isabs(c) else os.path.join(self.data.root, c)

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.cache_root, "manifest.json")

    @property
    def index_path(self) -> str:
        return os.path.join(self.cache_root, "index.json")


# ---------------------------------------------------------------------------
# Small generic dataclass builder (keeps YAML <-> dataclass boilerplate away)
# ---------------------------------------------------------------------------

def _build(cls: type, raw: Dict[str, Any]) -> Any:
    kwargs: Dict[str, Any] = {}
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    for key, value in (raw or {}).items():
        if key not in names:
            raise KeyError(
                f"unknown config key '{key}' for {cls.__name__} "
                f"(allowed: {sorted(names)})")
        kwargs[key] = _coerce(hints[key], value)
    return cls(**kwargs)


def _coerce(hint: Any, value: Any) -> Any:
    origin = get_origin(hint)
    if origin is not None:
        args = get_args(hint)
        if origin in (list, List):
            return [_coerce(args[0], v) for v in value]
        if origin in (tuple, Tuple):
            if args and args[-1] is Ellipsis:
                return tuple(_coerce(args[0], v) for v in value)
            return tuple(_coerce(a, v) for a, v in zip(args, value))
        return value
    if is_dataclass(hint) and isinstance(value, dict):
        return _build(hint, value)
    if hint in (int, float, str, bool) and value is not None:
        return hint(value)
    return value
