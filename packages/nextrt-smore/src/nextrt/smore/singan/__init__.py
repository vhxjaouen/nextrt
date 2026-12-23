"""Multi-slice SinGAN pyramid trainer for MDF feature loss."""

from .models import ConvBlock, GeneratorConcatSkip2CleanAdd, WDiscriminator, weights_init
from .pyramid import build_reals_pyramid, compute_pyramid_scales
from .slice_selector import collect_training_planes, select_hr_slices
from .trainer import load_discriminators, save_singan_checkpoint, train_multislice_singan

__all__ = [
    "ConvBlock",
    "GeneratorConcatSkip2CleanAdd",
    "WDiscriminator",
    "weights_init",
    "build_reals_pyramid",
    "compute_pyramid_scales",
    "collect_training_planes",
    "select_hr_slices",
    "load_discriminators",
    "save_singan_checkpoint",
    "train_multislice_singan",
]
