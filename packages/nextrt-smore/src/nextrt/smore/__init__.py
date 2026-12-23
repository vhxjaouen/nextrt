"""NextRT-SMORE: Unified Self-Super-Resolution for Medical Imaging & Labels."""

__version__ = "0.1.0"

from .config import (
    InferenceConfig,
    LossConfig,
    ModelConfig,
    PhysicsConfig,
    SinGANConfig,
    TrainConfig,
)
from .engine.pipeline import run_inference, run_pipeline

__all__ = [
    "__version__",
    "PhysicsConfig",
    "ModelConfig",
    "LossConfig",
    "SinGANConfig",
    "TrainConfig",
    "InferenceConfig",
    "run_pipeline",
    "run_inference",
]
