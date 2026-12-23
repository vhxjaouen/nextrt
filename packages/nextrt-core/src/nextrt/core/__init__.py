"""NextRT Core: shared utilities, unified CLI router, and LaTIM-SNAP model card schema."""

__version__ = "0.1.0"

from .spec import write_onnx_i2i_spec, write_smore_spec

__all__ = [
    "__version__",
    "write_onnx_i2i_spec",
    "write_smore_spec",
]
