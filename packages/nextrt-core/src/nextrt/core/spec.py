"""Canonical LaTIM-SNAP model card JSON writers for NextRT packages.

Produces self-describing JSON specs consumed by `latimsnap_i2i` (the FastAPI deep
learning server powering the LaTIM-SNAP GUI):
  - `write_onnx_i2i_spec`: same-grid ONNX models (e.g. `nextrt-cbct` CBCT -> CT).
  - `write_smore_spec`: geometry-changing isotropic SR models (`nextrt-smore`).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence


def write_onnx_i2i_spec(
    out_path: str,
    model_id: str,
    name: str,
    onnx_filename: str,
    hu_clip: Sequence[float] = (-1000.0, 3000.0),
    in_channels: int = 1,
    out_channels: int = 1,
    patch_size: Sequence[int] = (256, 256),
    plane: str = "axial",
    dim: int = 2,
    training_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Write a same-grid ONNX model card JSON compatible with `latimsnap_i2i`."""
    lo, hi = float(hu_clip[0]), float(hu_clip[1])
    spec: Dict[str, Any] = {
        "schema_version": "nextrt.spec/v1",
        "suite": "nextrt-cbct",
        "id": model_id,
        "name": name or model_id,
        "framework": "onnx",
        "model": {"onnx_path": os.path.basename(onnx_filename)},
        "input_channels": int(in_channels),
        "output_channels": int(out_channels),
        "preprocessing": {"type": "minmax", "min": lo, "max": hi, "to": [-1, 1]},
        "postprocessing": {"type": "denorm_minmax", "min": lo, "max": hi},
        "spatial": {
            "mode": "slice",
            "dim": int(dim),
            "patch_size": [int(patch_size[0]), int(patch_size[1])],
            "plane": plane,
            "padding": "replicate",
            "ensemble_planes": [plane],
            "ensemble": "none",
            "changes_geometry": False,
        },
        "output_dtype": "float32",
    }
    if training_meta:
        spec["training"] = training_meta

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    return out_path


def write_smore_spec(
    out_path: str,
    model_id: str,
    name: str,
    weight_dir_rel: str,
    backbone: str = "nafnet",
    pipeline: str = "aa_sr",
    in_slices: int = 1,
    n_lbl_classes: Optional[int] = None,
    trained_slice_separation: Optional[float] = None,
    dc_iters: int = 5,
    psf_mode: str = "gaussian",
    n_rots: int = 4,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    clamp_floor: Optional[float] = 0.0,
    mode: str = "infer",
    description: str = "",
) -> str:
    """Write a `nextrt-smore` model card JSON for zero-retraining or self-training SR in LaTIM-SNAP.

    Unlike same-grid ONNX I2I models, SMORE outputs an isotropic volume with updated
    spacing and origin-corrected affine (`changes_geometry: True`).
    """
    spec: Dict[str, Any] = {
        "schema_version": "nextrt.spec/v1",
        "suite": "nextrt-smore",
        "id": model_id,
        "name": name or model_id,
        "description": description or f"NextRT-SMORE ({backbone}/{pipeline}) through-plane super-resolution",
        "framework": "nextrt_smore",
        "mode": mode,  # "infer" (pretrained ~5s) or "self_train" (patient-specific ~5m)
        "model": {
            "weight_dir": weight_dir_rel,
            "backbone": backbone,
            "pipeline": pipeline,
            "in_slices": int(in_slices),
            "joint_label": n_lbl_classes is not None,
            "n_lbl_classes": int(n_lbl_classes) if n_lbl_classes is not None else None,
        },
        "input_channels": 1,
        "output_channels": 1,
        "preprocessing": {
            "type": "minmax_01",
            "clip_min": clip_min,
            "clip_max": clip_max,
        },
        "postprocessing": {
            "type": "inv_minmax_01",
            "clamp_floor": clamp_floor,
            "dc_iters": int(dc_iters),
            "psf_mode": psf_mode,
        },
        "spatial": {
            "mode": "through_plane_sr",
            "dim": 2,
            "n_rots": int(n_rots),
            "changes_geometry": True,
            "trained_slice_separation": trained_slice_separation,
        },
        "output_dtype": "float32",
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    return out_path
