"""Export a trained generator to ONNX (dynamic batch/height/width)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import torch

from nextrt.cbct.config import Config
from nextrt.cbct.models.registry import build_generator
from nextrt.cbct.utils import load_checkpoint


def _ema_merged(shadow: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (shadow or {}).items():
        if k in out:
            out[k] = v.to(out[k].dtype)
    return out


def load_generator(cfg: Config, ckpt_path: str, use_ema: bool = True):
    """Rebuild the generator from a checkpoint (EMA weights when present)."""
    ck = load_checkpoint(ckpt_path)
    gen = build_generator(cfg)
    sd = ck["gen"]
    ema_state = None
    if use_ema and ck.get("ema"):
        ema_state = (ck["ema"]["shadow"] if isinstance(ck["ema"], dict)
                     and "shadow" in ck["ema"] else ck["ema"])
        if ema_state:
            sd = _ema_merged(ema_state, sd)
    missing, unexpected = gen.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if not (ema_state and k in ema_state)]
    if real_missing or unexpected:
        print(f"[export] WARNING missing={len(real_missing)} "
              f"unexpected={len(unexpected)} e.g. {(real_missing or unexpected)[:4]}")
    gen.eval()
    return gen


def export_onnx(cfg: Config, ckpt_path: str, out_path: str, use_ema: bool = True,
                opset: int = 17, shape=(1, 1, 256, 256)) -> str:
    gen = load_generator(cfg, ckpt_path, use_ema=use_ema)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    dummy = torch.randn(*shape)
    torch.onnx.export(
        gen, dummy, out_path, input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "N", 2: "H", 3: "W"},
                      "output": {0: "N", 2: "H", 3: "W"}},
        opset_version=opset, dynamo=False)

    # Keep the artifact single-file: inline any external tensor data.
    try:
        import onnx

        m = onnx.load(out_path)
        for init in m.graph.initializer:
            init.ClearField("data_location")
        onnx.save_model(m, out_path)
        for suffix in (".data", "_output_0"):
            p = out_path + suffix if suffix == ".data" else out_path.replace(".onnx", suffix)
            if os.path.exists(p):
                os.remove(p)
    except ImportError:
        pass

    size = os.path.getsize(out_path) / 1e6
    print(f"[export] {out_path} ({size:.1f} MB)")
    return out_path


def write_spec(cfg: Config, out_path: str, model_id: str, name: str,
               hu_clip: Optional[list] = None) -> str:
    """Emit a minimal, self-describing model card next to the ONNX."""
    from nextrt.core.spec import write_onnx_i2i_spec

    lo, hi = (hu_clip or list(cfg.data.hu_clip))
    return write_onnx_i2i_spec(
        out_path=out_path,
        model_id=model_id,
        name=name,
        onnx_filename=os.path.basename(out_path).replace(".json", ".onnx"),
        hu_clip=(lo, hi),
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        patch_size=(cfg.train.patch, cfg.train.patch),
        plane="axial",
        dim=2,
        training_meta={
            "experiment": cfg.train.experiment,
            "hu_clip": [lo, hi],
            "loss": {
                "gan": cfg.loss.lambda_gan,
                "ngf": cfg.loss.lambda_ngf,
                "alpha_ngf": cfg.loss.alpha_ngf,
                "l1_msssim": cfg.loss.lambda_l1_msssim,
            },
        },
    )
