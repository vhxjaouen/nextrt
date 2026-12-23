"""Load a published ONNX generator (e.g. VJ016 ``cbct2ct.onnx``) into PyTorch.

The ONNX files shipped with LaTIM-SNAP were exported from the very same
``RRDBGenerator`` this package implements, and every initializer name matches the
module's ``state_dict`` key. That means a published checkpoint can be evaluated
on the GPU through the ordinary ``predict_volume_2d`` path instead of ONNX
Runtime, which on CPU took ~334 s per 3D volume.

Usage::

    gen = load_generator_from_onnx(cfg, "cbct2ct.onnx").cuda().eval()
"""

from __future__ import annotations

from typing import Tuple

import torch


def load_generator_from_onnx(cfg, path: str, strict: bool = True
                             ) -> torch.nn.Module:
    """Build ``cfg.model`` and fill it with the weights stored in ``path``."""
    import onnx

    from nextrt.cbct.models.registry import build_generator

    gen = build_generator(cfg)
    model = onnx.load(path)
    sd = gen.state_dict()

    found = {}
    for init in model.graph.initializer:
        if init.name in sd:
            found[init.name] = torch.from_numpy(
                onnx.numpy_helper.to_array(init).copy())
    missing = [k for k in sd if k not in found]
    unexpected = [t.name for t in model.graph.initializer if t.name not in sd]
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"{path}: cannot load exactly. missing={missing[:6]} "
            f"unexpected={unexpected[:6]}")
    gen.load_state_dict(found, strict=False)
    return gen


def assert_matches_onnx(cfg, path: str, size: int = 64,
                        seed: int = 0) -> Tuple[float, float]:
    """Sanity check: torch weights vs ONNX Runtime on one random patch.

    Returns ``(max_abs_diff, onnx_output_std)``; the first should be ~1e-5 or
    less relative to the second.
    """
    import numpy as np
    import onnxruntime as ort

    gen = load_generator_from_onnx(cfg, path).eval()
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 1, size, size, generator=g)
    with torch.no_grad():
        y_t = gen(x)
    y_o = sess.run(None, {inp: x.numpy().astype(np.float32)})[0]
    d = float((y_t - torch.from_numpy(np.asarray(y_o))).abs().max())
    return d, float(torch.from_numpy(np.asarray(y_o)).std())
