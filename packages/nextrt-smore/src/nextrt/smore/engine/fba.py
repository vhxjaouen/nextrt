"""Fourier Burst Accumulation (FBA) for multi-orientation image and soft-label fusion."""

from typing import Sequence, Union

import numpy as np


def fba(imgs: Sequence[np.ndarray], p: Union[int, float, str] = "0") -> np.ndarray:
    """Combine multi-orientation 3D predictions using Fourier Burst Accumulation.

    Args:
        imgs: Sequence of 3D float32 arrays of identical shape.
        p: Exponent weight (`0` = arithmetic mean, `'inf'`/`'infinity'` = max-magnitude
           Fourier coefficient selection, positive float/int = weighted power average).
    """
    if len(imgs) == 0:
        raise ValueError("fba() requires at least one volume.")
    if len(imgs) == 1:
        return np.asarray(imgs[0], dtype=np.float32)

    p_str = str(p).lower().strip()
    if p_str in ("0", "0.0"):
        return np.mean(np.stack(imgs, axis=0), axis=0).astype(np.float32)

    vs_hat = np.stack([np.fft.rfftn(img.astype(np.float32)) for img in imgs], axis=0)

    if p_str in ("inf", "infinity"):
        # True p -> infinity FBA: pick the complex Fourier coefficient with largest magnitude
        mags = np.abs(vs_hat)
        best_idx = np.argmax(mags, axis=0, keepdims=True)
        out_hat = np.take_along_axis(vs_hat, best_idx, axis=0)[0]
    else:
        p_val = float(p_str)
        mags_p = np.abs(vs_hat) ** p_val
        denom = np.sum(mags_p, axis=0, keepdims=True)
        weights = np.where(denom > 1e-12, mags_p / np.maximum(denom, 1e-12), 1.0 / len(imgs))
        out_hat = np.sum(weights * vs_hat, axis=0)

    return np.fft.irfftn(
        out_hat, s=imgs[0].shape, axes=tuple(range(imgs[0].ndim))
    ).astype(np.float32)
