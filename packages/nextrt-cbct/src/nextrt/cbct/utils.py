"""Small shared helpers: seeding, EMA, checkpoints, JSONL logging."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Any, Dict, Optional

import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np_seed = seed % (2 ** 32)
    try:
        import numpy as np
        np.random.seed(np_seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[name]


class EMA:
    """Exponential moving average of a module's (floating-point) parameters.

    EMA is what the notebooks lacked; it usually buys 0.3-1 dB and makes the
    exported generator noticeably less speckled.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(),
                                                     alpha=1.0 - self.decay)

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        for k, v in state.get("shadow", {}).items():
            if k in self.shadow:
                self.shadow[k] = v.clone().float()


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


class RunLog:
    """Appends one JSON object per line; human-readable and script-friendly."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._t0 = time.time()

    def write(self, **record: Any) -> None:
        record.setdefault("t", round(time.time() - self._t0, 1))
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record) + "\n")


def git_sha(path: str = "") -> str:
    import subprocess

    try:
        out = subprocess.run(["git", "-C", path or os.path.dirname(__file__), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"
