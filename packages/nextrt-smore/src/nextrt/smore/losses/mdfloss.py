"""Multi-scale Discriminator Feature (MDF) Loss based on a cascade of SinGAN discriminators.

Key fixes over SMORE_LaTIM's `MDFLoss`:
1. Automatic `[0, 1] -> [-1, 1]` normalization contract matching SinGAN training.
2. All discriminators are strictly frozen (`requires_grad=False`, `.eval()`) and moved to `device`.
3. Executes in `float32` safely under AMP autocast.
4. Fixes the sigmoid reweighting formula to weight by `scale` index (not layer index `idx`).
5. Cleanly supports both new portable `nextrt_smore_mdf_v1` checkpoints and legacy `Ds.pth` files.
"""

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..singan.models import WDiscriminator
from ..singan.trainer import load_discriminators


class MDFLoss(nn.Module):
    """Feature loss using intermediate activations of a cascade of SinGAN discriminators."""

    def __init__(
        self,
        discriminators_or_path: Union[str, Path, List[WDiscriminator]],
        device: torch.device,
        distance: str = "rmse",
        start_scale: int = 0,
        adv_scales: Optional[Tuple[int, int]] = None,
        is_ascending: bool = True,
        reweight: bool = False,
        reweight_center: float = 0.5,
        reweight_sharpness: float = 1.0,
        layers: Sequence[str] = ("head", "body", "tail"),
        input_range: str = "0_1",
    ):
        super().__init__()
        self.distance = distance.lower()
        if self.distance not in ("rmse", "l1", "l2"):
            raise ValueError(f"Unsupported MDF distance '{distance}'. Choose from: rmse, l1, l2.")
        self.start_scale = int(start_scale)
        self.adv_scales = adv_scales
        self.is_ascending = is_ascending
        self.reweight = reweight
        self.reweight_center = float(reweight_center)
        self.reweight_sharpness = float(reweight_sharpness)
        self.layers = tuple(layers)
        self.input_range = input_range

        if isinstance(discriminators_or_path, (str, Path)):
            discs = load_discriminators(discriminators_or_path, device=device)
        else:
            discs = list(discriminators_or_path)
            for d in discs:
                d.to(device).eval()
                for p in d.parameters():
                    p.requires_grad_(False)

        if self.start_scale < 0:
            discs = discs[max(0, len(discs) + self.start_scale) :]
        elif self.start_scale > 0:
            discs = discs[min(self.start_scale, len(discs) - 1) :]

        self.Ds = nn.ModuleList(discs)
        self.num_discs = len(self.Ds)

    def _to_singan_range(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_range == "0_1":
            return (x.float() * 2.0) - 1.0
        return x.float()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.num_discs == 0:
            return torch.tensor(0.0, device=y_pred.device, dtype=torch.float32)

        # Compute in float32 for numerical stability through frozen BatchNorm & L2 distances
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            x = self._to_singan_range(y_pred)
            y = self._to_singan_range(y_true)

            min_hw = min(x.shape[2], x.shape[3])
            total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
            active_scales = 0

            for scale_idx in range(self.num_discs):
                scale = scale_idx if self.is_ascending else (self.num_discs - 1 - scale_idx)
                D = self.Ds[scale]
                if min_hw < D.min_spatial_size:
                    continue

                pxs = D(x, return_features=True, layers=self.layers)
                with torch.no_grad():
                    pys = D(y, return_features=True, layers=self.layers)

                scale_loss = torch.zeros((), device=x.device, dtype=torch.float32)
                for px, py in zip(pxs, pys):
                    if self.distance == "rmse":
                        # Linear-scaling perceptual distance: never collapses quadratically vs L1/Sobel
                        layer_d = torch.sqrt(torch.mean((px - py) ** 2) + 1e-12) - 1e-6
                    elif self.distance == "l1":
                        layer_d = torch.mean(torch.abs(px - py))
                    else:
                        layer_d = torch.mean((px - py) ** 2)
                    scale_loss = scale_loss + layer_d

                if self.reweight:
                    # Fixed scale-indexed sigmoid weighting (coarse -> fine)
                    w = 1.0 / (
                        1.0
                        + math.exp(
                            -self.reweight_sharpness
                            * (scale_idx - self.reweight_center * self.num_discs)
                        )
                    )
                    scale_loss = scale_loss * w

                total_loss = total_loss + scale_loss
                active_scales += 1

            if active_scales > 0:
                total_loss = total_loss / float(active_scales)
            return total_loss

    def critic_realism_loss(self, y_pred: torch.Tensor) -> torch.Tensor:
        """Unpaired WGAN critic realism loss `-mean(D_s(y_pred))` across active scales.

        Encourages predicted HR patches to lie on the sharp HR manifold learned by SinGAN,
        breaking the paired pixel-loss regression-to-the-mean blur ceiling.
        """
        if self.num_discs == 0:
            return torch.tensor(0.0, device=y_pred.device, dtype=torch.float32)

        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            x = self._to_singan_range(y_pred)
            min_hw = min(x.shape[2], x.shape[3])
            if self.adv_scales is not None:
                lo, hi = max(0, int(self.adv_scales[0])), min(self.num_discs, int(self.adv_scales[1]))
                target_ds = list(self.Ds)[lo:hi]
            else:
                target_ds = list(self.Ds)
            total = torch.zeros((), device=x.device, dtype=torch.float32)
            active = 0
            for D in target_ds:
                if min_hw < D.min_spatial_size:
                    continue
                total = total - D(x, return_features=False).mean()
                active += 1
            if active > 0:
                total = total / float(active)
            return total
