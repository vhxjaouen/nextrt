"""Segmentation losses for joint image+label super-resolution."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GDiceLossV2(nn.Module):
    """Generalized Dice Loss operating on multi-class logits `(B, C, H, W)`."""

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        num_classes = probs.shape[1]

        if targets.ndim == logits.ndim - 1:
            onehot = F.one_hot(targets.long(), num_classes=num_classes)
            onehot = onehot.permute(0, 3, 1, 2).float()
        else:
            onehot = targets.float()

        p_flat = probs.transpose(0, 1).contiguous().view(num_classes, -1)
        t_flat = onehot.transpose(0, 1).contiguous().view(num_classes, -1)

        t_sum = t_flat.sum(dim=-1)
        # Zero weight for absent classes in current batch to prevent division spikes
        class_w = torch.where(t_sum > 0, 1.0 / (t_sum * t_sum).clamp(min=self.smooth), torch.zeros_like(t_sum))

        intersect = ((p_flat * t_flat).sum(dim=-1) * class_w).sum()
        denom = ((p_flat + t_flat).sum(dim=-1) * class_w).sum()
        return 1.0 - (2.0 * intersect + self.smooth) / (denom + self.smooth)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss on logits `(B, C, H, W)` and integer targets `(B, H, W)`."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        ce = F.cross_entropy(logits_f, targets.long(), weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits_f, targets.long(), reduction="none"))
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()
