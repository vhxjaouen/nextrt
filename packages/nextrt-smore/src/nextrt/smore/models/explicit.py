"""Explicit cycle-consistent multi-network model (ported from label_smore)."""

from typing import Tuple

import torch
import torch.nn as nn

from .edsr import EDSR


class ExplicitModel(nn.Module):
    """Explicit decomposition of joint image+label SR into 4 sub-networks:
    - phi_inv: X_LR -> X_HR
    - f:       X_HR -> Y_HR
    - g:       X_LR -> Y_LR
    - psi_inv: Y_LR -> Y_HR
    """

    def __init__(
        self,
        n_img_channels: int = 1,
        n_lbl_classes: int = 2,
        kernel_size: int = 3,
        n_resblocks: int = 8,
        filters: int = 128,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        self.phi_inv = EDSR(
            n_channels=n_img_channels,
            kernel_size=kernel_size,
            n_resblocks=n_resblocks,
            filters=filters,
            padding_mode=padding_mode,
        )
        self.f = nn.Sequential(
            nn.Conv2d(n_img_channels, filters, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            EDSR(
                n_channels=filters,
                kernel_size=kernel_size,
                n_resblocks=max(2, n_resblocks // 2),
                filters=filters,
                padding_mode=padding_mode,
            ),
            nn.Conv2d(filters, n_lbl_classes, 1),
        )
        self.psi_inv = nn.Sequential(
            nn.Conv2d(n_lbl_classes, filters, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            EDSR(
                n_channels=filters,
                kernel_size=kernel_size,
                n_resblocks=max(2, n_resblocks // 2),
                filters=filters,
                padding_mode=padding_mode,
            ),
            nn.Conv2d(filters, n_lbl_classes, 1),
        )

    def forward(self, img_lr: torch.Tensor, lbl_lr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        img_hr_hat = self.phi_inv(img_lr)
        # Fuse image-derived and label-derived HR predictions
        lbl_from_img = self.f(img_hr_hat)
        lbl_from_lbl = self.psi_inv(lbl_lr)
        return img_hr_hat, 0.5 * (lbl_from_img + lbl_from_lbl)
