"""Composite loss manager combining pixel, edge, NGF, MS-SSIM, MDF, and label losses."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import LossConfig
from .image_losses import (
    KorniaL1MSSIMLoss,
    KorniaSSIMLoss,
    fft_loss,
    l1_loss,
    l2_loss,
    ms_ssim_loss,
    ngf_loss,
    sobel_loss,
)
from .label_losses import FocalLoss, GDiceLossV2
from .mdfloss import MDFLoss


class CompositeLoss(nn.Module):
    """Unified loss engine for image-only or joint image+label SMORE training."""

    def __init__(
        self,
        cfg: LossConfig,
        device: torch.device,
        mode: str = "SR",
        mdf_loss_obj: Optional[MDFLoss] = None,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.mdf_loss_obj = mdf_loss_obj
        mdf_stage_ok = cfg.mdf_on == "both" or mode.upper() == "SR"
        self.use_mdf_here = (
            cfg.lambda_mdf > 0.0 and mdf_loss_obj is not None and mdf_stage_ok
        )
        self.use_mdf_adv_here = (
            cfg.lambda_mdf_adv > 0.0 and mdf_loss_obj is not None and mdf_stage_ok
        )

        self.kornia_ssim = (
            KorniaSSIMLoss(window_size=cfg.ssim_window_size).to(device)
            if cfg.lambda_ssim > 0.0
            else None
        )
        self.kornia_l1_mssim = (
            KorniaL1MSSIMLoss(alpha=cfg.l1_mssim_alpha).to(device)
            if cfg.lambda_l1_mssim > 0.0
            else None
        )

        cw = class_weights.to(device).float() if (class_weights is not None and cfg.use_class_weights) else None
        self.ce_loss = nn.CrossEntropyLoss(weight=cw)
        self.dice_loss = GDiceLossV2()
        self.focal_loss = FocalLoss(weight=cw, gamma=cfg.focal_gamma)

    def compute_image_loss(
        self, img_pred: torch.Tensor, img_true: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = torch.zeros((), device=img_pred.device, dtype=torch.float32)
        logs: Dict[str, float] = {}

        if self.cfg.lambda_l1 > 0:
            v = l1_loss(img_pred, img_true)
            total = total + self.cfg.lambda_l1 * v
            logs["l1"] = float(v.detach().item())

        if self.cfg.lambda_l2 > 0:
            v = l2_loss(img_pred, img_true)
            total = total + self.cfg.lambda_l2 * v
            logs["l2"] = float(v.detach().item())

        if self.cfg.lambda_sobel > 0:
            v = sobel_loss(img_pred, img_true)
            total = total + self.cfg.lambda_sobel * v
            logs["sobel"] = float(v.detach().item())

        if self.cfg.lambda_ngf > 0:
            v = ngf_loss(img_pred, img_true, alpha=self.cfg.alpha_ngf, variant=self.cfg.ngf_variant)
            total = total + self.cfg.lambda_ngf * v
            logs["ngf"] = float(v.detach().item())

        if self.cfg.lambda_mssim > 0:
            v = ms_ssim_loss(img_pred, img_true, data_range=1.0)
            total = total + self.cfg.lambda_mssim * v
            logs["mssim"] = float(v.detach().item())

        if self.kornia_ssim is not None:
            v = self.kornia_ssim(img_pred, img_true)
            total = total + self.cfg.lambda_ssim * v
            logs["ssim"] = float(v.detach().item())

        if self.kornia_l1_mssim is not None:
            v = self.kornia_l1_mssim(img_pred, img_true)
            total = total + self.cfg.lambda_l1_mssim * v
            logs["l1_mssim"] = float(v.detach().item())

        if self.cfg.lambda_fft > 0:
            v = fft_loss(img_pred, img_true)
            total = total + self.cfg.lambda_fft * v
            logs["fft"] = float(v.detach().item())

        if self.use_mdf_here and self.mdf_loss_obj is not None:
            v = self.mdf_loss_obj(img_pred, img_true)
            w_v = self.cfg.lambda_mdf * v
            total = total + w_v
            logs["mdf"] = float(v.detach().item())
            logs["mdf_w"] = float(w_v.detach().item())

        if self.use_mdf_adv_here and self.mdf_loss_obj is not None:
            v = self.mdf_loss_obj.critic_realism_loss(img_pred)
            total = total + self.cfg.lambda_mdf_adv * v
            logs["adv"] = float(v.detach().item())

        logs["img"] = float(total.detach().item())
        return total, logs

    def compute_label_loss(
        self, lbl_logits: torch.Tensor, lbl_targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = torch.zeros((), device=lbl_logits.device, dtype=torch.float32)
        logs: Dict[str, float] = {}

        targets_long = lbl_targets.long()
        if self.cfg.lambda_ce > 0:
            v = self.ce_loss(lbl_logits.float(), targets_long)
            total = total + self.cfg.lambda_ce * v
            logs["ce"] = float(v.detach().item())

        if self.cfg.lambda_dice > 0:
            v = self.dice_loss(lbl_logits, targets_long)
            total = total + self.cfg.lambda_dice * v
            logs["dice"] = float(v.detach().item())

        if self.cfg.lambda_focal > 0:
            v = self.focal_loss(lbl_logits, targets_long)
            total = total + self.cfg.lambda_focal * v
            logs["focal"] = float(v.detach().item())

        logs["lbl"] = float(total.detach().item())
        return total, logs

    def forward(
        self,
        img_pred: torch.Tensor,
        img_true: torch.Tensor,
        lbl_logits: Optional[torch.Tensor] = None,
        lbl_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img_l, logs = self.compute_image_loss(img_pred, img_true)
        if lbl_logits is not None and lbl_targets is not None:
            lbl_l, lbl_logs = self.compute_label_loss(lbl_logits, lbl_targets)
            logs.update(lbl_logs)
            total = self.cfg.lambda_img * img_l + self.cfg.lambda_lbl * lbl_l
        else:
            total = img_l
        logs["total"] = float(total.detach().item())
        return total, logs
