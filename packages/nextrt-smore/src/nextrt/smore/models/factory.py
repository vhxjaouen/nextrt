"""Unified model factory across backbones, pipelines, and image/joint modes."""

from typing import Optional

import torch.nn as nn

from ..config import ModelConfig
from .edsr import EDSR, JointEDSR
from .explicit import ExplicitModel
from .nafnet import ECLARENAFNet, JointNAFNet, NAFNet
from .wdsr import ECLAREWDSR, JointWDSR, WDSR


def build_model(
    cfg: ModelConfig,
    n_lbl_classes: Optional[int] = None,
    scale: Optional[float] = None,
) -> nn.Module:
    """Instantiate the configured backbone for image-only or joint image+label SR.

    Args:
        cfg: ModelConfig specifying backbone, pipeline, and hyperparameters.
        n_lbl_classes: If not None, builds a joint image+label network with this many classes.
        scale: If not None (i.e. `--pipeline single --single-grid lr`), configures a 1D
            rational resize + pixel-shuffle upsampling head for factor `scale`.
    """
    backbone = cfg.backbone.lower()
    is_joint = n_lbl_classes is not None and n_lbl_classes > 0

    if is_joint and cfg.joint_mode == "explicit":
        if scale is not None:
            raise ValueError("ExplicitModel only supports HR-grid pipelines.")
        return ExplicitModel(
            n_img_channels=1,
            n_lbl_classes=n_lbl_classes,
            kernel_size=cfg.kernel_size,
            n_resblocks=cfg.n_resblocks,
            filters=cfg.n_filters,
        )

    if backbone == "edsr":
        if is_joint:
            return JointEDSR(
                n_img_channels=1,
                n_lbl_classes=n_lbl_classes,
                kernel_size=cfg.kernel_size,
                n_resblocks=cfg.n_resblocks,
                filters=cfg.n_filters,
                res_scale=cfg.res_scale,
                scale=scale,
            )
        return EDSR(
            n_channels=1,
            kernel_size=cfg.kernel_size,
            n_resblocks=cfg.n_resblocks,
            filters=cfg.n_filters,
            res_scale=cfg.res_scale,
            scale=scale,
        )

    if backbone == "nafnet":
        in_ch = max(1, int(cfg.in_slices))
        if is_joint:
            return JointNAFNet(
                n_img_channels=1,
                n_lbl_classes=n_lbl_classes,
                width=cfg.naf_width,
                enc_blk_nums=cfg.naf_enc_blocks,
                middle_blk_num=cfg.naf_middle_blocks,
                dec_blk_nums=cfg.naf_dec_blocks,
                scale=scale,
            )
        return NAFNet(
            in_channels=in_ch,
            out_channels=1,
            width=cfg.naf_width,
            enc_blk_nums=cfg.naf_enc_blocks,
            middle_blk_num=cfg.naf_middle_blocks,
            dec_blk_nums=cfg.naf_dec_blocks,
            scale=scale,
        )

    if backbone == "wdsr":
        if is_joint:
            return JointWDSR(
                n_img_channels=1,
                n_lbl_classes=n_lbl_classes,
                n_resblocks=cfg.wdsr_blocks,
                num_channels=cfg.wdsr_channels,
                scale=scale,
            )
        return WDSR(
            n_resblocks=cfg.wdsr_blocks,
            num_channels=cfg.wdsr_channels,
            scale=scale,
        )

    if backbone == "eclare":
        if is_joint:
            raise ValueError("ECLARE backbone currently supports image-only SR (use nafnet/edsr for joint labels).")
        return ECLAREWDSR(
            n_resblocks=cfg.wdsr_blocks,
            num_channels=cfg.wdsr_channels,
            scale=scale,
        )

    if backbone == "eclare_nafnet":
        if is_joint:
            raise ValueError("eclare_nafnet currently supports image-only SR (use nafnet/edsr for joint labels).")
        in_ch = max(1, int(cfg.in_slices))
        return ECLARENAFNet(
            in_channels=in_ch,
            out_channels=1,
            width=cfg.naf_width,
            enc_blk_nums=cfg.naf_enc_blocks,
            middle_blk_num=cfg.naf_middle_blocks,
            dec_blk_nums=cfg.naf_dec_blocks,
            scale=scale,
        )

    raise ValueError(f"Unknown backbone '{cfg.backbone}'. Choose from: edsr, nafnet, wdsr, eclare, eclare_nafnet.")
