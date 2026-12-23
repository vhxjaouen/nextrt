"""Config -> model factories."""

from __future__ import annotations

from nextrt.cbct.models.discs import MultiScaleDiscriminator, PatchGANDiscriminator
from nextrt.cbct.models.nafnet2d import NAFNetLSKA2D
from nextrt.cbct.models.nafnet3d import NAFNetLSKA3D
from nextrt.cbct.models.rrdb2d import RRDBGenerator2D

GENERATORS = {
    "rrdb2d": RRDBGenerator2D,
    "nafnet2d": NAFNetLSKA2D,
    "nafnet3d": NAFNetLSKA3D,
}
IS_3D_GENERATOR = {"nafnet3d"}


def is_3d_model(cfg) -> bool:
    return cfg.model.name in IS_3D_GENERATOR


def build_generator(cfg):
    name = cfg.model.name
    if name not in GENERATORS:
        raise ValueError(
            f"unknown model.name {name!r} (available: {sorted(GENERATORS)})")
    if name == "rrdb2d":
        return RRDBGenerator2D(
            in_channels=cfg.model.in_channels, out_channels=cfg.model.out_channels,
            num_rrdb=cfg.model.num_rrdb, num_dense_layers=cfg.model.num_dense_layers,
            growth_rate=cfg.model.growth_rate,
            feature_channels=cfg.model.feature_channels,
            num_rdb=cfg.model.num_rdb, residual_scale=cfg.model.residual_scale,
            use_se=cfg.model.use_se,
            checkpoint_blocks=cfg.model.checkpoint_blocks,
            lska_mode=cfg.model.lska_mode)
    if name == "nafnet2d":
        return NAFNetLSKA2D(
            in_channels=cfg.model.in_channels,
            out_channels=cfg.model.out_channels,
            width=cfg.model.feature_channels,
            enc_blk_nums=cfg.model.enc_blk_nums,
            middle_blk_num=cfg.model.middle_blk_num,
            dec_blk_nums=cfg.model.dec_blk_nums,
            use_lska=(cfg.model.lska_mode != "none"),
        )
    if name == "nafnet3d":
        return NAFNetLSKA3D(
            in_channels=cfg.model.in_channels,
            out_channels=cfg.model.out_channels,
            width=cfg.model.feature_channels,
            enc_blk_nums=cfg.model.enc_blk_nums,
            middle_blk_num=cfg.model.middle_blk_num,
            dec_blk_nums=cfg.model.dec_blk_nums,
            use_lska=(cfg.model.lska_mode != "none"),
            checkpoint_blocks=cfg.model.checkpoint_blocks,
            z_downsample=getattr(cfg.model, "z_downsample", True),
        )
    raise AssertionError(name)


def build_discriminator(cfg) -> MultiScaleDiscriminator:
    return MultiScaleDiscriminator(
        in_channels=cfg.model.out_channels, num_d=cfg.disc.num_d,
        num_filters=cfg.disc.num_filters, num_layers=cfg.disc.num_layers)


__all__ = ["build_generator", "build_discriminator", "GENERATORS",
           "IS_3D_GENERATOR", "is_3d_model",
           "MultiScaleDiscriminator", "PatchGANDiscriminator",
           "RRDBGenerator2D", "NAFNetLSKA2D", "NAFNetLSKA3D"]
