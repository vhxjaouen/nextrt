"""WDSR, JointWDSR, and faithful ECLARE-WDSR backbones."""

from math import ceil
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..physics.resample import resize_torch
from .edsr import pixel_shuffle_1d

try:
    from torch.nn.utils.parametrizations import weight_norm as _weight_norm
except ImportError:  # pragma: no cover
    from torch.nn.utils import weight_norm as _weight_norm


class _WDSRBlock(nn.Module):
    def __init__(self, n_feats: int, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = res_scale
        expand = 4
        linear = 0.8
        self.body = nn.Sequential(
            _weight_norm(nn.Conv2d(n_feats, n_feats * expand, 1, padding=0)),
            nn.ReLU(inplace=True),
            _weight_norm(nn.Conv2d(n_feats * expand, int(n_feats * linear), 1, padding=0)),
            _weight_norm(nn.Conv2d(int(n_feats * linear), n_feats, 3, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class _WDSRUpsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int, kernel_size: int = 3):
        super().__init__()
        self.scale = int(scale)
        self.conv = _weight_norm(
            nn.Conv2d(
                in_channels,
                out_channels * self.scale,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.scale > 1:
            out = pixel_shuffle_1d(out, self.scale)
        return out


class WDSR(nn.Module):
    """Wide-Activation Deep SR network (SMORE v4 fast baseline)."""

    def __init__(
        self,
        n_resblocks: int = 16,
        num_channels: int = 32,
        scale: Optional[float] = None,
        order: int = 3,
    ):
        super().__init__()
        self.scale = scale
        self.order = order
        if scale is not None:
            self._scale1 = max(1, int(scale))
            self._scale0 = float(scale) / float(self._scale1)
        else:
            self._scale1 = 1
            self._scale0 = 1.0

        self.head = _weight_norm(nn.Conv2d(1, num_channels, 3, padding=1))
        self.body = nn.Sequential(*[_WDSRBlock(num_channels) for _ in range(n_resblocks)])
        self.tail = _WDSRUpsample(num_channels, 1, self._scale1, kernel_size=3)
        self.skip = _WDSRUpsample(1, 1, self._scale1, kernel_size=5)

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(1, 1, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            out = self(dummy)
        return int(out.shape[2]), int(out.shape[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale is not None and not torch.isclose(
            torch.tensor(self._scale0), torch.tensor(1.0)
        ):
            x = resize_torch(x, (1.0 / self._scale0, 1.0), order=self.order)
        s = self.skip(x)
        h = self.body(self.head(x))
        return self.tail(h) + s


class JointWDSR(nn.Module):
    """Dual-head WDSR for fast joint image + label baseline experiments."""

    def __init__(
        self,
        n_img_channels: int = 1,
        n_lbl_classes: int = 2,
        n_resblocks: int = 16,
        num_channels: int = 32,
        scale: Optional[float] = None,
        order: int = 3,
    ):
        super().__init__()
        self.n_img_channels = n_img_channels
        self.n_lbl_classes = n_lbl_classes
        self.scale = scale
        self.order = order
        if scale is not None:
            self._scale1 = max(1, int(scale))
            self._scale0 = float(scale) / float(self._scale1)
        else:
            self._scale1 = 1
            self._scale0 = 1.0

        self.img_head = _weight_norm(nn.Conv2d(n_img_channels, num_channels, 3, padding=1))
        self.lbl_head = _weight_norm(nn.Conv2d(n_lbl_classes, num_channels, 3, padding=1))
        self.fuse = _weight_norm(nn.Conv2d(num_channels * 2, num_channels, 3, padding=1))
        self.body = nn.Sequential(*[_WDSRBlock(num_channels) for _ in range(n_resblocks)])
        self.img_tail = _WDSRUpsample(num_channels, n_img_channels, self._scale1, kernel_size=3)
        self.lbl_tail = _WDSRUpsample(num_channels, n_lbl_classes, self._scale1, kernel_size=3)
        self.img_skip = _WDSRUpsample(n_img_channels, n_img_channels, self._scale1, kernel_size=5)

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            d_img = torch.zeros(1, self.n_img_channels, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            d_lbl = torch.zeros(1, self.n_lbl_classes, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            out_img, _ = self(d_img, d_lbl)
        return int(out_img.shape[2]), int(out_img.shape[3])

    def forward(self, img: torch.Tensor, lbl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.scale is not None and not torch.isclose(
            torch.tensor(self._scale0), torch.tensor(1.0)
        ):
            img = resize_torch(img, (1.0 / self._scale0, 1.0), order=self.order)
            lbl = resize_torch(lbl, (1.0 / self._scale0, 1.0), order=1)
        x_img = self.img_head(img)
        x_lbl = self.lbl_head(lbl)
        y = self.body(self.fuse(torch.cat((x_img, x_lbl), dim=1)))
        img_out = self.img_tail(x_img + y) + self.img_skip(img)
        lbl_out = self.lbl_tail(x_lbl + y)
        return img_out, lbl_out


class _ECLAREBlock(nn.Module):
    """Wide-activation residual block from sremedios/ECLARE (no weight_norm for fast cuDNN/AMP)."""

    def __init__(self, n_feats: int, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = res_scale
        expand = 4
        linear = 0.8
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * expand, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats * expand, int(n_feats * linear), 1, padding=0),
            nn.Conv2d(int(n_feats * linear), n_feats, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class _ECLAREUpsample(nn.Module):
    def __init__(self, num_channels: int, scale: int, kernel_size: int = 3):
        super().__init__()
        self.scale = int(scale)
        self.conv0 = nn.Conv2d(
            num_channels,
            self.scale,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv0(x)
        if self.scale > 1:
            out = pixel_shuffle_1d(out, self.scale)
        return out


class ECLAREWDSR(nn.Module):
    """Faithful ECLARE WDSR-B with global bicubic skip & arbitrary rational scale (Remedios et al., JMI 2026).

    Processes the volume in native LR space (`head -> body -> ceil(scale) pixel-shuffle`),
    then resizes to the exact FOV-aligned HR target shape and adds a global bicubic residual
    skip `s = resize_torch(x, (1/scale, 1))`. Works natively for any rational `scale` without
    requiring rational pad/crop arithmetic.
    """

    def __init__(
        self,
        n_resblocks: int = 16,
        num_channels: int = 256,
        scale: Optional[float] = None,
        order: int = 3,
    ):
        super().__init__()
        self.scale = float(scale) if scale is not None else 1.0
        self.order = int(order)
        self.up_factor = max(1, int(ceil(self.scale)))

        self.head = nn.Conv2d(1, num_channels, 3, padding=1)
        self.body = nn.Sequential(*[_ECLAREBlock(num_channels) for _ in range(n_resblocks)])
        self.tail = _ECLAREUpsample(num_channels, self.up_factor, kernel_size=3)

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(1, 1, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            out = self(dummy)
        return int(out.shape[2]), int(out.shape[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale > 1.0:
            s = resize_torch(x, (1.0 / self.scale, 1.0), order=self.order)
        else:
            s = x
        r = self.tail(self.body(self.head(x)))
        if r.shape[2:] != s.shape[2:]:
            r = resize_torch(
                r,
                (float(self.up_factor) / self.scale, 1.0),
                target_shape=s.shape[2:],
                order=self.order,
            )
        return (r + s).clamp(0.0, 1.0)
