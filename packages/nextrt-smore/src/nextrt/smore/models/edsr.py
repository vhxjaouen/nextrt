"""EDSR and Joint Image+Label EDSR backbones (with optional 1D PixelShuffle upsampling)."""

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..physics.resample import resize_torch


def pixel_shuffle_1d(x: torch.Tensor, scale: int) -> torch.Tensor:
    """1D sub-pixel upsampling along height (dim 2) by integer factor `scale`."""
    b, c, h, w = x.shape
    assert c % scale == 0, f"Channels ({c}) must be divisible by scale ({scale})"
    out_c = c // scale
    out = x.contiguous().view(b, out_c, scale, h, w)
    out = out.permute(0, 1, 3, 2, 4).contiguous()
    return out.view(b, out_c, h * scale, w)


class Upsample1D(nn.Module):
    """1D pixel-shuffle upsampling block along axis 2 (through-plane / LR axis)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.scale = int(scale)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * self.scale,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_shuffle_1d(self.conv(x), self.scale)


class CALayer(nn.Module):
    """Channel attention layer used in JointEDSR task-specific skip heads."""

    def __init__(self, filters: int, reduction: int = 16):
        super().__init__()
        mid = max(1, filters // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(filters, mid, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, filters, 1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv_du(self.avg_pool(x))


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        res_scale: float = 0.1,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        padding = kernel_size // 2
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class EDSR(nn.Module):
    """Enhanced Deep Residual Network for image-only SMORE (HR-grid or LR-grid)."""

    def __init__(
        self,
        n_channels: int = 1,
        kernel_size: int = 3,
        n_resblocks: int = 32,
        filters: int = 256,
        res_scale: float = 0.1,
        padding_mode: str = "zeros",
        scale: Optional[float] = None,
        resize_order: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.scale = scale
        self.resize_order = resize_order
        if scale is not None:
            self._scale1 = max(1, int(scale))
            self._scale0 = float(scale) / float(self._scale1)
        else:
            self._scale1 = 1
            self._scale0 = 1.0

        self.head = nn.Sequential(
            nn.Conv2d(
                n_channels,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        self.body = nn.Sequential(
            *[
                ResBlock(
                    channels=filters,
                    kernel_size=kernel_size,
                    res_scale=res_scale,
                    padding_mode=padding_mode,
                )
                for _ in range(n_resblocks)
            ],
            nn.Conv2d(
                filters,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        if scale is not None and self._scale1 > 1:
            self.tail = Upsample1D(filters, n_channels, self._scale1, kernel_size)
            self.skip = Upsample1D(n_channels, n_channels, self._scale1, kernel_size=5)
        else:
            self.tail = nn.Sequential(
                nn.Conv2d(
                    filters,
                    n_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    padding_mode=padding_mode,
                    bias=True,
                )
            )
            self.skip = None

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
            x = resize_torch(x, (1.0 / self._scale0, 1.0), order=self.resize_order)
        feat = self.head(x)
        res = self.body(feat)
        out = self.tail(res + feat)
        if self.skip is not None:
            out = out + self.skip(x)
        return out


class JointEDSR(nn.Module):
    """Dual-head EDSR with task-specific channel attention for joint image + label SR."""

    def __init__(
        self,
        n_img_channels: int = 1,
        n_lbl_classes: int = 2,
        kernel_size: int = 3,
        n_resblocks: int = 32,
        filters: int = 256,
        res_scale: float = 0.1,
        padding_mode: str = "zeros",
        scale: Optional[float] = None,
        resize_order: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.n_img_channels = n_img_channels
        self.n_lbl_classes = n_lbl_classes
        self.scale = scale
        self.resize_order = resize_order
        if scale is not None:
            self._scale1 = max(1, int(scale))
            self._scale0 = float(scale) / float(self._scale1)
        else:
            self._scale1 = 1
            self._scale0 = 1.0

        self.img_head = nn.Sequential(
            nn.Conv2d(
                n_img_channels,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )
        self.lbl_head = nn.Sequential(
            nn.Conv2d(
                n_lbl_classes,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        self.body = nn.Sequential(
            nn.Conv2d(
                filters * 2,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            *[
                ResBlock(
                    channels=filters,
                    kernel_size=kernel_size,
                    res_scale=res_scale,
                    padding_mode=padding_mode,
                )
                for _ in range(n_resblocks)
            ],
            nn.Conv2d(
                filters,
                filters,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        self.img_attn = CALayer(filters=filters, reduction=4)
        self.lbl_attn = CALayer(filters=filters, reduction=4)

        if scale is not None and self._scale1 > 1:
            self.img_tail = Upsample1D(filters, n_img_channels, self._scale1, kernel_size)
            self.lbl_tail = Upsample1D(filters, n_lbl_classes, self._scale1, kernel_size)
            self.img_skip = Upsample1D(n_img_channels, n_img_channels, self._scale1, kernel_size=5)
        else:
            self.img_tail = nn.Conv2d(
                filters,
                n_img_channels,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            )
            self.lbl_tail = nn.Conv2d(
                filters,
                n_lbl_classes,
                kernel_size=kernel_size,
                padding=padding,
                padding_mode=padding_mode,
                bias=True,
            )
            self.img_skip = None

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
            img = resize_torch(img, (1.0 / self._scale0, 1.0), order=self.resize_order)
            lbl = resize_torch(lbl, (1.0 / self._scale0, 1.0), order=1)

        x_img = self.img_head(img)
        x_lbl = self.lbl_head(lbl)
        y = self.body(torch.cat((x_img, x_lbl), dim=1))

        img_pred = self.img_tail(self.img_attn(x_img + y))
        lbl_pred = self.lbl_tail(self.lbl_attn(x_lbl + y))
        if self.img_skip is not None:
            img_pred = img_pred + self.img_skip(img)
        return img_pred, lbl_pred
