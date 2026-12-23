"""NAFNet and JointNAFNet (Nonlinear Activation Free Network, Chen et al., ECCV 2022).

Multi-scale U-Net restoration architecture using LayerNorm2d, SimpleGate, and
Simplified Channel Attention (SCA). Lighter and faster than 32-block EDSR while
offering a much wider multi-scale receptive field for thick-slice blur kernels
and anatomical label consistency, with coordinate-preserving auto pad/unpad.
"""

from math import ceil
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..physics.resample import resize_torch
from .edsr import Upsample1D, pixel_shuffle_1d


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 4D `(B, C, H, W)` feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias


class SimpleGate(nn.Module):
    """Element-wise gated nonlinearity: splits channels in half and multiplies."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimplifiedChannelAttention(nn.Module):
    """Simplified Channel Attention (SCA) from NAFNet."""

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv(self.pool(x))


class NAFBlock(nn.Module):
    """Core NAFNet residual block (activation-free, zero BatchNorm)."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_out_rate: float = 0.0,
    ):
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True
        )
        self.sg = SimpleGate()
        self.sca = SimplifiedChannelAttention(dw_ch // 2)
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, bias=True)

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class _NAFTrunk(nn.Module):
    """Shared multi-scale encoder-middle-decoder trunk used by NAFNet & JointNAFNet."""

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: Sequence[int] = (2, 2, 4),
        middle_blk_num: int = 4,
        dec_blk_nums: Sequence[int] = (2, 2, 2),
    ):
        super().__init__()
        assert len(enc_blk_nums) == len(dec_blk_nums), (
            "enc_blk_nums and dec_blk_nums must have the same number of stages."
        )
        self.padder_size = 2 ** len(enc_blk_nums)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, reversed(encs)):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        return x


def _pad_to_multiple(x: torch.Tensor, mult: int) -> Tuple[torch.Tensor, int, int]:
    """Pad right/bottom edges cleanly so `(H, W)` is divisible by `mult` without shifting origin."""
    _, _, h, w = x.shape
    pad_h = (mult - h % mult) % mult
    pad_w = (mult - w % mult) % mult
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), h, w


class NAFNet(nn.Module):
    """Image-only NAFNet for SMORE (supports HR-grid AA/SR and LR-grid 1D PixelShuffle)."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 32,
        enc_blk_nums: Sequence[int] = (2, 2, 4),
        middle_blk_num: int = 4,
        dec_blk_nums: Sequence[int] = (2, 2, 2),
        scale: Optional[float] = None,
        resize_order: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.scale = scale
        self.resize_order = resize_order
        if scale is not None:
            self._scale1 = max(1, int(scale))
            self._scale0 = float(scale) / float(self._scale1)
        else:
            self._scale1 = 1
            self._scale0 = 1.0

        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=True)
        self.trunk = _NAFTrunk(width, enc_blk_nums, middle_blk_num, dec_blk_nums)
        self.center_idx = in_channels // 2

        if scale is not None and self._scale1 > 1:
            self.ending = Upsample1D(width, out_channels, self._scale1, kernel_size=3)
            self.skip = Upsample1D(1, out_channels, self._scale1, kernel_size=5)
        else:
            self.ending = nn.Conv2d(width, out_channels, kernel_size=3, padding=1, bias=True)
            self.skip = None

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(
                1, self.in_channels, int(input_patch_size[0]), int(input_patch_size[1]), device=dev
            )
            out = self(dummy)
        return int(out.shape[2]), int(out.shape[3])

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        if self.scale is not None and not torch.isclose(
            torch.tensor(self._scale0), torch.tensor(1.0)
        ):
            inp = resize_torch(inp, (1.0 / self._scale0, 1.0), order=self.resize_order)

        x_pad, orig_h, orig_w = _pad_to_multiple(inp, self.trunk.padder_size)
        center_pad = x_pad[:, self.center_idx : self.center_idx + 1]
        feat = self.intro(x_pad)
        feat = self.trunk(feat)

        if self.skip is not None:
            out = self.ending(feat) + self.skip(center_pad)
            return out[:, :, : orig_h * self._scale1, :orig_w]

        out = self.ending(feat) + center_pad
        return out[:, :, :orig_h, :orig_w]


class JointNAFNet(nn.Module):
    """Dual-head NAFNet with task-specific SCA skips for joint image + label SR."""

    def __init__(
        self,
        n_img_channels: int = 1,
        n_lbl_classes: int = 2,
        width: int = 32,
        enc_blk_nums: Sequence[int] = (2, 2, 4),
        middle_blk_num: int = 4,
        dec_blk_nums: Sequence[int] = (2, 2, 2),
        scale: Optional[float] = None,
        resize_order: int = 3,
    ):
        super().__init__()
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

        self.img_intro = nn.Conv2d(n_img_channels, width, kernel_size=3, padding=1, bias=True)
        self.lbl_intro = nn.Conv2d(n_lbl_classes, width, kernel_size=3, padding=1, bias=True)
        self.fuse = nn.Conv2d(width * 2, width, kernel_size=3, padding=1, bias=True)

        self.trunk = _NAFTrunk(width, enc_blk_nums, middle_blk_num, dec_blk_nums)

        self.img_sca = SimplifiedChannelAttention(width)
        self.lbl_sca = SimplifiedChannelAttention(width)

        if scale is not None and self._scale1 > 1:
            self.img_ending = Upsample1D(width, n_img_channels, self._scale1, kernel_size=3)
            self.lbl_ending = Upsample1D(width, n_lbl_classes, self._scale1, kernel_size=3)
            self.img_skip = Upsample1D(n_img_channels, n_img_channels, self._scale1, kernel_size=5)
        else:
            self.img_ending = nn.Conv2d(width, n_img_channels, kernel_size=3, padding=1, bias=True)
            self.lbl_ending = nn.Conv2d(width, n_lbl_classes, kernel_size=3, padding=1, bias=True)
            self.img_skip = None

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            d_img = torch.zeros(1, self.n_img_channels, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            d_lbl = torch.zeros(1, self.n_lbl_classes, int(input_patch_size[0]), int(input_patch_size[1]), device=dev)
            out_img, _ = self(d_img, d_lbl)
        return int(out_img.shape[2]), int(out_img.shape[3])

    def forward(
        self, img: torch.Tensor, lbl: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.scale is not None and not torch.isclose(
            torch.tensor(self._scale0), torch.tensor(1.0)
        ):
            img = resize_torch(img, (1.0 / self._scale0, 1.0), order=self.resize_order)
            lbl = resize_torch(lbl, (1.0 / self._scale0, 1.0), order=1)

        img_pad, orig_h, orig_w = _pad_to_multiple(img, self.trunk.padder_size)
        lbl_pad, _, _ = _pad_to_multiple(lbl, self.trunk.padder_size)

        x_img = self.img_intro(img_pad)
        x_lbl = self.lbl_intro(lbl_pad)
        y = self.trunk(self.fuse(torch.cat((x_img, x_lbl), dim=1)))

        img_feat = self.img_sca(x_img + y)
        lbl_feat = self.lbl_sca(x_lbl + y)

        if self.img_skip is not None:
            img_out = self.img_ending(img_feat) + self.img_skip(img_pad)
            lbl_out = self.lbl_ending(lbl_feat)
            out_h = orig_h * self._scale1
            return img_out[:, :, :out_h, :orig_w], lbl_out[:, :, :out_h, :orig_w]

        img_out = self.img_ending(img_feat) + img_pad
        lbl_out = self.lbl_ending(lbl_feat)
        return img_out[:, :, :orig_h, :orig_w], lbl_out[:, :, :orig_h, :orig_w]


class ECLARENAFNet(nn.Module):
    """ECLARE-style 1-stage LR-grid SR with a multi-scale NAFNet backend & global bicubic skip.

    Combines ECLARE's fast native-LR processing, `ceil(scale)` 1D pixel-shuffle, exact
    FOV-aligned fractional resize, and global bicubic skip `s + r` with NAFNet's compact
    multi-scale encoder-decoder (`SimpleGate` + `SCA`). Works natively for any rational
    `scale` without rational pad/crop arithmetic and is ~10x lighter than WDSR-256.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 48,
        enc_blk_nums: Sequence[int] = (2, 2),
        middle_blk_num: int = 2,
        dec_blk_nums: Sequence[int] = (2, 2),
        scale: Optional[float] = None,
        resize_order: int = 3,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.scale = float(scale) if scale is not None else 1.0
        self.resize_order = int(resize_order)
        self.up_factor = max(1, int(ceil(self.scale)))
        self.center_idx = self.in_channels // 2

        self.intro = nn.Conv2d(self.in_channels, width, kernel_size=3, padding=1, bias=True)
        self.trunk = _NAFTrunk(width, enc_blk_nums, middle_blk_num, dec_blk_nums)
        self.tail_conv = nn.Conv2d(width, self.out_channels * self.up_factor, kernel_size=3, padding=1, bias=True)

    def calc_out_patch_size(self, input_patch_size: Sequence[int]) -> Tuple[int, int]:
        dev = next(self.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(
                1, self.in_channels, int(input_patch_size[0]), int(input_patch_size[1]), device=dev
            )
            out = self(dummy)
        return int(out.shape[2]), int(out.shape[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        center = x[:, self.center_idx : self.center_idx + 1]
        if self.scale > 1.0:
            s = resize_torch(center, (1.0 / self.scale, 1.0), order=self.resize_order)
        else:
            s = center

        x_pad, orig_h, orig_w = _pad_to_multiple(x, self.trunk.padder_size)
        feat = self.trunk(self.intro(x_pad))
        r = self.tail_conv(feat)
        if self.up_factor > 1:
            r = pixel_shuffle_1d(r, self.up_factor)
        r = r[:, :, : orig_h * self.up_factor, :orig_w]

        if r.shape[2:] != s.shape[2:]:
            r = resize_torch(
                r,
                (float(self.up_factor) / self.scale, 1.0),
                target_shape=s.shape[2:],
                order=self.resize_order,
            )
        return (r + s).clamp(0.0, 1.0)
