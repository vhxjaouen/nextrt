"""Multi-scale NAFNet-LSKA 2D generator for CBCT -> CT synthesis.

Combines the modern NAFNet restoration architecture (Chen et al., ECCV 2022)
with per-channel 23x23 LSKA directional streak attention and Mean+Std channel
squeeze-and-excitation:

  * **Multi-scale U-shaped hierarchy (4 scales: 256 -> 128 -> 64 -> 32)**:
    - High-res levels (256, 128) preserve 1-pixel cortical bone edges and
      suppress local quantum noise.
    - Deep levels (64, 32) give a 23x23 LSKA kernel an effective receptive
      field of **92x92 to 184x184 original pixels**, capturing full-organ
      cone-beam scatter shading / cupping in Thorax and Abdomen in one hop.
  * **LayerNorm2d** at the start of every sub-block (batch-size-1 friendly,
    eliminates the gradient explosion / precision sensitivity of norm-free RRDB).
  * **SimpleGate** (`x1 * x2` elementwise gating instead of LeakyReLU).
  * **Per-channel LSKA + MeanStdSE** inside every block, with learnable
    zero-initialized residual scales ``beta`` and ``gamma`` so every block
    starts as an exact identity mapping and trains smoothly from step 1.
  * **Global residual skip** (`output = x + conv_out(...)`) so the network
    directly predicts the CBCT -> CT HU correction field.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nextrt.cbct.models.rrdb2d import LSKA, MeanStdSE


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over ``(B, C, H, W)`` (ONNX-friendly)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) * torch.rsqrt(var + self.eps)
        return x_norm * self.weight + self.bias


class SimpleGate(nn.Module):
    """Splits channels in half and multiplies ``x1 * x2`` (nonlinear-activation-free)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlockLSKA(nn.Module):
    """One NAFNet block augmented with per-channel 23x23 LSKA and Mean+Std SE.

    Sub-block 1 (spatial + directional + channel context):
      ``LN -> 1x1(C->2C) -> DW3x3(2C) -> SimpleGate(2C->C) -> LSKA gate(C) -> MeanStdSE(C) -> 1x1(C->C)``
    Sub-block 2 (channel FFN):
      ``LN -> 1x1(C->2C) -> SimpleGate(2C->C) -> 1x1(C->C)``
    """

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2,
                 use_lska: bool = True):
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg1 = SimpleGate()

        # Per-channel LSKA residual modulation (zero-init conv1 -> identity at step 0,
        # non-zero gradient into LSKA on step 1)
        self.use_lska = bool(use_lska)
        if self.use_lska:
            self.lska = LSKA(channels)
            nn.init.zeros_(self.lska.conv1.weight)
            nn.init.zeros_(self.lska.conv1.bias)

        # Mean+Std SE channel attention
        self.se = MeanStdSE(channels, reduction=8, se_scale=0.5)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # FFN branch
        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg1(y)
        if self.use_lska:
            y = y * (1.0 + 0.5 * torch.tanh(self.lska(y)))
        y = self.se(y)
        y = self.conv3(y)
        x = x + y * self.beta

        z = self.norm2(x)
        z = self.conv4(z)
        z = self.sg2(z)
        z = self.conv5(z)
        return x + z * self.gamma


class NAFNetLSKA2D(nn.Module):
    """4-scale NAFNet-LSKA U-Net generator for 2D CBCT -> CT synthesis.

    Handles arbitrary `(H, W)` spatial dimensions by symmetric reflection-padding
    to a multiple of ``2 ** len(enc_blk_nums)`` and cropping back on output.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 width: int = 48,
                 enc_blk_nums: Sequence[int] = (2, 2, 4, 4),
                 middle_blk_num: int = 4,
                 dec_blk_nums: Sequence[int] = (2, 2, 2, 2),
                 use_lska: bool = True):
        super().__init__()
        assert len(enc_blk_nums) == len(dec_blk_nums)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.padder_size = 2 ** len(enc_blk_nums)

        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, out_channels, kernel_size=3, padding=1, bias=True)
        # Zero-init ending so at step 0 output == x (identity CBCT -> CT residual)
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlockLSKA(chan, use_lska=use_lska) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2

        self.middle_blks = nn.Sequential(
            *[NAFBlockLSKA(chan, use_lska=use_lska) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                ))
            chan //= 2
            self.decoders.append(
                nn.Sequential(*[NAFBlockLSKA(chan, use_lska=use_lska) for _ in range(num)]))

    def _pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        mod_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_w = (self.padder_size - w % self.padder_size) % self.padder_size
        if mod_h or mod_w:
            x = F.pad(x, (0, mod_w, 0, mod_h), mode="reflect")
        return x, h, w

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x, h, w = self._pad(inp)
        feat = self.intro(x)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = encoder(feat)
            encs.append(feat)
            feat = down(feat)

        feat = self.middle_blks(feat)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            feat = up(feat)
            feat = feat + enc_skip
            feat = decoder(feat)

        out = self.ending(feat)
        if self.in_channels == self.out_channels:
            out = out + x
        elif self.out_channels == 1 and self.in_channels % 2 == 1:
            # 2.5D: input is a stack of `2k+1` neighbouring slices; the residual
            # base is the CENTRE channel, so a warm-started 2D checkpoint (with
            # the neighbour kernels zeroed) reproduces the 2D model exactly.
            c = self.in_channels // 2
            out = out + x[:, c:c + 1]
        return out[:, :, :h, :w]

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
