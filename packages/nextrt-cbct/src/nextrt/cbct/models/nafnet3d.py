"""Anisotropic 3D Multi-Scale NAFNet-LSKA-SE for volumetric CBCT -> CT synthesis.

Tailored for the physical geometry of SynthRAD2025 AB/TH volumes
(in-plane 1.0x1.0 mm, through-plane 3.0 mm -> 3:1 Z-anisotropy):

  * **Anisotropic 4-scale U-Net hierarchy** on `(D, H, W) = (16, 256, 256)` patches:
    - Scale 0: `(16, 256, 256)` -> downsample `(1, 2, 2)` (Z stays at 16!)
    - Scale 1: `(16, 128, 128)` -> downsample `(1, 2, 2)` (Z stays at 16!)
    - Scale 2: `(16,  64,  64)` -> now voxel spacing is ~4x4x3 mm (isotropic),
      so downsample `(2, 2, 2)`
    - Scale 3: `( 8,  32,  32)` -> downsample `(2, 2, 2)`
    - Bottleneck: `( 4,  16,  16)`
    This preserves sharp 3 mm slice resolution while giving the bottleneck a
    184x184 mm in-plane and 48 mm through-plane receptive field.
  * **Factorized (2D Axial LSKA + 1D Through-Plane Z-Context) inside every block**:
    - Axial `1 x 23 x 23` per-channel LSKA suppresses fan/cone-beam streaks
      in the XY plane where streaks physically form.
    - Through-plane depthwise `3 x 1 x 1` + dilated `5 x 1 x 1` Z-mixing kills
      slice-to-slice HU jitter and distinguishes 1-slice streaks from 3D vessels/ribs.
  * **3D LayerNorm + SimpleGate + 3D MeanStdSE** with zero-initialized residual
    scales ``beta``, ``gamma``, and zero-initialized ``ending`` conv so the
    3D network starts as an exact identity mapping at step 0.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm3d(nn.Module):
    """Channel-wise LayerNorm over ``(B, C, D, H, W)``."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SimpleGate3D(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class MeanStdSE3D(nn.Module):
    """Volumetric channel attention pooling both 3D mean and 3D std over `(D, H, W)`."""

    def __init__(self, channels: int, reduction: int = 8, se_scale: float = 0.5):
        super().__init__()
        self.se_scale = float(se_scale)
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv3d(channels * 2, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv3d(hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        std = torch.sqrt(x.var(dim=(-3, -2, -1), unbiased=False, keepdim=True) + 1e-6)
        logits = self.fc2(self.act(self.fc1(torch.cat([mean, std], dim=1))))
        return x * (1.0 + self.se_scale * torch.tanh(logits))


class LSKA3D(nn.Module):
    """Factorized 3D Large Separable Kernel Attention:
      * In-plane (XY): (1, 1, 5) -> (1, 5, 1) local + (1, 1, 7, d=3) -> (1, 7, 1, d=3)
        long-range (effective 23x23 axial receptive field).
      * Through-plane (Z): (3, 1, 1) local + (3, 1, 1, d=2) (effective 7-slice Z context).
      * Pointwise 1x1x1 channel mix (zero-initialized for step-0 identity &
        step-1 gradient flow).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv0_h = nn.Conv3d(
            channels, channels, kernel_size=(1, 1, 5), padding=(0, 0, 2), groups=channels)
        self.conv0_v = nn.Conv3d(
            channels, channels, kernel_size=(1, 5, 1), padding=(0, 2, 0), groups=channels)
        self.conv_spatial_h = nn.Conv3d(
            channels, channels, kernel_size=(1, 1, 7), padding=(0, 0, 9),
            dilation=(1, 1, 3), groups=channels)
        self.conv_spatial_v = nn.Conv3d(
            channels, channels, kernel_size=(1, 7, 1), padding=(0, 9, 0),
            dilation=(1, 3, 1), groups=channels)
        self.conv_z1 = nn.Conv3d(
            channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=channels)
        self.conv_z2 = nn.Conv3d(
            channels, channels, kernel_size=(3, 1, 1), padding=(2, 0, 0),
            dilation=(2, 1, 1), groups=channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        attn = self.conv0_v(self.conv0_h(x))
        attn = self.conv_spatial_v(self.conv_spatial_h(attn))
        attn = self.conv_z2(self.conv_z1(attn))
        return self.conv1(attn)


class NAFBlockLSKA3D(nn.Module):
    """Factorized 3D NAFNet block with 3D LSKA and 3D Mean+Std SE."""

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2,
                 use_lska: bool = True, z_downsample: bool = True):
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm3d(channels)
        self.conv1 = nn.Conv3d(channels, dw_ch, kernel_size=1, bias=True)
        # Factorized (1,3,3) in-plane + (3,1,1) through-plane depthwise conv
        self.dw_xy = nn.Conv3d(
            dw_ch, dw_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=dw_ch, bias=True)
        self.dw_z = nn.Conv3d(
            dw_ch, dw_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=dw_ch, bias=True)
        self.parallel_z = not bool(z_downsample)
        if self.parallel_z:
            # Zero-initdw_z when running in parallel-Z mode so at step 0 the block
            # is 100% crisp 2D in-plane and learns Z-fusion without Z-blurring!
            nn.init.zeros_(self.dw_z.weight)
            nn.init.zeros_(self.dw_z.bias)
        self.sg1 = SimpleGate3D()

        self.use_lska = bool(use_lska)
        if self.use_lska:
            self.lska = LSKA3D(channels)

        self.se = MeanStdSE3D(channels, reduction=8, se_scale=0.5)
        self.conv3 = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm3d(channels)
        self.conv4 = nn.Conv3d(channels, ffn_ch, kernel_size=1, bias=True)
        self.sg2 = SimpleGate3D()
        self.conv5 = nn.Conv3d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.norm1(x))
        y_xy = self.dw_xy(y)
        if self.parallel_z:
            y = y_xy + self.dw_z(y_xy)
        else:
            y = self.dw_z(y_xy)
        y = self.sg1(y)
        if self.use_lska:
            y = y * (1.0 + 0.5 * torch.tanh(self.lska(y)))
        y = self.conv3(self.se(y))
        x = x + y * self.beta

        z = self.conv5(self.sg2(self.conv4(self.norm2(x))))
        return x + z * self.gamma


class AnisotropicUp3D(nn.Module):
    """3D sub-pixel upsampling by ``(sz, sy, sx)`` via 1x1x1 conv + voxel shuffle."""

    def __init__(self, in_ch: int, out_ch: int, scale: Tuple[int, int, int]):
        super().__init__()
        sz, sy, sx = scale
        self.scale = (int(sz), int(sy), int(sx))
        self.proj = nn.Conv3d(in_ch, out_ch * sz * sy * sx, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sz, sy, sx = self.scale
        x = self.proj(x)
        b, c, d, h, w = x.shape
        out_c = c // (sz * sy * sx)
        x = x.view(b, out_c, sz, sy, sx, d, h, w)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        return x.view(b, out_c, d * sz, h * sy, w * sx)


class NAFNetLSKA3D(nn.Module):
    """4-scale Anisotropic 3D NAFNet-LSKA U-Net generator.

    Downsample schedule across the 4 scales:
      * Level 0 -> 1: stride `(1, 2, 2)` (in-plane only)
      * Level 1 -> 2: stride `(1, 2, 2)` (in-plane only)
      * Level 2 -> 3: stride `(2, 2, 2)` (3D isotropic)
      * Level 3 -> B: stride `(2, 2, 2)` (3D isotropic)
    Total stride: `(4, 16, 16)`, so any `(D, H, W)` input is automatically
    padded to a multiple of `(4, 16, 16)` and cropped back.
    """

    DOWN_SCALES: Tuple[Tuple[int, int, int], ...] = (
        (1, 2, 2),
        (1, 2, 2),
        (2, 2, 2),
        (2, 2, 2),
    )
    DOWN_SCALES_NO_Z: Tuple[Tuple[int, int, int], ...] = (
        (1, 2, 2),
        (1, 2, 2),
        (1, 2, 2),
        (1, 2, 2),
    )

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 width: int = 24,
                 enc_blk_nums: Sequence[int] = (1, 2, 3, 3),
                 middle_blk_num: int = 3,
                 dec_blk_nums: Sequence[int] = (1, 1, 2, 2),
                 use_lska: bool = True,
                 checkpoint_blocks: bool = False,
                 z_downsample: bool = True):
        super().__init__()
        down_scales = self.DOWN_SCALES if z_downsample else self.DOWN_SCALES_NO_Z
        assert len(enc_blk_nums) == len(dec_blk_nums) == len(down_scales)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.z_downsample = bool(z_downsample)

        pz = 1
        py = 1
        px = 1
        for sz, sy, sx in down_scales:
            pz *= sz
            py *= sy
            px *= sx
        self.padder_zyx = (pz, py, px)

        self.intro = nn.Conv3d(
            in_channels, width, kernel_size=(3, 3, 3), padding=1, bias=True)
        self.ending = nn.Conv3d(
            width, out_channels, kernel_size=(3, 3, 3), padding=1, bias=True)
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        for num, scale in zip(enc_blk_nums, down_scales):
            self.encoders.append(
                nn.ModuleList([
                    NAFBlockLSKA3D(chan, use_lska=use_lska, z_downsample=z_downsample)
                    for _ in range(num)
                ]))
            self.downs.append(nn.Conv3d(chan, chan * 2, kernel_size=scale, stride=scale))
            chan *= 2

        self.middle_blks = nn.ModuleList([
            NAFBlockLSKA3D(chan, use_lska=use_lska, z_downsample=z_downsample)
            for _ in range(middle_blk_num)
        ])

        for num, scale in zip(dec_blk_nums, reversed(down_scales)):
            self.ups.append(AnisotropicUp3D(chan, chan // 2, scale))
            chan //= 2
            self.decoders.append(
                nn.ModuleList([
                    NAFBlockLSKA3D(chan, use_lska=use_lska, z_downsample=z_downsample)
                    for _ in range(num)
                ]))

    def _run_stage(self, blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        use_ckpt = self.checkpoint_blocks and torch.is_grad_enabled()
        for blk in blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def _pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int, int]:
        _, _, d, h, w = x.shape
        pz, py, px = self.padder_zyx
        mod_d = (pz - d % pz) % pz
        mod_h = (py - h % py) % py
        mod_w = (px - w % px) % px
        if mod_d or mod_h or mod_w:
            x = F.pad(x, (0, mod_w, 0, mod_h, 0, mod_d), mode="replicate")
        return x, d, h, w

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x, d, h, w = self._pad(inp)
        feat = self.intro(x)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = self._run_stage(encoder, feat)
            encs.append(feat)
            feat = down(feat)

        feat = self._run_stage(self.middle_blks, feat)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            feat = up(feat) + enc_skip
            feat = self._run_stage(decoder, feat)

        out = self.ending(feat)
        if self.in_channels == self.out_channels:
            out = out + x
        return out[:, :, :d, :h, :w]

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
