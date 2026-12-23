"""2D RRDB generator (ESRGAN-style) + LSKA/ReliabilityAwareFusionGate variants.

Ported from the research ``vjnetworks`` package:
  * Standard RRDB (``lska_mode="none"``) keeps identical module names and
    structure to ``vjnetworks.RRDBGenerator`` so published VJ016 checkpoints
    load with ``strict=True``.
  * LSKA (Large Separable Kernel Attention, effective 23x23 receptive field via
    depthwise 1x5 -> 5x1 and dilated 1x7 -> 7x1) + ``ResidualSE`` channel
    recalibration are combined in ``ReliabilityAwareFusionGate`` from
    ``vjnetworks.py:980-1152``. Both projection heads are zero-initialized with
    ``1 + scale * tanh(...)`` residual modulation so every gate is an exact
    identity mapping at step 0.

``lska_mode`` placements:
  * ``"none"``   : plain RRDB (VJ016 baseline)
  * ``"stem"``   : one gate on the 64-ch stem features after ``conv_in``
  * ``"blocks"`` : one gate at the tail of each ``RRDB`` block (before ``*0.2``)
  * ``"hybrid"`` : stem gate + per-RRDB-block gates (recommended contender)
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


def _leaky() -> nn.LeakyReLU:
    return nn.LeakyReLU(0.2, inplace=True)


# ---------------------------------------------------------------------------
# LSKA + ResidualSE + ReliabilityAwareFusionGate (from vjnetworks.py:980-1152)
# ---------------------------------------------------------------------------

class LSKA(nn.Module):
    """Large Separable Kernel Attention (effective 23x23 receptive field).

    Factorizes a 23x23 depthwise kernel into:
      1. local 5x5    : depthwise (1x5) -> (5x1)
      2. dilated 7x7  : depthwise (1x7, d=3) -> (7x1, d=3)
      3. channel mix  : point-wise 1x1 conv
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv0_h = nn.Conv2d(
            channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels)
        self.conv0_v = nn.Conv2d(
            channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels)
        self.conv_spatial_h = nn.Conv2d(
            channels, channels, kernel_size=(1, 7), stride=(1, 1),
            padding=(0, 9), groups=channels, dilation=(1, 3))
        self.conv_spatial_v = nn.Conv2d(
            channels, channels, kernel_size=(7, 1), stride=(1, 1),
            padding=(9, 0), groups=channels, dilation=(3, 1))
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise asymmetric/dilated 1D convs have no native NHWC kernel in
        # cuDNN and would otherwise trigger 8 internal NHWC<->NCHW transposes.
        x = x.contiguous()
        attn = self.conv0_h(x)
        attn = self.conv0_v(attn)
        attn = self.conv_spatial_h(attn)
        attn = self.conv_spatial_v(attn)
        return self.conv1(attn)


class ResidualSE(nn.Module):
    """Channel squeeze-and-excitation with zero-init residual modulation:
    ``x * (1 + se_scale * tanh(MLP(avg_pool(x))))``."""

    def __init__(self, channels: int, reduction: int = 16, se_scale: float = 0.5):
        super().__init__()
        self.se_scale = float(se_scale)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        weights = 1.0 + self.se_scale * torch.tanh(logits)
        return x * weights


class MeanStdSE(nn.Module):
    """Moment-aware channel squeeze-and-excitation with zero-init residual gate.

    Pools both per-channel spatial **mean** (average HU / tissue density) and
    **standard deviation** (noise / streak contrast), then predicts a residual
    channel gain ``1 + se_scale * tanh(MLP([mean, std]))``.
    """

    def __init__(self, channels: int, reduction: int = 8, se_scale: float = 0.5):
        super().__init__()
        self.se_scale = float(se_scale)
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = torch.sqrt(x.var(dim=(-2, -1), unbiased=False, keepdim=True) + 1e-6)
        stats = torch.cat([mean, std], dim=1)
        logits = self.fc2(self.act(self.fc1(stats)))
        return x * (1.0 + self.se_scale * torch.tanh(logits))


class ReliabilityAwareFusionGate(nn.Module):
    """Combines ResidualSE channel recalibration and LSKA 23x23 spatial gating.

    Both the SE head and the 1x1 spatial projection are initialized to zero so
    the gate acts as an exact identity mapping at initialization.
    """

    def __init__(self, channels: int, se_scale: float = 0.5,
                 spatial_scale: float = 0.5):
        super().__init__()
        self.spatial_scale = float(spatial_scale)
        self.se = ResidualSE(channels, reduction=16, se_scale=se_scale)
        self.lska = LSKA(channels)
        self.spatial_proj = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.spatial_proj.weight)
        nn.init.zeros_(self.spatial_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_se = self.se(x)
        spatial_logits = self.spatial_proj(self.lska(x_se))
        spatial_weights = 1.0 + self.spatial_scale * torch.tanh(spatial_logits)
        return x_se * spatial_weights


class PerChannelLSKAGate(nn.Module):
    """Fixed per-channel LSKA + MeanStdSE gate (eliminates the C->1 bottleneck
    and the W_proj=0 saddle point of ``ReliabilityAwareFusionGate``).

    * ``MeanStdSE`` recalibrates channels using both spatial mean and std.
    * ``LSKA.conv1`` (C -> C) is zero-initialized directly (no extra C -> 1
      ``spatial_proj``), so:
        1. Every channel gets its own 23x23 directional attention map.
        2. At step 0 the gate is an exact identity mapping (``lska(x_se) == 0``),
           AND ``lska.conv1`` receives non-zero gradient on **step 1** (fixing
           the saddle point where ``spatial_proj=0`` blocked gradients into LSKA).
    """

    def __init__(self, channels: int, se_scale: float = 0.5,
                 spatial_scale: float = 0.5):
        super().__init__()
        self.spatial_scale = float(spatial_scale)
        self.se = MeanStdSE(channels, reduction=8, se_scale=se_scale)
        self.lska = LSKA(channels)
        nn.init.zeros_(self.lska.conv1.weight)
        nn.init.zeros_(self.lska.conv1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_se = self.se(x)
        spatial_logits = self.lska(x_se)
        return x_se * (1.0 + self.spatial_scale * torch.tanh(spatial_logits))


class MultiScaleScatterBypass(nn.Module):
    """Lightweight 4x-downsampled context bypass for low-frequency CBCT scatter
    and cupping correction across full organ cross-sections.

    At 4x downsampling (64x64 on a 256x256 patch), a single 23x23 LSKA kernel
    spans 92x92 pixels. The output projection is zero-initialized so the bypass
    is an exact zero residual at step 0.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1),
            _leaky(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1),
            _leaky(),
        )
        self.lska1 = LSKA(channels)
        self.act = _leaky()
        self.lska2 = LSKA(channels)
        self.se = MeanStdSE(channels, reduction=8, se_scale=0.5)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        low = self.down(x)
        low = low + self.lska2(self.act(self.lska1(low)))
        low = self.proj(self.se(low))
        up = nn.functional.interpolate(
            low, size=(h, w), mode="bilinear", align_corners=False)
        return x + up


# ---------------------------------------------------------------------------
# RRDB building blocks
# ---------------------------------------------------------------------------

class DenseBlock(nn.Module):
    """1x1 bottleneck -> 3x3, concatenating its output onto the input."""

    def __init__(self, in_channels: int, growth_rate: int, bn_size: int = 4):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, bn_size * growth_rate, 1, 1, 0, bias=False), _leaky())
        self.conv2 = nn.Sequential(
            nn.Conv2d(bn_size * growth_rate, growth_rate, 3, 1, 1, bias=False), _leaky())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.conv2(self.conv1(x))], dim=1)


class ResidualDenseBlock(nn.Module):
    """A stack of DenseBlocks fused back to ``in_channels`` + identity."""

    def __init__(self, in_channels: int, growth_rate: int, num_dense_layers: int):
        super().__init__()
        self.dense_layers = nn.ModuleList()
        ch = in_channels
        for _ in range(num_dense_layers):
            self.dense_layers.append(DenseBlock(ch, growth_rate))
            ch += growth_rate
        self.conv1x1 = nn.Conv2d(ch, in_channels, 1, 1, 0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.dense_layers:
            out = layer(out)
        return self.conv1x1(out) + x


def _make_gate(channels: int, gate_kind: str) -> Optional[nn.Module]:
    if gate_kind == "none":
        return None
    if gate_kind == "v1":
        return ReliabilityAwareFusionGate(channels)
    if gate_kind == "v2":
        return PerChannelLSKAGate(channels)
    raise ValueError(f"unknown gate_kind {gate_kind!r}")


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block: ``num_rdb`` RDBs, residual scaled.

    When ``use_lska`` is truthy (``True`` / ``"v1"`` or ``"v2"``), a
    zero-initialized attention gate modulates the block's residual right after
    ``conv_final``.
    """

    def __init__(self, in_channels: int, growth_rate: int, num_dense_layers: int,
                 num_rdb: int = 3, residual_scale: float = 0.2,
                 use_lska: bool | str = False):
        super().__init__()
        self.rdb_layers = nn.ModuleList(
            [ResidualDenseBlock(in_channels, growth_rate, num_dense_layers)
             for _ in range(num_rdb)])
        self.conv_final = nn.Conv2d(in_channels, in_channels, 1, 1, 0, bias=False)
        self.residual_scale = float(residual_scale)
        if isinstance(use_lska, str):
            gate_kind = use_lska
        else:
            gate_kind = "v1" if use_lska else "none"
        self.lska_gate: Optional[nn.Module] = _make_gate(in_channels, gate_kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.rdb_layers:
            out = layer(out)
        out = self.conv_final(out)
        if self.lska_gate is not None:
            out = self.lska_gate(out)
        return out * self.residual_scale + x


class SEBlock2D(nn.Module):
    """Optional classic squeeze-and-excitation channel attention."""

    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(1, channel // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False), nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y


class RRDBGenerator2D(nn.Module):
    VALID_LSKA_MODES = ("none", "stem", "blocks", "hybrid", "stem_v2", "hybrid_v2")

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 num_rrdb: int = 9, num_dense_layers: int = 2, growth_rate: int = 32,
                 feature_channels: int = 64, num_rdb: int = 3,
                 residual_scale: float = 0.2, use_se: bool = False,
                 checkpoint_blocks: bool = False, lska_mode: str = "none"):
        super().__init__()
        if lska_mode not in self.VALID_LSKA_MODES:
            raise ValueError(
                f"unknown lska_mode {lska_mode!r}; expected one of {self.VALID_LSKA_MODES}")
        self.use_se = bool(use_se)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.lska_mode = lska_mode

        if self.use_se:
            self.se_input = SEBlock2D(in_channels)
            self.se_initial = SEBlock2D(feature_channels)
            self.se_trunk = SEBlock2D(feature_channels)

        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, feature_channels, 3, 1, 1, bias=True), _leaky())

        is_v2 = lska_mode.endswith("_v2")
        gate_kind = "v2" if is_v2 else "v1"
        use_stem_lska = lska_mode in ("stem", "hybrid", "stem_v2", "hybrid_v2")
        use_block_lska = lska_mode in ("blocks", "hybrid", "hybrid_v2")

        self.reliability_gate: Optional[nn.Module] = (
            _make_gate(feature_channels, gate_kind) if use_stem_lska else None)

        self.rrdb_trunk = nn.ModuleList([
            RRDB(feature_channels, growth_rate, num_dense_layers, num_rdb,
                 residual_scale, use_lska=gate_kind if use_block_lska else "none")
            for _ in range(num_rrdb)])
        self.scatter_bypass: Optional[MultiScaleScatterBypass] = (
            MultiScaleScatterBypass(feature_channels) if is_v2 else None)
        self.conv_trunk = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, 3, 1, 1, bias=True), _leaky())
        self.conv_out = nn.Conv2d(feature_channels, out_channels, 3, 1, 1, bias=True)

    def _stem(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_se:
            x = self.se_input(x)
        initial = self.conv_in(x)
        if self.use_se:
            initial = self.se_initial(initial)
        if self.reliability_gate is not None:
            initial = self.reliability_gate(initial)
        return initial

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        use_ckpt = self.checkpoint_blocks and torch.is_grad_enabled()
        for block in self.rrdb_trunk:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.scatter_bypass is not None:
            x = self.scatter_bypass(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        initial = self._stem(x)
        trunk = self.conv_trunk(self._trunk(initial))
        if self.use_se:
            trunk = self.se_trunk(trunk)
        return self.conv_out(initial + trunk)

    def forward_features(self, x: torch.Tensor,
                         depth_indices=None) -> List[torch.Tensor]:
        """Intermediate features for the perceptual loss."""
        feats: List[torch.Tensor] = []
        initial = self._stem(x)
        feats.append(initial)
        h = initial
        use_ckpt = self.checkpoint_blocks and torch.is_grad_enabled()
        for i, block in enumerate(self.rrdb_trunk):
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
            if depth_indices is not None and i in depth_indices:
                feats.append(h)
        if depth_indices is None:
            feats.append(h)
            if self.use_se:
                h = self.se_trunk(h)
            feats.append(self.conv_trunk(h))
        return feats

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
