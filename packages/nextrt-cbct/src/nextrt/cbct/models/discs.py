"""PatchGAN / multiscale discriminators (pix2pixHD style), as used in NEC."""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """One discriminator head; ``strides`` defaults to a local receptive field."""

    def __init__(self, in_channels: int, num_filters: int = 64, num_layers: int = 3,
                 strides=None):
        super().__init__()
        if strides is None:
            strides = [2] * (num_layers - 2) + [1, 1]

        layers = [nn.Conv2d(in_channels, num_filters, 4, strides[0], 1),
                  nn.LeakyReLU(0.2, inplace=True)]
        for i in range(1, num_layers - 1):
            layers += [
                nn.Conv2d(num_filters * 2 ** (i - 1), num_filters * 2 ** i, 4,
                          strides[i], 1),
                nn.InstanceNorm2d(num_filters * 2 ** i),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers.append(nn.Conv2d(num_filters * 2 ** (num_layers - 2), 1, 4,
                                strides[-1], 1))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MultiScaleDiscriminator(nn.Module):
    """``num_d`` PatchGANs on an average-pool pyramid of the input."""

    def __init__(self, in_channels: int, num_d: int = 2, num_filters: int = 64,
                 num_layers: int = 3):
        super().__init__()
        self.num_d = int(num_d)
        self.downsample = nn.AvgPool2d(3, stride=2, padding=[1, 1],
                                       count_include_pad=False)
        self.discriminators = nn.ModuleList(
            PatchGANDiscriminator(in_channels, num_filters, num_layers)
            for _ in range(self.num_d))

    def forward(self, x: torch.Tensor):
        outs = []
        for disc in self.discriminators:
            outs.append(disc(x))
            x = self.downsample(x)
        return outs
