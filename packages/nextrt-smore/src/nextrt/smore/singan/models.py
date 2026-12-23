"""SinGAN Generator and WDiscriminator models (with multi-layer MDF feature hooks).

Layer names (`head`, `body`, `tail`, `conv`, `norm`, `LeakyRelu`) match the
original SinGAN / sinGAN_MDF naming so legacy `Ds.pth` checkpoints load cleanly
by state_dict without requiring fragile pickled module imports.
"""

from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        ker_size: int = 3,
        padd: int = 0,
        stride: int = 1,
    ):
        super().__init__()
        self.add_module(
            "conv",
            nn.Conv2d(in_channel, out_channel, kernel_size=ker_size, stride=stride, padding=padd),
        )
        self.add_module("norm", nn.BatchNorm2d(out_channel))
        self.add_module("LeakyRelu", nn.LeakyReLU(0.2, inplace=True))


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if "Conv2d" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname or "Norm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class WDiscriminator(nn.Module):
    """Fully convolutional PatchGAN critic used in SinGAN and MDF feature loss."""

    def __init__(
        self,
        nfc: int = 32,
        min_nfc: int = 32,
        nc_im: int = 1,
        ker_size: int = 3,
        num_layer: int = 5,
        padd_size: int = 0,
    ):
        super().__init__()
        self.cfg = {
            "nfc": int(nfc),
            "min_nfc": int(min_nfc),
            "nc_im": int(nc_im),
            "ker_size": int(ker_size),
            "num_layer": int(num_layer),
            "padd_size": int(padd_size),
        }
        N = int(nfc)
        self.head = ConvBlock(nc_im, N, ker_size, padd_size, 1)
        self.body = nn.Sequential()
        for i in range(num_layer - 2):
            N = int(nfc / pow(2, i + 1))
            block = ConvBlock(
                max(2 * N, min_nfc),
                max(N, min_nfc),
                ker_size,
                padd_size,
                1,
            )
            self.body.add_module(f"block{i + 1}", block)
        self.tail = nn.Conv2d(
            max(N, min_nfc), 1, kernel_size=ker_size, stride=1, padding=padd_size
        )

    @property
    def min_spatial_size(self) -> int:
        """Minimum spatial dimension `(H, W)` required for valid unpadded convolution."""
        if self.cfg["padd_size"] > 0:
            return 1
        return 1 + (self.cfg["ker_size"] - 1) * self.cfg["num_layer"]

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        layers: Sequence[str] = ("head", "body", "tail"),
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        x1 = self.head(x)
        x2 = self.body(x1)
        x3 = self.tail(x2)
        if return_features:
            feat_map = {"head": x1, "body": x2, "tail": x3}
            return [feat_map[name] for name in layers if name in feat_map]
        return x3


class GeneratorConcatSkip2CleanAdd(nn.Module):
    """SinGAN multi-scale residual generator."""

    def __init__(
        self,
        nfc: int = 32,
        min_nfc: int = 32,
        nc_im: int = 1,
        ker_size: int = 3,
        num_layer: int = 5,
        padd_size: int = 0,
    ):
        super().__init__()
        self.cfg = {
            "nfc": int(nfc),
            "min_nfc": int(min_nfc),
            "nc_im": int(nc_im),
            "ker_size": int(ker_size),
            "num_layer": int(num_layer),
            "padd_size": int(padd_size),
        }
        N = int(nfc)
        self.head = ConvBlock(nc_im, N, ker_size, padd_size, 1)
        self.body = nn.Sequential()
        for i in range(num_layer - 2):
            N = int(nfc / pow(2, i + 1))
            block = ConvBlock(
                max(2 * N, min_nfc),
                max(N, min_nfc),
                ker_size,
                padd_size,
                1,
            )
            self.body.add_module(f"block{i + 1}", block)
        self.tail = nn.Sequential(
            nn.Conv2d(max(N, min_nfc), nc_im, kernel_size=ker_size, stride=1, padding=padd_size),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        ind_h = (y.shape[2] - x.shape[2]) // 2
        ind_w = (y.shape[3] - x.shape[3]) // 2
        y_crop = y[:, :, ind_h : ind_h + x.shape[2], ind_w : ind_w + x.shape[3]]
        return x + y_crop
