"""Plain U-Net encoder backbone (Ronneberger et al., 2015), as used by Frame Field Learning.

The encoder follows the ``UNetBackbone`` of the official FFL repository (double
``conv3x3 -> BN -> ELU`` blocks, max-pool downsampling). Only the *encoder* lives here so
that it honours the EarthVec :class:`~earthvec.models.backbones.base.Backbone` contract; the
decoder is provided by :class:`earthvec.models.necks.UNetDecoder`.

Registered names:

* ``unet``       – ``base_channels=32``  → ``out_channels = [32, 64, 128, 256, 512]``
* ``unet_small`` – ``base_channels=8``   → tiny variant for unit tests

Output strides are ``[1, 2, 4, 8, 16]`` (``depth=4``).
"""

from __future__ import annotations

from typing import List

from torch import Tensor, nn

from earthvec.core.registry import BACKBONES

from .base import Backbone


class DoubleConv(nn.Sequential):
    """``(conv3x3 -> BN -> ELU) x 2``."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=True),
            nn.BatchNorm2d(cout),
            nn.ELU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=True),
            nn.BatchNorm2d(cout),
            nn.ELU(inplace=True),
        )


class UNetEncoder(Backbone):
    """U-Net contracting path returning ``depth + 1`` feature maps (fine → coarse).

    Args:
        in_channels: number of input bands.
        base_channels: channels of the first (stride-1) stage; doubled at every stage.
        depth: number of down-sampling stages.
        pretrained: accepted for API compatibility (no pretrained weights exist).
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 32, depth: int = 4, pretrained: bool = False) -> None:
        super().__init__()
        chs = [base_channels * (2**i) for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList(
            [nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[i], chs[i + 1])) for i in range(depth)]
        )
        self.out_channels = chs
        self.strides = [2**i for i in range(depth + 1)]

    def forward(self, x: Tensor) -> List[Tensor]:
        feats = [self.inc(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))
        return feats


@BACKBONES.register("unet")
def unet(pretrained: bool = False, in_channels: int = 3, base_channels: int = 32, depth: int = 4, **kw) -> UNetEncoder:
    """Standard U-Net encoder (``base_channels=32`` like the FFL ``unet`` backbone)."""
    return UNetEncoder(in_channels, base_channels, depth, pretrained)


@BACKBONES.register("unet_small")
def unet_small(pretrained: bool = False, in_channels: int = 3, base_channels: int = 8, depth: int = 4, **kw) -> UNetEncoder:
    """Tiny U-Net encoder for tests and quick experiments."""
    return UNetEncoder(in_channels, base_channels, depth, pretrained)


__all__ = ["UNetEncoder", "DoubleConv", "unet", "unet_small"]
