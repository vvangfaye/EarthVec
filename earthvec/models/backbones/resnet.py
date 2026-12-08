"""ResNet backbones (torchvision) returning C2..C5 features."""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES

from .base import Backbone

_SPECS = {
    "resnet18": (64, 128, 256, 512),
    "resnet34": (64, 128, 256, 512),
    "resnet50": (256, 512, 1024, 2048),
    "resnet101": (256, 512, 1024, 2048),
    "resnet152": (256, 512, 1024, 2048),
}


class ResNetBackbone(Backbone):
    """torchvision ResNet producing features at strides 4, 8, 16, 32.

    ``in_channels`` other than 3 re-initialises the stem, copying the RGB filters cyclically so
    that pretrained weights remain useful for multispectral input.
    """

    def __init__(self, depth: int = 50, pretrained: bool = False, in_channels: int = 3) -> None:
        super().__init__()
        import torchvision

        name = f"resnet{depth}"
        if name not in _SPECS:
            raise ValueError(f"Unsupported ResNet depth {depth}")
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        if in_channels != 3:
            old = net.conv1
            new = nn.Conv2d(in_channels, old.out_channels, 7, 2, 3, bias=False)
            with torch.no_grad():
                idx = torch.arange(in_channels) % 3
                new.weight.copy_(old.weight[:, idx] * 3.0 / in_channels)
            net.conv1 = new
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.out_channels = list(_SPECS[name])
        self.strides = [4, 8, 16, 32]

    def forward(self, x: Tensor) -> List[Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


for _d in (18, 34, 50, 101, 152):
    BACKBONES.register(
        f"resnet{_d}",
        obj=(lambda d: (lambda pretrained=False, in_channels=3, **kw: ResNetBackbone(d, pretrained, in_channels)))(_d),
    )
