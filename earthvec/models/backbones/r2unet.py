"""Full-resolution recurrent residual U-Net used by PolyWorld (Zorzi et al.)."""

import torch
import torch.nn.functional as F
from torch import nn

from earthvec.core.registry import BACKBONES

from .base import Backbone


class _Recurrent(nn.Module):
    def __init__(self, width, t):
        super().__init__()
        self.t = t
        self.conv = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU())

    def forward(self, x):
        hidden = self.conv(x)
        # The release counts recurrent updates *after* the initial convolution.
        for _ in range(self.t):
            hidden = self.conv(x + hidden)
        return hidden


class _Residual(nn.Module):
    def __init__(self, cin, cout, t):
        super().__init__()
        self.Conv_1x1 = nn.Conv2d(cin, cout, 1)
        self.RCNN = nn.Sequential(_Recurrent(cout, t), _Recurrent(cout, t))

    def forward(self, x):
        skip = self.Conv_1x1(x)
        return skip + self.RCNN(skip)


class _Up(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv2d(width * 2, width, 3, padding=1),
            nn.BatchNorm2d(width), nn.ReLU(),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Odd tiles lose one pixel in max-pooling. Keep all other pixels registered.
        x = F.pad(x, (0, skip.size(3) - x.size(3), 0, skip.size(2) - x.size(2)))
        return torch.cat((skip, x), dim=1)


@BACKBONES.register("r2unet")
class R2UNet(Backbone):
    """Single stride-1 output. Names mirror the released polyworld_backbone file."""

    def __init__(self, in_channels=3, base_channels=64, t=1, pretrained=False):
        super().__init__()
        if pretrained:
            raise ValueError("Use PolyWorldVectorizer.from_official for R2U-Net weights")
        if t < 1 or base_channels < 1:
            raise ValueError("t and base_channels must be positive")
        self.out_channels = [base_channels]
        self.strides = [1]
        cin = in_channels
        for i in range(1, 6):
            width = base_channels * 2 ** (i - 1)
            setattr(self, f"RRCNN{i}", _Residual(cin, width, t))
            if i > 1:
                setattr(self, f"Up{i}", _Up(width // 2))
                setattr(self, f"Up_RRCNN{i}", _Residual(width, width // 2, t))
            cin = width

    def forward(self, x):
        levels = [self.RRCNN1(x)]
        for i in range(2, 6):
            levels.append(getattr(self, f"RRCNN{i}")(F.max_pool2d(levels[-1], 2)))
        x = levels.pop()
        for i in range(5, 1, -1):
            merged = getattr(self, f"Up{i}")(x, levels.pop())
            x = getattr(self, f"Up_RRCNN{i}")(merged)
        return [x]


@BACKBONES.register("r2unet_small")
def r2unet_small(base_channels=8, **kwargs):
    return R2UNet(base_channels=base_channels, **kwargs)
