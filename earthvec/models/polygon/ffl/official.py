"""Decoders and state names for Lydorn's UNet and bilinear UResNet releases."""

import re

import torch
import torch.nn.functional as F
from torch import nn

from earthvec.models.backbones.unet import DoubleConv


def _concat(skip, up):
    dy, dx = skip.size(2) - up.size(2), skip.size(3) - up.size(3)
    # ONNX integer division truncates toward zero. Remove the remainder
    # first so negative odd padding crops the same side as Python floor division.
    left, top = (dx - dx % 2) // 2, (dy - dy % 2) // 2
    up = F.pad(up, (left, dx - left, top, dy - top))
    return torch.cat((skip, up), 1)


class PlainDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.ModuleList(DoubleConv(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1]))

    def forward(self, features):
        x = features[-1]
        for skip, block in zip(features[-2::-1], self.blocks):
            x = block(_concat(skip, F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)))
        return x


def _up(cin, mid, cout):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(cin, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.ELU(),
        nn.Conv2d(mid, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ELU(),
    )


class ResNetDecoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.center = _up(2048, 16 * width, 8 * width)
        self.dec5 = _up(2048 + 8 * width, 16 * width, 8 * width)
        self.dec4 = _up(1024 + 8 * width, 16 * width, 8 * width)
        self.dec3 = _up(512 + 8 * width, 8 * width, 2 * width)
        self.dec2 = _up(256 + 2 * width, 4 * width, 4 * width)
        self.dec1 = _up(4 * width, 4 * width, width)
        self.dropout = nn.Dropout2d(0.2)

    def forward(self, features):
        c2, c3, c4, c5 = features
        x = self.center(F.max_pool2d(c5, 2))
        x = self.dec5(_concat(c5, x))
        x = self.dec4(_concat(c4, x))
        x = self.dec3(_concat(c3, x))
        x = self.dec2(_concat(c2, x))
        return self.dropout(self.dec1(x))


def infer_seg_channels(state):
    """Read the output width of Lydorn's seg_module.3 after key conversion."""
    key = "heads.seg_head.block.3.weight"
    if key not in state:
        raise RuntimeError("Missing segmentation head weight seg_module.3.weight")
    weight = state[key]
    if weight.ndim != 4 or weight.shape[0] not in (1, 2):
        raise RuntimeError(f"size mismatch for {key}: expected 1 or 2 output channels, got {tuple(weight.shape)}")
    return weight.shape[0]


def convert_weights(state):
    """Flatten torchvision's segmentation wrapper and coalesce shared ResNet aliases."""
    result = {}
    for key, value in state.items():
        if key.startswith(("seg_module.", "crossfield_module.")):
            head, tail = key.split(".", 1)
            name = "heads." + head.replace("_module", "_head.block.") + tail
        else:
            path = key.removeprefix("backbone.").removeprefix("backbone.")
            if path.startswith("encoder.fc."):
                continue  # unused ImageNet classifier
            path = path.replace("inc.conv.conv.", "inc.")
            path = re.sub(r"^down(\d)\.mpconv\.1\.conv\.", lambda m: f"downs.{int(m[1])-1}.1.", path)
            path = re.sub(r"^up(\d)\.conv\.conv\.", lambda m: f"blocks.{int(m[1])-1}.", path)
            path = path.replace("encoder.conv1.", "stem.0.").replace("encoder.bn1.", "stem.1.")
            path = re.sub(r"^conv1\.", "stem.", path.removeprefix("encoder."))
            path = re.sub(r"^conv([2-5])\.", lambda m: f"layer{int(m[1])-1}.", path)
            decoder = path.startswith(("blocks.", "dec", "center."))
            name = ("decoder." if decoder else "backbone.") + path.replace(".block.", ".")
        if name in result and not torch.equal(result[name], value):
            raise ValueError(f"Inconsistent checkpoint aliases for {name}")
        result[name] = value
    return result
