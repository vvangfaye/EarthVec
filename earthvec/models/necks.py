"""Decoder necks that turn multi-level backbone features into dense feature maps."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def conv_bn_relu(cin: int, cout: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FPNFuse(nn.Module):
    """FPN-style top-down fusion; returns one map at the finest input stride."""

    def __init__(self, in_channels: Sequence[int], out_channels: int = 256) -> None:
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.smooth = nn.ModuleList([conv_bn_relu(out_channels, out_channels) for _ in in_channels])
        self.fuse = conv_bn_relu(out_channels * len(in_channels), out_channels)
        self.out_channels = out_channels

    def forward(self, feats: List[Tensor]) -> Tensor:
        lat = [l(f) for l, f in zip(self.lateral, feats)]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [s(x) for s, x in zip(self.smooth, lat)]
        size = outs[0].shape[-2:]
        outs = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.fuse(torch.cat(outs, dim=1))


class UNetDecoder(nn.Module):
    """U-Net decoder that progressively upsamples to the *input* resolution.

    ``strides`` are the strides of ``in_channels`` features (e.g. ``[4, 8, 16, 32]``). The
    output has ``out_channels`` channels at stride 1 (``final_stride`` configurable).
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        strides: Sequence[int],
        decoder_channels: Sequence[int] = (256, 128, 64),
        out_channels: int = 64,
        final_stride: int = 1,
    ) -> None:
        super().__init__()
        in_channels = list(in_channels)
        self.strides = list(strides)
        self.blocks = nn.ModuleList()
        prev = in_channels[-1]
        skips = in_channels[:-1][::-1]
        dec = list(decoder_channels) + [decoder_channels[-1]] * max(0, len(skips) - len(decoder_channels))
        for skip_c, out_c in zip(skips, dec):
            self.blocks.append(nn.Sequential(conv_bn_relu(prev + skip_c, out_c), conv_bn_relu(out_c, out_c)))
            prev = out_c
        self.final_stride = final_stride
        n_up = 0
        s = self.strides[0]
        while s > final_stride:
            s //= 2
            n_up += 1
        self.ups = nn.ModuleList([nn.Sequential(conv_bn_relu(prev if i == 0 else out_channels, out_channels)) for i in range(n_up)])
        self.out_proj = conv_bn_relu(prev, out_channels, 1) if n_up == 0 else nn.Identity()
        self.out_channels = out_channels

    def forward(self, feats: List[Tensor]) -> Tensor:
        x = feats[-1]
        for blk, skip in zip(self.blocks, feats[:-1][::-1]):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skip], dim=1))
        for up in self.ups:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = up(x)
        return self.out_proj(x)


__all__ = ["conv_bn_relu", "FPNFuse", "UNetDecoder"]
