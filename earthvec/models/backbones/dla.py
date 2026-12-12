"""Deep layer aggregation with a full-resolution output for road graphs."""

import torch
from torch import nn

from earthvec.core.registry import BACKBONES

from .base import Backbone


def _conv(cin, cout, kernel=3, stride=1, bn=True, activation=True, sat=False):
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=sat or not bn)]
    if bn:
        layers.append(_sat_bn(cout) if sat else nn.BatchNorm2d(cout))
    if activation:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(_conv(cin, cout, stride=stride), _conv(cout, cout, activation=False))

    def forward(self, x, residual=None):
        return (self.body(x) + (x if residual is None else residual)).relu()


class _Tree(nn.Module):
    """Hierarchical aggregation of two subtrees and the preceding level's roots."""

    def __init__(self, depth, cin, cout, stride=2, level_root=False, extra=0):
        super().__init__()
        self.level_root = level_root
        self.down = nn.MaxPool2d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity()
        extra += cin if level_root else 0
        self.leaf = depth == 1
        if self.leaf:
            self.proj = _conv(cin, cout, 1, activation=False) if cin != cout else nn.Identity()
            self.left = _Residual(cin, cout, stride)
            self.right = _Residual(cout, cout)
            self.root = _conv(2 * cout + extra, cout, 1)
        else:
            self.left = _Tree(depth - 1, cin, cout, stride)
            self.right = _Tree(depth - 1, cout, cout, 1, extra=extra + cout)

    def forward(self, x, children=()):
        bottom = self.down(x)
        if self.level_root:
            children = (*children, bottom)
        if self.leaf:
            a = self.left(x, self.proj(bottom))
            return self.root(torch.cat((self.right(a), a, *children), 1))
        a = self.left(x)
        return self.right(a, (*children, a))


def _sat_bn(channels):
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01)


class _Aggregate(nn.Module):
    def __init__(self, fine, coarse, out, bn=True, sat=False):
        super().__init__()
        # TF SAME transpose convolution discards the last sample, not the first.
        self.up = nn.ConvTranspose2d(coarse, coarse, 3, 2, bias=sat or not bn)
        self.norm = (_sat_bn(coarse) if sat else nn.BatchNorm2d(coarse)) if bn else nn.Identity()
        self.mix = nn.Sequential(
            _conv(fine + coarse, fine + coarse, bn=bn, sat=sat), _conv(fine + coarse, out, bn=bn, sat=sat)
        )

    def forward(self, x, y):
        # Crop only the extra bottom/right sample on odd grids.
        y = self.up(y)[:, :, : x.size(2), : x.size(3)]
        return self.mix(torch.cat((x, self.norm(y).relu()), dim=1))


@BACKBONES.register("dla34")
class DLA34(Backbone):
    """DLA-34 encoder with a stride-one lateral fusion decoder."""

    def __init__(self, in_channels=3, base_channels=16, pretrained=False):
        super().__init__()
        if pretrained:
            raise ValueError("No built-in DLA-34 pretrained weights")
        c = base_channels
        self.levels = nn.ModuleList(
            [
                nn.Sequential(_conv(in_channels, c, 7), _conv(c, c)),
                _conv(c, 2 * c, stride=2),
                _Tree(1, 2 * c, 4 * c),
                _Tree(2, 4 * c, 8 * c, level_root=True),
                _Tree(2, 8 * c, 16 * c, level_root=True),
                _Tree(1, 16 * c, 32 * c, level_root=True),
            ]
        )
        self.lateral = nn.ModuleList(_conv(c * 2**i, 2 * c, 1) for i in range(6))
        self.decode = nn.ModuleList(_Aggregate(2 * c, 2 * c, 2 * c) for _ in range(5))
        self.strides, self.out_channels = [1], [2 * c]

    def forward(self, x):
        maps = []
        for layer, project in zip(self.levels, self.lateral):
            x = layer(x)
            maps.append(project(x))
        y = maps.pop()
        for merge, skip in zip(self.decode, reversed(maps)):
            y = merge(skip, y)
        return [y]


class _PreActResidual(nn.Module):
    """Sat2Graph uses pre-activation blocks, with one normalization after each stack."""

    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(width, momentum=0.01),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.BatchNorm2d(width, momentum=0.01),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


def _stack(width, count):
    if not count:
        return nn.Identity()
    blocks = [_PreActResidual(width) for _ in range(count)]
    return nn.Sequential(*blocks, nn.BatchNorm2d(width, momentum=0.01), nn.ReLU())


@BACKBONES.register("dla_sat2graph")
class Sat2GraphDLA(Backbone):
    """Sat2Graph BuildDeepLayerAggregationNetWithResnet, before its final 3×3 head.

    Five resolutions feed four rows of adjacent-scale aggregation. Residual
    stacks on the deepest branch of each row mirror the contracting path.
    """

    def __init__(self, in_channels=3, base_channels=12, resnet_step=8, pretrained=False):
        super().__init__()
        if pretrained:
            raise ValueError("No built-in TensorFlow Sat2Graph weights")
        c = base_channels
        self.stem = _conv(in_channels, c, 5, bn=False)
        self.half_scale = _conv(c, 2 * c, 5, stride=2, sat=True)
        self.reduce = nn.ModuleList()
        for factor in (4, 8, 16, 32):
            width = factor * c
            self.reduce.append(
                nn.Sequential(
                    _conv(width // 2, width // 2, sat=True),
                    _conv(width // 2, width, stride=2, sat=True),
                    _stack(width, resnet_step * factor // 32),
                )
            )
        channels = [2, 4, 8, 16, 32]
        self.rows = nn.ModuleList()
        self.refine = nn.ModuleList()
        for i, outputs in enumerate(([4, 8, 16, 32], [4, 8, 16], [4, 8], [8])):
            self.rows.append(
                nn.ModuleList(
                    _Aggregate(a * c, b * c, out * c, sat=True) for a, b, out in zip(channels, channels[1:], outputs)
                )
            )
            count = resnet_step // (2 ** (i + 1)) if i < 3 else 0
            self.refine.append(_stack(outputs[-1] * c, count))
            channels = outputs
        self.reduce_out = _conv(8 * c, 4 * c, sat=True)
        self.final = _Aggregate(c, 4 * c, 4 * c, bn=False)
        self.strides, self.out_channels = [1], [4 * c]

    def forward(self, x):
        full = self.stem(x)
        levels = [self.half_scale(full)]
        for layer in self.reduce:
            levels.append(layer(levels[-1]))
        for row, refine in zip(self.rows, self.refine):
            levels = [merge(a, b) for merge, a, b in zip(row, levels, levels[1:])]
            levels[-1] = refine(levels[-1])
        return [self.final(full, self.reduce_out(levels[0]))]
