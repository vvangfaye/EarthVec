"""HRNetV2 backbones (W18 / W32 / W48 + a tiny test variant).

Module names (``conv1``, ``bn1``, ``conv2``, ``bn2``, ``layer1``, ``transition1..3``,
``stage2..4``) follow the official HRNet implementation, so ImageNet checkpoints released by the
HRNet authors (``hrnetv2_w48_imagenet_pretrained.pth``) and the ``backbone.*`` part of HiSup
checkpoints load directly.

The backbone returns the four branch outputs (fine -> coarse) at strides ``[4, 8, 16, 32]``;
the HRNetV2 "concat-upsample" representation is built by :class:`HRNetV2Neck`.
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES

from .base import Backbone

logger = logging.getLogger(__name__)

BN_MOMENTUM = 0.1


def _conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + residual)


BLOCKS = {"BASIC": BasicBlock, "BOTTLENECK": Bottleneck}


class HighResolutionModule(nn.Module):
    """Parallel multi-resolution branches followed by an all-to-all fusion."""

    def __init__(
        self,
        num_branches: int,
        block: type,
        num_blocks: Sequence[int],
        num_inchannels: List[int],
        num_channels: Sequence[int],
        multi_scale_output: bool = True,
        align_corners: Optional[bool] = True,
    ) -> None:
        super().__init__()
        self.num_inchannels = list(num_inchannels)
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.align_corners = align_corners
        self.branches = nn.ModuleList(
            [self._make_one_branch(i, block, num_blocks, num_channels) for i in range(num_branches)]
        )
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)

    def _make_one_branch(self, i: int, block: type, num_blocks: Sequence[int], num_channels: Sequence[int]) -> nn.Sequential:
        downsample = None
        if self.num_inchannels[i] != num_channels[i] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.num_inchannels[i], num_channels[i] * block.expansion, 1, 1, bias=False),
                nn.BatchNorm2d(num_channels[i] * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(self.num_inchannels[i], num_channels[i], 1, downsample)]
        self.num_inchannels[i] = num_channels[i] * block.expansion
        for _ in range(1, num_blocks[i]):
            layers.append(block(self.num_inchannels[i], num_channels[i]))
        return nn.Sequential(*layers)

    def _make_fuse_layers(self) -> Optional[nn.ModuleList]:
        if self.num_branches == 1:
            return None
        nb, cin = self.num_branches, self.num_inchannels
        fuse_layers = []
        for i in range(nb if self.multi_scale_output else 1):
            layer: List[Optional[nn.Module]] = []
            for j in range(nb):
                if j > i:
                    layer.append(
                        nn.Sequential(nn.Conv2d(cin[j], cin[i], 1, 1, 0, bias=False), nn.BatchNorm2d(cin[i], momentum=BN_MOMENTUM))
                    )
                elif j == i:
                    layer.append(None)
                else:
                    convs = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            convs.append(
                                nn.Sequential(
                                    nn.Conv2d(cin[j], cin[i], 3, 2, 1, bias=False), nn.BatchNorm2d(cin[i], momentum=BN_MOMENTUM)
                                )
                            )
                        else:
                            convs.append(
                                nn.Sequential(
                                    nn.Conv2d(cin[j], cin[j], 3, 2, 1, bias=False),
                                    nn.BatchNorm2d(cin[j], momentum=BN_MOMENTUM),
                                    nn.ReLU(inplace=True),
                                )
                            )
                    layer.append(nn.Sequential(*convs))
            fuse_layers.append(nn.ModuleList(layer))
        return nn.ModuleList(fuse_layers)

    def forward(self, x: List[Tensor]) -> List[Tensor]:
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        x = [branch(xi) for branch, xi in zip(self.branches, x)]
        out = []
        for i, fuse in enumerate(self.fuse_layers):
            y = x[0] if i == 0 else fuse[0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                elif j > i:
                    y = y + F.interpolate(fuse[j](x[j]), size=x[i].shape[-2:], mode="bilinear", align_corners=self.align_corners)
                else:
                    y = y + fuse[j](x[j])
            out.append(self.relu(y))
        return out


#: Stage specs: (num_modules, num_blocks per branch, block type)
_DEFAULT_STAGES = {"stage2": (1, 4), "stage3": (4, 4), "stage4": (3, 4)}


class HRNetBackbone(Backbone):
    """HRNetV2 feature extractor.

    Args:
        width: channels of the highest-resolution branch (18 / 32 / 48); branch ``k`` has
            ``width * 2**k`` channels.
        in_channels: number of image channels (RGB filters are cycled for ``!= 3``).
        pretrained: load ImageNet weights (``weights_path`` if given, otherwise ``timm`` if
            installed); failures only warn.
        weights_path: optional local checkpoint (official HRNet naming).
        stem_channels / stage1_planes / stage1_blocks / num_modules / num_blocks: architecture
            knobs used to build reduced variants (e.g. ``hrnet_tiny``).
        align_corners: interpolation mode inside fusion layers (HiSup uses ``True``).
    """

    def __init__(
        self,
        width: int = 48,
        in_channels: int = 3,
        pretrained: bool = False,
        weights_path: Optional[str] = None,
        stem_channels: int = 64,
        stage1_planes: int = 64,
        stage1_blocks: int = 4,
        num_modules: Sequence[int] = (1, 4, 3),
        num_blocks: int = 4,
        align_corners: Optional[bool] = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.align_corners = align_corners
        self.conv1 = nn.Conv2d(in_channels, stem_channels, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_channels, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(stem_channels, stem_channels, 3, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(stem_channels, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(Bottleneck, stem_channels, stage1_planes, stage1_blocks)
        pre = [stage1_planes * Bottleneck.expansion]

        self.num_branches = [2, 3, 4]
        chans = [[width * 2**k for k in range(n)] for n in self.num_branches]
        self.transition1 = self._make_transition(pre, chans[0])
        self.stage2, pre = self._make_stage(num_modules[0], 2, num_blocks, chans[0])
        self.transition2 = self._make_transition(pre, chans[1])
        self.stage3, pre = self._make_stage(num_modules[1], 3, num_blocks, chans[1])
        self.transition3 = self._make_transition(pre, chans[2])
        self.stage4, pre = self._make_stage(num_modules[2], 4, num_blocks, chans[2])

        self.out_channels = list(pre)
        self.strides = [4, 8, 16, 32]
        self._init_weights()
        if pretrained or weights_path:
            self.load_pretrained(weights_path)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_layer(block: type, inplanes: int, planes: int, blocks: int) -> nn.Sequential:
        downsample = None
        if inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, 1, 1, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(inplanes, planes, 1, downsample)]
        for _ in range(1, blocks):
            layers.append(block(planes * block.expansion, planes))
        return nn.Sequential(*layers)

    @staticmethod
    def _make_transition(pre: Sequence[int], cur: Sequence[int]) -> nn.ModuleList:
        layers: List[Optional[nn.Module]] = []
        for i in range(len(cur)):
            if i < len(pre):
                if cur[i] != pre[i]:
                    layers.append(
                        nn.Sequential(
                            nn.Conv2d(pre[i], cur[i], 3, 1, 1, bias=False),
                            nn.BatchNorm2d(cur[i], momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                else:
                    layers.append(None)
            else:
                convs = []
                for j in range(i + 1 - len(pre)):
                    cin = pre[-1]
                    cout = cur[i] if j == i - len(pre) else cin
                    convs.append(
                        nn.Sequential(
                            nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout, momentum=BN_MOMENTUM), nn.ReLU(inplace=True)
                        )
                    )
                layers.append(nn.Sequential(*convs))
        return nn.ModuleList(layers)

    def _make_stage(self, n_modules: int, n_branches: int, n_blocks: int, chans: List[int]):
        modules = []
        cin = list(chans)
        for _ in range(n_modules):
            m = HighResolutionModule(n_branches, BasicBlock, [n_blocks] * n_branches, cin, chans, True, self.align_corners)
            modules.append(m)
            cin = m.num_inchannels
        return nn.Sequential(*modules), cin

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------ #
    def load_pretrained(self, weights_path: Optional[str] = None) -> None:
        """Load ImageNet weights (best effort, non-strict)."""
        state: Optional[Dict[str, Tensor]] = None
        try:
            if weights_path:
                state = torch.load(weights_path, map_location="cpu", weights_only=False)
                for key in ("state_dict", "model", "net"):
                    if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                        state = state[key]
            else:
                import timm  # type: ignore

                state = timm.create_model(f"hrnet_w{self.width}", pretrained=True).state_dict()
        except Exception as e:  # pragma: no cover - network / optional dependency
            warnings.warn(f"Could not load HRNet-W{self.width} pretrained weights: {e}")
            return
        self.load_state_dict_flexible(state)

    def load_state_dict_flexible(self, state: Dict[str, Tensor]) -> List[str]:
        """Load matching keys (``module.``/``backbone.`` stripped); adapt ``conv1`` channels.

        Returns the list of model keys that were *not* found in ``state``.
        """
        own = self.state_dict()
        clean: Dict[str, Tensor] = {}
        for k, v in state.items():
            for p in ("module.", "backbone."):
                if k.startswith(p):
                    k = k[len(p):]
            if k not in own:
                continue
            if k == "conv1.weight" and v.shape[1] != own[k].shape[1] and v.shape[0] == own[k].shape[0]:
                cin = own[k].shape[1]
                idx = torch.arange(cin) % v.shape[1]
                v = v[:, idx] * v.shape[1] / cin
            if v.shape == own[k].shape:
                clean[k] = v
        self.load_state_dict(clean, strict=False)
        missing = [k for k in own if k not in clean]
        logger.info("HRNet: loaded %d tensors, %d missing", len(clean), len(missing))
        return missing

    # ------------------------------------------------------------------ #
    def forward(self, x: Tensor) -> List[Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)
        xs = [t(x) if t is not None else x for t in self.transition1]
        ys = self.stage2(xs)
        xs = [
            (t(ys[i]) if i < len(ys) else t(ys[-1])) if t is not None else ys[i] for i, t in enumerate(self.transition2)
        ]
        ys = self.stage3(xs)
        xs = [
            (t(ys[i]) if i < len(ys) else t(ys[-1])) if t is not None else ys[i] for i, t in enumerate(self.transition3)
        ]
        return self.stage4(xs)


class HRNetV2Neck(nn.Module):
    """HRNetV2 representation head: upsample all branches, concat, ``last_layer`` projection.

    ``last_layer`` mirrors the official HRNet/HiSup layout (1x1 conv-BN-ReLU-1x1 conv).
    """

    def __init__(self, in_channels: Sequence[int], out_channels: int = 256, align_corners: Optional[bool] = True) -> None:
        super().__init__()
        c = int(sum(in_channels))
        self.align_corners = align_corners
        self.last_layer = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0),
            nn.BatchNorm2d(c, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, out_channels, 1, 1, 0),
        )
        self.out_channels = out_channels

    def forward(self, feats: List[Tensor]) -> Tensor:
        size = feats[0].shape[-2:]
        ups = [feats[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=self.align_corners) for f in feats[1:]]
        return self.last_layer(torch.cat(ups, dim=1))


def _factory(width: int, **arch):
    def build(pretrained: bool = False, in_channels: int = 3, weights_path: Optional[str] = None, **kw) -> HRNetBackbone:
        cfg = dict(arch)
        cfg.update(kw)
        return HRNetBackbone(width=width, in_channels=in_channels, pretrained=pretrained, weights_path=weights_path, **cfg)

    return build


for _w in (18, 32, 48):
    BACKBONES.register(f"hrnet{_w}", obj=_factory(_w))
BACKBONES.register(
    "hrnet_tiny",
    obj=_factory(8, stem_channels=16, stage1_planes=8, stage1_blocks=1, num_modules=(1, 1, 1), num_blocks=1),
)

__all__ = ["HRNetBackbone", "HRNetV2Neck", "HighResolutionModule", "BasicBlock", "Bottleneck"]
