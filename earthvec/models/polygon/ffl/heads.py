"""Segmentation and frame-field heads of Frame Field Learning (port of ``model.py``)."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn


class SegHead(nn.Module):
    """``conv3x3 -> BN -> ELU -> conv1x1`` producing seg *logits* (interior, edge[, vertex])."""

    def __init__(self, in_channels: int, num_classes: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ELU(),
            nn.Conv2d(in_channels, num_classes, 1),
        )
        self.num_classes = num_classes

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CrossfieldHead(nn.Module):
    """Frame-field head consuming backbone features concatenated with the *detached* seg.

    Output: ``2 * tanh(.)`` → ``(Re c0, Im c0, Re c2, Im c2)`` in ``[-2, 2]`` (as official).
    """

    def __init__(self, in_channels: int, seg_channels: int = 0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + seg_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ELU(),
            nn.Conv2d(in_channels, 4, 1),
        )
        self.seg_channels = seg_channels

    def forward(self, feats: Tensor, seg: Tensor = None) -> Tensor:
        if self.seg_channels and seg is not None:
            feats = torch.cat([feats, seg.detach()], dim=1)
        return 2.0 * torch.tanh(self.block(feats))


class FFLHeads(nn.Module):
    """Joint heads: returns ``(seg_probs, crossfield)``; either may be ``None`` if disabled."""

    def __init__(self, in_channels: int, seg_channels: int = 2, compute_crossfield: bool = True) -> None:
        super().__init__()
        self.seg_head = SegHead(in_channels, seg_channels) if seg_channels > 0 else None
        self.crossfield_head = CrossfieldHead(in_channels, seg_channels) if compute_crossfield else None

    def forward(self, feats: Tensor) -> Tuple[Tensor, Tensor]:
        seg = torch.sigmoid(self.seg_head(feats)) if self.seg_head is not None else None
        cf = self.crossfield_head(feats, seg) if self.crossfield_head is not None else None
        return seg, cf


__all__ = ["SegHead", "CrossfieldHead", "FFLHeads"]
