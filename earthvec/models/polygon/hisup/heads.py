"""HiSup network heads (ECA attention, mask / junction / AFM branches, joff, remask refinement).

Layouts mirror the official ``BuildingDetector`` so that pretrained weights map one-to-one.
"""

from __future__ import annotations

from math import log
from typing import Dict

import torch
from torch import Tensor, nn


def make_conv(dim_in: int, dim_hid: int, dim_out: int) -> nn.Sequential:
    """Three 3x3 conv-BN-ReLU layers (``BuildingDetector._make_conv``)."""
    return nn.Sequential(
        nn.Conv2d(dim_in, dim_hid, 3, padding=1),
        nn.BatchNorm2d(dim_hid),
        nn.ReLU(inplace=True),
        nn.Conv2d(dim_hid, dim_hid, 3, padding=1),
        nn.BatchNorm2d(dim_hid),
        nn.ReLU(inplace=True),
        nn.Conv2d(dim_hid, dim_out, 3, padding=1),
        nn.BatchNorm2d(dim_out),
        nn.ReLU(inplace=True),
    )


def make_predictor(dim_in: int, dim_out: int) -> nn.Sequential:
    """3x3 conv -> ReLU -> 1x1 conv (``BuildingDetector._make_predictor`` / ``MultitaskHead``)."""
    m = int(dim_in / 4)
    return nn.Sequential(nn.Conv2d(dim_in, m, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(m, dim_out, 1))


class ECA(nn.Module):
    """Efficient channel attention guided by the AFM feature (``x1``) applied to ``x2``."""

    def __init__(self, channel: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((log(channel, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=int(k / 2), bias=False)
        self.sigmoid = nn.Sigmoid()
        self.out_conv = nn.Sequential(nn.Conv2d(channel, channel, 1, bias=False), nn.BatchNorm2d(channel), nn.ReLU(inplace=True))

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        y = self.avg_pool(x1 + x2)  # [B, C, 1, 1]
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # [B, 1, C]
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))  # [B, C, 1, 1]
        return self.out_conv(x2 * y)


class HiSupHead(nn.Module):
    """Hierarchical-supervision heads on a shared feature map ``[B, C, h, w]``.

    Outputs (all at the feature resolution): ``mask_logits`` (2), ``jloc_logits`` (3: bg /
    concave / convex), ``afm`` (2) and ``remask_logits`` (2).
    """

    def __init__(self, dim_in: int = 256) -> None:
        super().__init__()
        self.mask_head = make_conv(dim_in, dim_in, dim_in)
        self.jloc_head = make_conv(dim_in, dim_in, dim_in)
        self.afm_head = make_conv(dim_in, dim_in, dim_in)
        self.a2m_att = ECA(dim_in)
        self.a2j_att = ECA(dim_in)
        self.mask_predictor = make_predictor(dim_in, 2)
        self.jloc_predictor = make_predictor(dim_in, 3)
        self.afm_predictor = make_predictor(dim_in, 2)
        self.refuse_conv = make_conv(2, dim_in // 2, dim_in)
        self.final_conv = make_conv(dim_in * 2, dim_in, 2)

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        mask_feature = self.mask_head(features)
        jloc_feature = self.jloc_head(features)
        afm_feature = self.afm_head(features)
        mask_att = self.a2m_att(afm_feature, mask_feature)
        jloc_att = self.a2j_att(afm_feature, jloc_feature)
        mask_pred = self.mask_predictor(mask_feature + mask_att)
        jloc_pred = self.jloc_predictor(jloc_feature + jloc_att)
        afm_pred = self.afm_predictor(afm_feature)
        afm_conv = self.refuse_conv(afm_pred)
        remask_pred = self.final_conv(torch.cat((features, afm_conv), dim=1))
        return {"mask_logits": mask_pred, "remask_logits": remask_pred, "jloc_logits": jloc_pred, "afm": afm_pred}


__all__ = ["ECA", "HiSupHead", "make_conv", "make_predictor"]
