"""HoliTracer losses (ported from ``earthvec/seg/utils/loss.py`` and ``earthvec/vector/utils/loss.py``)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .contour_tracer import polygon_angles

__all__ = ["SegmentationLoss", "TracerLoss", "dice_loss"]


def dice_loss(logits: Tensor, target: Tensor, ignore_index: int = 255, eps: float = 1.0) -> Tensor:
    """Multi-class soft dice loss (foreground classes only, mean over classes)."""
    num_classes = logits.shape[1]
    valid = (target != ignore_index).unsqueeze(1).to(logits.dtype)
    tgt = target.clone()
    tgt[target == ignore_index] = 0
    onehot = F.one_hot(tgt.long(), num_classes).permute(0, 3, 1, 2).to(logits.dtype)
    prob = logits.softmax(1) * valid
    onehot = onehot * valid
    dims = (0, 2, 3)
    inter = (prob * onehot).sum(dims)
    union = prob.sum(dims) + onehot.sum(dims)
    dice = 1.0 - (2.0 * inter + eps) / (union + eps)
    return dice[1:].mean() if num_classes > 1 else dice.mean()


class SegmentationLoss(nn.Module):
    """Cross entropy (or focal) + optional dice on the semantic mask.

    ``mode="ce"`` reproduces the original HoliTracer training loss.
    """

    def __init__(
        self,
        mode: str = "ce",
        ignore_index: int = 255,
        dice_weight: float = 0.0,
        class_weight: Optional[list] = None,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.5,
    ) -> None:
        super().__init__()
        if mode not in ("ce", "focal"):
            raise ValueError(f"Unknown segmentation loss mode {mode!r}")
        self.mode = mode
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.register_buffer(
            "class_weight", torch.tensor(class_weight, dtype=torch.float32) if class_weight else None, persistent=False
        )

    def forward(self, logits: Tensor, target: Tensor) -> Dict[str, Tensor]:
        target = target.long()
        if logits.shape[-2:] != target.shape[-2:]:
            logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
        ce = F.cross_entropy(logits, target, weight=self.class_weight, ignore_index=self.ignore_index)
        if self.mode == "focal":
            # original "FocalLoss" applied to the mean CE
            pt = torch.exp(-ce)
            ce = -((1 - pt) ** self.focal_gamma) * (-ce * self.focal_alpha)
        out = {"loss_ce": ce}
        total = ce
        if self.dice_weight > 0:
            d = dice_loss(logits, target, self.ignore_index)
            out["loss_dice"] = d
            total = total + self.dice_weight * d
        out["loss"] = total
        return out


class TracerLoss(nn.Module):
    """Offset regression + corner BCE + angle margin loss (``AngleLossWithMask``).

    * regression: smooth-L1 (or L1) between refined points and GT points over valid points;
    * classification: BCE-with-logits on corner labels over valid points;
    * angle: corners are pushed below ``corner_angle`` degrees, non-corners above
      ``noncorner_angle`` degrees (margins on the vertex angles of the refined sequence).

    As in the original, the angle term is computed without gradient (``angle_grad=False``),
    i.e. it is a monitored quantity added to the total; set ``angle_loss_grad=True`` to let it
    back-propagate into the offsets.
    """

    def __init__(
        self,
        weight_regression: float = 1.0,
        weight_classification: float = 1.0,
        weight_angle: float = 1.0,
        corner_angle: float = 135.0,
        noncorner_angle: float = 135.0,
        regression: str = "smooth_l1",
        angle_grad: bool = False,
        angle_loss_grad: bool = False,
    ) -> None:
        super().__init__()
        if regression not in ("smooth_l1", "l1"):
            raise ValueError(f"Unknown regression loss {regression!r}")
        self.weight_regression = weight_regression
        self.weight_classification = weight_classification
        self.weight_angle = weight_angle
        self.corner_thresh = corner_angle / 180.0 * math.pi
        self.noncorner_thresh = noncorner_angle / 180.0 * math.pi
        self.regression = regression
        self.angle_grad = angle_grad  # earlier API
        self.angle_loss_grad = angle_loss_grad

    def forward(
        self, refined: Tensor, gt_points: Tensor, corner_logits: Tensor, corner_gt: Tensor, valid_mask: Tensor
    ) -> Dict[str, Tensor]:
        valid = valid_mask.bool()
        zero = refined.sum() * 0.0
        if valid.sum() == 0:
            return {"loss": zero + corner_logits.sum() * 0.0, "loss_reg": zero, "loss_cls": zero, "loss_angle": zero}
        if self.regression == "smooth_l1":
            reg = F.smooth_l1_loss(refined, gt_points, reduction="none")
        else:
            reg = F.l1_loss(refined, gt_points, reduction="none")
        reg = reg[valid.unsqueeze(-1).expand_as(reg)].mean()
        cls = F.binary_cross_entropy_with_logits(corner_logits, corner_gt.float(), reduction="none")[valid].mean()
        angle = zero
        if self.weight_angle > 0:
            if self.angle_loss_grad or self.angle_grad:
                angles = polygon_angles(refined.float(), valid_mask, 1)
            else:
                with torch.no_grad():
                    angles = polygon_angles(refined, valid_mask, 1)
            c = corner_gt.float()
            term = c * F.relu(angles - self.corner_thresh) + (1 - c) * F.relu(self.noncorner_thresh - angles)
            angle = term[valid].mean()
        total = self.weight_regression * reg + self.weight_classification * cls + self.weight_angle * angle
        return {"loss": total, "loss_reg": reg, "loss_cls": cls, "loss_angle": angle}
