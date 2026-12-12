"""Segmentation + polygonization baseline (``seg_polygon``).

A U-Net style semantic segmentation network whose mask is converted into (optionally
right-angle regularised) polygons. It is the simplest reference vectorizer and a handy
template for new methods.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder
from earthvec.postprocess.polygonize import MaskPolygonizer


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    """Soft Dice loss for multi-class logits ``[B, K, H, W]`` and labels ``[B, H, W]``."""
    probs = logits.softmax(1)
    onehot = F.one_hot(target.clamp(min=0), probs.shape[1]).permute(0, 3, 1, 2).float()
    valid = (target >= 0).unsqueeze(1).float()
    probs, onehot = probs * valid, onehot * valid
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps))[1:].mean()


@MODELS.register("seg_polygon")
class SegPolygonVectorizer(BasePolygonVectorizer):
    """Backbone + U-Net decoder + per-pixel classifier, decoded by :class:`MaskPolygonizer`.

    Parameters
    ----------
    num_classes:
        Number of classes including background (``2`` for building/background).
    regularize:
        Apply right-angle regularisation to building polygons.
    """

    default_encoder = "mask"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet34",
        num_classes: int = 2,
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: tuple = (256, 128, 64),
        dice_weight: float = 0.5,
        threshold: float = 0.5,
        min_area: float = 10.0,
        simplify_tolerance: float = 1.0,
        regularize: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        cfg.setdefault("pretrained", pretrained)
        cfg.setdefault("in_channels", in_channels)
        self.backbone = build_backbone(cfg)
        self.decoder = UNetDecoder(self.backbone.out_channels, self.backbone.strides, decoder_channels, 64, 1)
        self.head = nn.Conv2d(64, num_classes, 1)
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.polygonizers = [
            MaskPolygonizer(threshold, min_area, simplify_tolerance, regularize, category_id=c) for c in range(1, num_classes)
        ]

    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        feats = self.backbone(image)
        x = self.decoder(feats)
        logits = self.head(x)
        if logits.shape[-2:] != image.shape[-2:]:
            logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return {"seg_logits": logits}

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        logits = outputs["seg_logits"]
        target = batch["mask"].long()
        valid = target != -1
        if self.num_classes == 2:
            target = torch.where(valid, (target > 0).long(), -1)
        ce = F.cross_entropy(logits, target, ignore_index=-1, reduction="sum") / valid.sum().clamp_min(1)
        dl = dice_loss(logits, target) if self.dice_weight > 0 else logits.new_zeros(())
        return {"loss_ce": ce, "loss_dice": dl, "loss": ce + self.dice_weight * dl}

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        probs = outputs["seg_logits"].float().softmax(1).cpu().numpy()
        B, _, H, W = probs.shape
        metas = batch_metas(batch, B, H, W)
        results = []
        for b in range(B):
            vc = VectorCollection([], metas[b])
            for c, poly in enumerate(self.polygonizers, start=1):
                vc.extend(poly(probs[b, c]).features)
            results.append(vc)
        return results


__all__ = ["SegPolygonVectorizer", "dice_loss"]
