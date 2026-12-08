"""CenterlineVec: centreline segmentation + orientation field + junction heatmap baseline.

The network predicts, at input resolution,

* ``centerline_logits`` ``[B,1,H,W]`` – road centreline (stroke) probability,
* ``direction`` ``[B,2,H,W]`` – period-free orientation ``(cos 2θ, sin 2θ)`` (``tanh``),
* ``junction_logits`` ``[B,1,H,W]`` – junction / end-point heatmap.

Post-processing (:class:`~earthvec.postprocess.line_extract.CenterlineExtractor`) skeletonises
the probability map, builds a topological graph, prunes spurs, bridges gaps consistently with
the orientation field and simplifies the graph while keeping junctions fixed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES, MODELS
from earthvec.core.structures import VectorCollection
from earthvec.models.base import BaseLineVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder, conv_bn_relu
from earthvec.postprocess.line_extract import CenterlineExtractor

from . import encoders as _encoders  # noqa: F401  (registers the "centerline"/"graph" encoders)


# ============================================================================ #
# shared building blocks (also used by GraphVec)
# ============================================================================ #
def build_line_backbone(backbone: Union[str, Dict[str, Any]], pretrained: bool, in_channels: int) -> nn.Module:
    """Build a backbone from a name or config dict, filling ``pretrained`` / ``in_channels``."""
    import earthvec.models.backbones  # noqa: F401  (registers backbones)

    cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
    cfg.setdefault("pretrained", pretrained)
    cfg.setdefault("in_channels", in_channels)
    return BACKBONES.build(cfg)


def make_head(cin: int, cout: int, hidden: int = 64, bias_init: Optional[float] = None) -> nn.Sequential:
    head = nn.Sequential(conv_bn_relu(cin, hidden), nn.Conv2d(hidden, cout, 1))
    if bias_init is not None:
        nn.init.constant_(head[-1].bias, bias_init)
    return head


class DenseLineNet(nn.Module):
    """Backbone + U-Net decoder producing a stride-1 feature map."""

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet34",
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64),
        feat_channels: int = 64,
    ) -> None:
        super().__init__()
        self.backbone = build_line_backbone(backbone, pretrained, in_channels)
        self.decoder = UNetDecoder(
            self.backbone.out_channels, self.backbone.strides, decoder_channels, feat_channels, final_stride=1
        )
        self.out_channels = feat_channels

    def forward(self, x: Tensor) -> Tensor:
        f = self.decoder(self.backbone(x))
        if f.shape[-2:] != x.shape[-2:]:
            f = F.interpolate(f, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return f


def soft_dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    return (1 - (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def _soft_erode(x: Tensor) -> Tensor:
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_dilate(x: Tensor) -> Tensor:
    return F.max_pool2d(x, 3, 1, 1)


def soft_skeleton(x: Tensor, iters: int = 5) -> Tensor:
    """Differentiable soft skeleton (Shit et al., clDice, CVPR 2021)."""
    skel = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logits: Tensor, target: Tensor, iters: int = 5, eps: float = 1.0) -> Tensor:
    """clDice: harmonic mean of topology precision and sensitivity (1 - clDice)."""
    p = torch.sigmoid(logits)
    sp, st = soft_skeleton(p, iters), soft_skeleton(target, iters)
    tprec = ((sp * target).flatten(1).sum(1) + eps) / (sp.flatten(1).sum(1) + eps)
    tsens = ((st * p).flatten(1).sum(1) + eps) / (st.flatten(1).sum(1) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def heatmap_focal_loss(logits: Tensor, target: Tensor, alpha: float = 2.0, beta: float = 4.0) -> Tensor:
    """CenterNet penalty-reduced focal loss for Gaussian heatmaps (peaks == 1)."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.999).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p**alpha * (1 - target) ** beta * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def masked_direction_loss(pred: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-6) -> Dict[str, Tensor]:
    """Masked L1 and cosine losses between orientation fields ``[B,2,H,W]``."""
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    l1 = ((pred - target).abs().sum(1, keepdim=True) * m).sum() / (2 * denom)
    cos = F.cosine_similarity(pred, target, dim=1, eps=eps).unsqueeze(1)
    cos_loss = ((1 - cos) * m).sum() / denom
    return {"l1": l1, "cos": cos_loss}


# ============================================================================ #
# model
# ============================================================================ #
@MODELS.register("centerline_vec")
class CenterlineVec(BaseLineVectorizer):
    """Single-stage centreline + orientation + junction network for road / line extraction.

    Parameters
    ----------
    backbone, pretrained, in_channels:
        Backbone spec (any registered backbone producing features at strides 4..32).
    loss_weights:
        Overrides of ``{"bce", "dice", "cldice", "direction_l1", "direction_cos", "junction"}``.
    pos_weight:
        Positive class weight of the centreline BCE (roads are sparse).
    use_cldice:
        Add the clDice (skeleton recall/precision) term.
    junction_loss:
        ``"focal"`` (CenterNet) or ``"bce"``.
    postprocess:
        Keyword arguments of :class:`CenterlineExtractor`.
    """

    default_encoder = "centerline"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet34",
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64),
        feat_channels: int = 64,
        loss_weights: Optional[Dict[str, float]] = None,
        pos_weight: float = 1.0,
        use_cldice: bool = False,
        cldice_iters: int = 5,
        junction_loss: str = "focal",
        postprocess: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.net = DenseLineNet(backbone, pretrained, in_channels, decoder_channels, feat_channels)
        c = self.net.out_channels
        self.centerline_head = make_head(c, 1, c, bias_init=-2.0)
        self.direction_head = make_head(c, 2, c)
        self.junction_head = make_head(c, 1, c, bias_init=-2.19)
        self.loss_weights = {
            "bce": 1.0,
            "dice": 1.0,
            "cldice": 0.5 if use_cldice else 0.0,
            "direction_l1": 1.0,
            "direction_cos": 0.5,
            "junction": 1.0,
        }
        self.loss_weights.update(loss_weights or {})
        self.pos_weight = float(pos_weight)
        self.cldice_iters = int(cldice_iters)
        if junction_loss not in ("focal", "bce"):
            raise ValueError("junction_loss must be 'focal' or 'bce'")
        self.junction_loss = junction_loss
        self.extractor = CenterlineExtractor(**(postprocess or {}))

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        f = self.net(image)
        return {
            "centerline_logits": self.centerline_head(f),
            "direction": torch.tanh(self.direction_head(f)),
            "junction_logits": self.junction_head(f),
        }

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        w = self.loss_weights
        logits = outputs["centerline_logits"]
        target = batch["centerline"].to(logits).reshape(logits.shape)
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        losses: Dict[str, Tensor] = {
            "loss_bce": F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw),
            "loss_dice": soft_dice_loss(logits, target),
        }
        if w.get("cldice", 0) > 0:
            losses["loss_cldice"] = cldice_loss(logits, target, self.cldice_iters)
        if "direction" in batch and "direction" in outputs:
            mask = batch.get("direction_mask", target).to(logits)
            d = masked_direction_loss(outputs["direction"], batch["direction"].to(logits), mask)
            losses["loss_direction_l1"] = d["l1"]
            losses["loss_direction_cos"] = d["cos"]
        if "junction" in batch and "junction_logits" in outputs:
            jl = outputs["junction_logits"]
            jt = batch["junction"].to(jl).reshape(jl.shape)
            if self.junction_loss == "focal":
                losses["loss_junction"] = heatmap_focal_loss(jl, jt)
            else:
                losses["loss_junction"] = F.binary_cross_entropy_with_logits(jl, jt)
        total = logits.new_zeros(())
        for k, v in losses.items():
            total = total + w.get(k[5:], 1.0) * v
        losses["loss"] = total
        return losses

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        prob = torch.sigmoid(outputs["centerline_logits"].float())
        B, _, H, W = prob.shape
        metas = batch_metas(batch, B, H, W)
        direction = outputs.get("direction")
        junction = outputs.get("junction_logits")
        results: List[VectorCollection] = []
        for b in range(B):
            results.append(
                self.extractor(
                    prob[b, 0].cpu().numpy(),
                    None if direction is None else direction[b].float().cpu().numpy(),
                    None if junction is None else torch.sigmoid(junction[b, 0].float()).cpu().numpy(),
                    meta=metas[b],
                )
            )
        return results


__all__ = [
    "CenterlineVec",
    "DenseLineNet",
    "build_line_backbone",
    "make_head",
    "soft_dice_loss",
    "soft_skeleton",
    "cldice_loss",
    "heatmap_focal_loss",
    "masked_direction_loss",
]
