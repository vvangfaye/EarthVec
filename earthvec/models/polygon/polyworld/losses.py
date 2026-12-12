"""Loss functions for PolyWorld."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "vertex": 1.0,
    "offset": 1.0,
    "seg": 1.0,
    "perm": 1.0,
    "refine": 0.25,
    "angle": 0.0,
    "smooth": 0.0,
}


def vertex_focal_loss(
    logits: Tensor,
    target: Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    valid_mask: Optional[Tensor] = None,
) -> Tensor:
    """CornerNet / CenterNet focal loss for Gaussian or binary vertex heatmaps."""
    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos_inds = target >= (1.0 - 1e-4)
    neg_inds = ~pos_inds

    pos_loss = -torch.log(probs) * (1.0 - probs).pow(alpha) * pos_inds.float()
    neg_weight = (1.0 - target).clamp(min=0.0).pow(beta)
    neg_loss = -torch.log(1.0 - probs) * probs.pow(alpha) * neg_weight * neg_inds.float()

    if valid_mask is not None:
        pos_inds = pos_inds & valid_mask
        pos_loss = pos_loss.masked_fill(~valid_mask, 0)
        neg_loss = neg_loss.masked_fill(~valid_mask, 0)
        area = valid_mask.sum().clamp_min(1)
    else:
        area = logits.numel()
    pos_count = pos_inds.float().sum()
    denom = torch.where(pos_count > 0.0, pos_count, area)
    return (pos_loss.sum() + neg_loss.sum()) / denom


def _regularizers(points, truth, successor, valid):
    """Match turn angles and penalize changes in the offset along each GT ring."""
    def edges(x):
        return x.gather(1, successor[..., None].expand_as(x)) - x

    def turns(edge):
        unit = F.normalize(edge.float(), dim=-1, eps=1e-6)
        return (unit * unit.gather(1, successor[..., None].expand_as(unit))).sum(-1)

    pred, target = edges(points), edges(truth)
    angle = (turns(pred) - turns(target)).abs()
    smooth = (pred - target).abs().mean(-1)
    count = valid.sum().clamp_min(1)
    return angle.masked_fill(~valid, 0).sum() / count, smooth.masked_fill(~valid, 0).sum() / count


class PolyWorldLoss(nn.Module):
    """Combined training loss for PolyWorld.

    Combines:

    * ``loss_vertex``: focal loss on dense vertex heatmap logits;
    * ``loss_offset``: masked L1 loss on sub-cell vertex offsets;
    * ``loss_seg``: auxiliary building segmentation cross-entropy loss;
    * ``loss_perm``: negative log-likelihood on Sinkhorn log-permutation matrix;
    * ``loss_refine``: masked L1 loss on GNN-refined vertex coordinates.
    * ``loss_angle`` and ``loss_smooth``: optional turn and offset regularizers.
    """

    def __init__(self, loss_weights: Optional[Mapping[str, float]] = None, target_stride: Optional[int] = None) -> None:
        super().__init__()
        self.target_stride = target_stride
        self.loss_weights = dict(DEFAULT_LOSS_WEIGHTS)
        if loss_weights:
            self.loss_weights.update({k: float(v) for k, v in loss_weights.items()})

    def forward(
        self,
        outputs: Dict[str, Tensor],
        match_outputs: Dict[str, Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, Tensor]:
        """Compute individual loss terms and their weighted sum ``"loss"``."""
        device = outputs["vertex_logits"].device

        v_logits = outputs["vertex_logits"]
        gt_heatmap = batch["vertex_heatmap"].to(v_logits)
        gt_vertices = batch["gt_vertices"].to(device=device, dtype=v_logits.dtype)
        gt_perm = batch["gt_perm"].to(device=device, dtype=torch.long)
        gt_valid = batch["gt_valid"].to(device=device, dtype=v_logits.dtype)

        if v_logits.shape[-2:] != gt_heatmap.shape[-2:]:
            v_logits = F.interpolate(v_logits, size=gt_heatmap.shape[-2:], mode="bilinear", align_corners=False)
        gt_mask = batch.get("mask")
        grid_valid = None
        if gt_mask is not None:
            gt_mask = gt_mask.to(device=device, dtype=torch.long)
            valid_pixels = gt_mask != -1
            # Discard cells overlapping ignored pixels. With a known stride, keep
            # partial last cells aligned with the encoder even for odd image sizes.
            ignored = (~valid_pixels[:, None]).float()
            if self.target_stride is None:
                ignored = F.adaptive_max_pool2d(ignored, gt_heatmap.shape[-2:])
            elif self.target_stride > 1:
                ignored = F.max_pool2d(ignored, self.target_stride, ceil_mode=True)
            grid_valid = ignored == 0
        loss_vertex = vertex_focal_loss(v_logits.float(), gt_heatmap, valid_mask=grid_valid)
        loss_offset = loss_seg = v_logits.float().sum() * 0
        if "vertex_offset" in outputs:
            v_offset = outputs["vertex_offset"]
            gt_offset = batch["vertex_offset"].to(v_offset)
            if v_offset.shape[-2:] != gt_offset.shape[-2:]:
                v_offset = F.interpolate(v_offset, size=gt_offset.shape[-2:], mode="bilinear", align_corners=False)
            off_mask = batch["vertex_mask"].to(v_offset).expand_as(v_offset)
            if grid_valid is not None:
                off_mask = off_mask * grid_valid
            error = F.l1_loss(v_offset, gt_offset, reduction="none")
            loss_offset = (error * off_mask).sum() / off_mask.sum().clamp_min(1)

        if "seg_logits" in outputs:
            if gt_mask is None:
                raise KeyError("PolyWorld segmentation supervision requires a mask")
            seg_logits = outputs["seg_logits"]
            if seg_logits.shape[-2:] != gt_mask.shape[-2:]:
                seg_logits = F.interpolate(seg_logits, size=gt_mask.shape[-2:], mode="bilinear", align_corners=False)
            labels = torch.where(valid_pixels, (gt_mask > 0).long(), -1)
            loss_seg = F.cross_entropy(seg_logits, labels, ignore_index=-1, reduction="sum")
            loss_seg = loss_seg / valid_pixels.sum().clamp_min(1)

        log_perm = match_outputs["log_perm"]
        refined_coords = match_outputs["refined_coords"]
        bsz, num_v, _ = log_perm.shape
        valid_sum = gt_valid.sum().clamp(min=1.0)

        if num_v > 0:
            # Exclude padded sentinels before gathering to avoid undefined log(0) gradients.
            valid = gt_valid.bool()
            safe_perm = torch.where(valid, gt_perm, torch.arange(num_v, device=device)[None])
            nll = -log_perm.gather(-1, safe_perm.unsqueeze(-1)).squeeze(-1)
            loss_perm = torch.where(valid, nll, 0.0).sum() / valid_sum

            coord_err = F.l1_loss(refined_coords, gt_vertices, reduction="none").sum(dim=-1)
            loss_refine = (coord_err * gt_valid).sum() / (2.0 * valid_sum)
        else:
            zero = v_logits.sum() * 0.0
            loss_perm = zero
            loss_refine = zero

        w = self.loss_weights
        angle = smooth = v_logits.float().sum() * 0
        if num_v and (w["angle"] or w["smooth"]):
            angle, smooth = _regularizers(refined_coords, gt_vertices, safe_perm, valid)
        total = (
            w["angle"] * angle + w["smooth"] * smooth
            + w["vertex"] * loss_vertex
            + w["offset"] * loss_offset
            + w["seg"] * loss_seg
            + w["perm"] * loss_perm
            + w["refine"] * loss_refine
        )

        return {
            "loss_vertex": loss_vertex,
            "loss_offset": loss_offset,
            "loss_seg": loss_seg,
            "loss_perm": loss_perm,
            "loss_refine": loss_refine,
            "loss_angle": angle,
            "loss_smooth": smooth,
            "loss": total,
        }


__all__ = ["DEFAULT_LOSS_WEIGHTS", "PolyWorldLoss", "vertex_focal_loss"]
