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
}


def vertex_focal_loss(
    logits: Tensor,
    target: Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> Tensor:
    """CornerNet / CenterNet focal loss for Gaussian or binary vertex heatmaps."""
    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos_inds = target >= (1.0 - 1e-4)
    neg_inds = ~pos_inds

    pos_loss = -torch.log(probs) * (1.0 - probs).pow(alpha) * pos_inds.float()
    neg_weight = (1.0 - target).clamp(min=0.0).pow(beta)
    neg_loss = -torch.log(1.0 - probs) * probs.pow(alpha) * neg_weight * neg_inds.float()

    pos_count = pos_inds.float().sum()
    denom = torch.where(pos_count > 0.0, pos_count, logits.new_tensor(float(logits.numel())))
    return (pos_loss.sum() + neg_loss.sum()) / denom


class PolyWorldLoss(nn.Module):
    """Combined training loss for PolyWorld.

    Combines:

    * ``loss_vertex``: focal loss on dense vertex heatmap logits;
    * ``loss_offset``: masked L1 loss on sub-cell vertex offsets;
    * ``loss_seg``: auxiliary building segmentation cross-entropy loss;
    * ``loss_perm``: negative log-likelihood on Sinkhorn log-permutation matrix;
    * ``loss_refine``: masked L1 loss on GNN-refined vertex coordinates.
    """

    def __init__(self, loss_weights: Optional[Mapping[str, float]] = None) -> None:
        super().__init__()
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
        v_offset = outputs["vertex_offset"]
        seg_logits = outputs["seg_logits"]

        gt_heatmap = batch["vertex_heatmap"].to(device=device, dtype=v_logits.dtype)
        gt_offset = batch["vertex_offset"].to(device=device, dtype=v_offset.dtype)
        gt_vmask = batch["vertex_mask"].to(device=device, dtype=v_offset.dtype)
        gt_mask = batch["mask"].to(device=device, dtype=torch.long)
        gt_vertices = batch["gt_vertices"].to(device=device, dtype=v_logits.dtype)
        gt_perm = batch["gt_perm"].to(device=device, dtype=torch.long)
        gt_valid = batch["gt_valid"].to(device=device, dtype=v_logits.dtype)

        if v_logits.shape[-2:] != gt_heatmap.shape[-2:]:
            v_logits = F.interpolate(v_logits, size=gt_heatmap.shape[-2:], mode="bilinear", align_corners=False)
        if v_offset.shape[-2:] != gt_offset.shape[-2:]:
            v_offset = F.interpolate(v_offset, size=gt_offset.shape[-2:], mode="bilinear", align_corners=False)
        if seg_logits.shape[-2:] != gt_mask.shape[-2:]:
            seg_logits = F.interpolate(seg_logits, size=gt_mask.shape[-2:], mode="bilinear", align_corners=False)

        loss_vertex = vertex_focal_loss(v_logits, gt_heatmap)

        off_mask = gt_vmask.expand_as(v_offset)
        loss_offset = (F.l1_loss(v_offset, gt_offset, reduction="none") * off_mask).sum() / off_mask.sum().clamp(
            min=1.0
        )

        loss_seg = F.cross_entropy(seg_logits, (gt_mask > 0).long(), ignore_index=-1)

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
        total = (
            w["vertex"] * loss_vertex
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
            "loss": total,
        }


__all__ = ["DEFAULT_LOSS_WEIGHTS", "PolyWorldLoss", "vertex_focal_loss"]
