"""Matched polygon, box and corner supervision, optionally at every decoder layer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .matcher import PolygonHungarianMatcher, batch_targets, generalized_box_iou, polygon_boxes


class PolyBuildingLoss(nn.Module):
    def __init__(self, matcher: PolygonHungarianMatcher | None = None, background_weight: float = 0.1,
                 loss_weights: dict[str, float] | None = None, deformable=False, training_phase=2) -> None:
        super().__init__()
        if background_weight <= 0:
            raise ValueError("background_weight must be positive")
        if training_phase not in (1, 2):
            raise ValueError("training_phase must be 1 or 2")
        self.training_phase = training_phase
        self.deformable = deformable
        self.register_buffer("class_weights", torch.tensor([background_weight, 1.0]))
        self.loss_weights = {"class": 2.0 if deformable else 1.0, "coords": 5.0, "corner": 1.0,
                             "bbox": 5.0, "giou": 2.0}
        self.loss_weights.update(loss_weights or {})
        if matcher is None and deformable:
            matcher = PolygonHungarianMatcher(cost_class=2, cost_coords=0, cost_bbox=5, cost_giou=2, focal=True)
        self.matcher = matcher if matcher is not None else PolygonHungarianMatcher()

    def forward(self, outputs, batch: dict) -> dict[str, Tensor]:
        targets = batch_targets(batch, outputs)
        losses = self._layer(outputs, targets)
        for i, auxiliary in enumerate(outputs.get("aux_outputs", ())):
            layer = self._layer(auxiliary, targets)
            losses["loss"] = losses["loss"] + layer.pop("loss")
            losses.update({f"{k}_aux_{i}": v for k, v in layer.items()})
        return losses

    def _layer(self, outputs, targets):
        logits = outputs["class_logits"]
        labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        coordinate_loss = outputs["poly_coords"].float().sum() * 0
        corner_loss = outputs["corner_logits"].float().sum() * 0
        if self.deformable:
            box_loss = giou_loss = outputs["pred_boxes"].float().sum() * 0
        count = logits.new_zeros((), dtype=torch.float32)
        for i, (queries, objects, shifts) in enumerate(self.matcher(outputs, targets)):
            if not len(queries):
                continue
            labels[i, queries] = 1
            target = targets[i]
            n = target["poly_coords"].shape[1]
            slots = (torch.arange(n, device=logits.device) + shifts[:, None]) % n
            idx = objects[:, None], slots
            valid = target["vertex_valid"][idx]
            coords = target["poly_coords"][idx].masked_fill(~valid[..., None], 0)
            corners = target["corner_targets"][idx].masked_fill(~valid, 0)
            if self.training_phase == 1:
                # All samples on matched polygons are positives before corner refinement.
                corners = torch.ones_like(corners)
            error = (outputs["poly_coords"][i, queries] - coords).abs()
            coordinate_loss = coordinate_loss + error.masked_fill(~valid[..., None], 0).float().sum()
            error = F.binary_cross_entropy_with_logits(outputs["corner_logits"][i, queries], corners, reduction="none")
            corner_loss = corner_loss + error.masked_fill(~valid, 0).float().sum()
            count = count + valid.sum()
            if self.deformable:
                boxes = outputs["pred_boxes"][i, queries].float()
                expected = polygon_boxes(coords.float(), valid)
                box_loss = box_loss + (boxes - expected).abs().sum()
                giou_loss = giou_loss + (1 - generalized_box_iou(boxes, expected).diagonal()).sum()

        if self.deformable:
            matched = labels.sum().clamp_min(1)
            ce = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
            alpha = torch.where(labels.bool(), 0.25, 0.75)
            losses = {
                "loss_class": (alpha * (1 - torch.exp(-ce)).square() * ce).sum() / matched,
                "loss_bbox": box_loss / matched,
                "loss_giou": giou_loss / matched,
                "loss_coords": coordinate_loss / matched,
                "loss_corner": corner_loss / matched,
            }
        else:
            losses = {
                "loss_class": F.cross_entropy(logits.transpose(1, 2), labels, weight=self.class_weights.to(logits)),
                "loss_coords": coordinate_loss / (2 * count.clamp_min(1)),
                "loss_corner": corner_loss / count.clamp_min(1),
            }
        losses["loss"] = sum(self.loss_weights[key[5:]] * value for key, value in losses.items())
        return losses


__all__ = ["PolyBuildingLoss"]
