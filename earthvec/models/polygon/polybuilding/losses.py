"""Matched polygon, box and corner supervision, optionally at every decoder layer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .matcher import (
    PolygonHungarianMatcher,
    batch_targets,
    box_targets,
    generalized_box_iou,
    pad_targets,
    polygon_boxes,
)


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
        logits = outputs["class_logits"]
        if not logits.size(0):
            # Preserve a differentiable zero for each head, even with no images.
            batch = {
                "poly_coords": outputs["poly_coords"][:, :0],
                "corner_targets": outputs["corner_logits"][:, :0],
                "vertex_valid": outputs["corner_logits"][:, :0],
                "poly_valid": logits[:, :0, 0],
            }
        padded = pad_targets(batch, logits.device)
        # Custom matchers keep the public per-image interface. The paper matcher
        # can reuse the same padded target boxes for final and auxiliary layers.
        if type(self.matcher) is PolygonHungarianMatcher and not self.matcher.cost_coords:
            boxes = box_targets(padded)
            targets = None
        else:
            boxes = None
            targets = batch_targets(batch, outputs, padded=padded)
        losses = self._layer(outputs, padded, targets, boxes)
        for i, auxiliary in enumerate(outputs.get("aux_outputs", ())):
            layer = self._layer(auxiliary, padded, targets, boxes)
            losses["loss"] = losses["loss"] + layer.pop("loss")
            losses.update({f"{k}_aux_{i}": v for k, v in layer.items()})
        return losses

    def _layer(self, outputs, padded, targets, box_data):
        logits = outputs["class_logits"]
        labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        if box_data is not None:
            indices, _ = self.matcher.match_boxes(outputs, *box_data)
            images, queries, objects = indices.unbind()
            # Canonical order, no cyclic shifts.
            idx = images, objects
        else:
            matches = self.matcher(outputs, targets)
            if matches:
                queries, objects, shifts = (torch.cat(parts) for parts in zip(*matches))
                images = torch.cat([torch.full_like(q, i) for i, (q, _, _) in enumerate(matches)])
            else:
                images = queries = objects = shifts = labels.new_empty(0)
            n = outputs["poly_coords"].size(2)
            slots = (torch.arange(n, device=logits.device) + shifts[:, None]) % n
            idx = images[:, None], objects[:, None], slots

        labels[images, queries] = 1
        valid = padded["vertex_valid"][idx]
        coords = padded["poly_coords"][idx].masked_fill(~valid[..., None], 0)
        corners = padded["corner_targets"][idx].masked_fill(~valid, 0)
        if self.training_phase == 1:
            corners = torch.ones_like(corners)
        count = valid.sum().clamp_min(1)
        error = (outputs["poly_coords"][images, queries] - coords).abs()
        coordinate_loss = error.masked_fill(~valid[..., None], 0).float().sum()
        error = F.binary_cross_entropy_with_logits(outputs["corner_logits"][images, queries], corners, reduction="none")
        corner_loss = error.masked_fill(~valid, 0).float().sum()

        if self.deformable:
            matched = max(1, queries.numel())
            boxes = outputs["pred_boxes"][images, queries].float()
            expected = box_data[0][images, objects] if box_data is not None else polygon_boxes(coords, valid)
            box_loss = (boxes - expected).abs().sum()
            giou_loss = (1 - generalized_box_iou(boxes, expected, aligned=True)).sum()
            ce = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
            alpha = torch.where(labels.bool(), 0.25, 0.75)
            class_loss = (alpha * (1 - torch.exp(-ce)).square() * ce).sum() / matched
            losses = {"loss_class": class_loss, "loss_bbox": box_loss / matched, "loss_giou": giou_loss / matched}
        else:
            class_loss = F.cross_entropy(
                logits.transpose(1, 2), labels, weight=self.class_weights.to(logits)
            ) if logits.numel() else logits.sum()
            losses = {"loss_class": class_loss}
        # Deformable uses the L1 sum of x and y per vertex. Standard retains
        # its per-coordinate mean. Both use BCE per valid matched vertex.
        losses["loss_coords"] = coordinate_loss / (count if self.deformable else 2 * count)
        losses["loss_corner"] = corner_loss / count
        losses["loss"] = sum(self.loss_weights[key[5:]] * value for key, value in losses.items())
        return losses


__all__ = ["PolyBuildingLoss"]
