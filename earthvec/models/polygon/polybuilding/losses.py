"""Polygon query classification, aligned coordinates and corner supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .matcher import PolygonHungarianMatcher, batch_targets


class PolyBuildingLoss(nn.Module):
    def __init__(self, matcher: PolygonHungarianMatcher | None = None, background_weight: float = 0.1,
                 loss_weights: dict[str, float] | None = None) -> None:
        super().__init__()
        if background_weight <= 0:
            raise ValueError("background_weight must be positive")
        self.matcher = matcher if matcher is not None else PolygonHungarianMatcher()
        self.register_buffer("class_weights", torch.tensor([background_weight, 1.0]))
        self.loss_weights = {"class": 1.0, "coords": 5.0, "corner": 1.0}
        self.loss_weights.update(loss_weights or {})

    def forward(self, outputs: dict[str, Tensor], batch: dict) -> dict[str, Tensor]:
        targets = batch_targets(batch, outputs)
        assignments = self.matcher(outputs, targets)
        logits = outputs["class_logits"]
        labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        coordinate_loss = outputs["poly_coords"].sum() * 0
        corner_loss = outputs["corner_logits"].sum() * 0
        count = logits.new_zeros(())
        for index, (queries, objects, shifts) in enumerate(assignments):
            labels[index, queries] = 1
            for query, obj, shift in zip(queries, objects, shifts):
                target = targets[index]
                valid = target["vertex_valid"][obj].roll(-int(shift), dims=0)
                coords = target["poly_coords"][obj].roll(-int(shift), dims=0)
                corners = target["corner_targets"][obj].roll(-int(shift), dims=0)
                coords = torch.where(valid[:, None], coords, 0.0)
                corners = torch.where(valid, corners, 0.0)
                error = (outputs["poly_coords"][index, query] - coords).abs()
                coordinate_loss = coordinate_loss + torch.where(valid[:, None], error, 0.0).sum()
                error = F.binary_cross_entropy_with_logits(outputs["corner_logits"][index, query], corners,
                                                         reduction="none")
                corner_loss = corner_loss + torch.where(valid, error, 0.0).sum()
                count = count + valid.sum()
        losses = {
            "loss_class": F.cross_entropy(logits.transpose(1, 2), labels, weight=self.class_weights.to(logits)),
            "loss_coords": coordinate_loss / (2 * count.clamp_min(1)),
            "loss_corner": corner_loss / count.clamp_min(1),
        }
        losses["loss"] = sum(self.loss_weights[key[5:]] * value for key, value in losses.items())
        return losses


__all__ = ["PolyBuildingLoss"]
