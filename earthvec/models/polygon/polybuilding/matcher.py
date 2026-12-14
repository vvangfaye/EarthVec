"""Cyclic-invariant Hungarian assignment for polygon queries."""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn


def cyclic_l1_cost(predicted: Tensor, target: Tensor, vertex_valid: Tensor) -> tuple[Tensor, Tensor]:
    costs = []
    for shift in range(target.shape[1]):
        coords = target.roll(-shift, dims=1)
        valid = vertex_valid.roll(-shift, dims=1)
        coords = torch.where(valid[..., None], coords, 0.0)
        error = (predicted[:, None] - coords[None]).abs().sum(-1)
        error = torch.where(valid[None], error, 0.0)
        costs.append(error.sum(-1) / (2 * valid.sum(-1).clamp_min(1))[None])
    return torch.stack(costs, -1).min(-1)


@torch.no_grad()
def batch_targets(batch: dict, outputs: dict[str, Tensor]) -> list[dict[str, Tensor]]:
    reference = outputs["poly_coords"]
    targets = []
    for index in range(reference.shape[0]):
        # Keep matching and box targets in FP32 even when predictions are autocast.
        coords = batch["poly_coords"][index].to(device=reference.device, dtype=torch.float32)
        corners = batch["corner_targets"][index].to(device=reference.device, dtype=torch.float32)
        valid = batch["poly_valid"][index].to(device=reference.device, dtype=torch.bool)
        vertex_valid = batch["vertex_valid"][index].to(device=reference.device, dtype=torch.bool)
        targets.append({"poly_coords": coords, "corner_targets": corners,
                        "poly_valid": valid, "vertex_valid": vertex_valid})
    return targets


def polygon_boxes(points: Tensor, valid: Tensor) -> Tensor:
    """Normalized (cx, cy, w, h), excluding padded vertices even if they contain NaNs."""
    lo = points.masked_fill(~valid[..., None], torch.inf).amin(-2)
    hi = points.masked_fill(~valid[..., None], -torch.inf).amax(-2)
    return torch.cat(((lo + hi) * 0.5, hi - lo), -1)


def generalized_box_iou(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise GIoU for center-size boxes. Compute areas in float32 under AMP."""
    def bounds(boxes):
        center, size = boxes.float().chunk(2, dim=-1)
        return center - size / 2, center + size / 2, size.prod(-1)

    al, ah, area_a = bounds(a[:, None])
    bl, bh, area_b = bounds(b[None, :])
    inter = (torch.minimum(ah, bh) - torch.maximum(al, bl)).clamp_min(0).prod(-1)
    union = area_a + area_b - inter
    enclosing = (torch.maximum(ah, bh) - torch.minimum(al, bl)).prod(-1)
    return inter / union.clamp_min(1e-9) - (enclosing - union) / enclosing.clamp_min(1e-9)


class PolygonHungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_coords: float = 5.0, cost_bbox: float = 0.0,
                 cost_giou: float = 0.0, focal: bool = False) -> None:
        super().__init__()
        costs = (cost_class, cost_coords, cost_bbox, cost_giou)
        if min(costs) < 0 or not any(costs):
            raise ValueError("matching costs must be nonnegative and not all zero")
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.focal = focal
        self.cost_class = float(cost_class)
        self.cost_coords = float(cost_coords)

    @torch.no_grad()
    def forward(self, outputs: dict[str, Tensor], targets: list[dict[str, Tensor]]) -> list[tuple[Tensor, Tensor, Tensor]]:
        assignments = []
        for index, target in enumerate(targets):
            coords = outputs["poly_coords"][index]
            usable = target["poly_valid"].bool() & target["vertex_valid"].bool().any(-1)
            indices = torch.where(usable.to(coords.device))[0]
            if len(indices) == 0:
                empty = torch.empty(0, device=coords.device, dtype=torch.long)
                assignments.append((empty, empty, empty))
                continue
            expected = target["poly_coords"].to(device=coords.device, dtype=torch.float32)[indices]
            valid = target["vertex_valid"].to(device=coords.device, dtype=torch.bool)[indices]
            foreground = outputs["class_logits"][index].float().softmax(-1)[:, 1]
            if self.focal:
                p = foreground.clamp(1e-7, 1 - 1e-7)
                cls = -0.25 * (1 - p).square() * p.log() + 0.75 * p.square() * (1 - p).log()
            else:
                cls = -foreground
            cost = self.cost_class * cls[:, None].expand(-1, len(indices))
            if self.cost_coords:
                distance, shifts = cyclic_l1_cost(coords, expected, valid)
                cost = cost + self.cost_coords * distance
            else:
                # The paper uses a canonical clockwise order starting at the top.
                shifts = torch.zeros_like(cost, dtype=torch.long)
            if self.cost_bbox or self.cost_giou:
                boxes = outputs["pred_boxes"][index].float()
                gt = polygon_boxes(expected.float(), valid)
                cost = cost + self.cost_bbox * torch.cdist(boxes, gt, p=1)
                cost = cost - self.cost_giou * generalized_box_iou(boxes, gt)
            rows, cols = linear_sum_assignment(cost.cpu().numpy())
            rows = torch.as_tensor(rows, device=coords.device, dtype=torch.long)
            cols = torch.as_tensor(cols, device=coords.device, dtype=torch.long)
            assignments.append((rows, indices[cols], shifts[rows, cols]))
        return assignments


__all__ = ["PolygonHungarianMatcher", "cyclic_l1_cost"]
