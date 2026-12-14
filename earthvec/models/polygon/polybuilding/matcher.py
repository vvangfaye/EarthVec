"""Cyclic-invariant Hungarian assignment for polygon queries."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence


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


def polygon_boxes(points: Tensor, valid: Tensor) -> Tensor:
    """Normalized (cx, cy, w, h), excluding padded vertices even if they contain NaNs."""
    lo = points.masked_fill(~valid[..., None], torch.inf).amin(-2)
    hi = points.masked_fill(~valid[..., None], -torch.inf).amax(-2)
    return torch.cat(((lo + hi) * 0.5, hi - lo), -1)


def generalized_box_iou(a: Tensor, b: Tensor, *, aligned: bool = False) -> Tensor:
    """Batched pairwise GIoU, or linear-space elementwise GIoU for matched boxes."""
    def bounds(boxes):
        center, size = boxes.float().chunk(2, dim=-1)
        return center - size / 2, center + size / 2, size.prod(-1)

    al, ah, area_a = bounds(a if aligned else a.unsqueeze(-2))
    bl, bh, area_b = bounds(b if aligned else b.unsqueeze(-3))
    inter = (torch.minimum(ah, bh) - torch.maximum(al, bl)).clamp_min(0).prod(-1)
    union = area_a + area_b - inter
    enclosing = (torch.maximum(ah, bh) - torch.minimum(al, bl)).prod(-1)
    return inter / union.clamp_min(1e-9) - (enclosing - union) / enclosing.clamp_min(1e-9)


@torch.no_grad()
def pad_targets(batch: dict, device: torch.device) -> dict[str, Tensor]:
    """Pad ragged CPU lists before transfer. Stacked targets already have the batch axis."""
    padded = {}
    for key in ("poly_coords", "vertex_valid", "poly_valid", "corner_targets"):
        if key not in batch:
            continue  # Standalone matching needs no corner labels.
        values = batch[key]
        if not isinstance(values, Tensor):
            values = pad_sequence(values, batch_first=True)
        dtype = torch.bool if key in ("vertex_valid", "poly_valid") else torch.float32
        padded[key] = values.to(device=device, dtype=dtype, non_blocking=True)
    return padded


def batch_targets(batch: dict, outputs: dict[str, Tensor], *, padded=None) -> list[dict[str, Tensor]]:
    """Per-image views for cyclic and custom matchers, preserving original target counts."""
    if not outputs["poly_coords"].size(0):
        return []
    if padded is None:
        padded = pad_targets(batch, outputs["poly_coords"].device)
    return [
        {key: value[i, :len(coords)] for key, value in padded.items()}
        for i, coords in enumerate(batch["poly_coords"])
    ]


def box_targets(padded: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Compute target geometry once for all decoder layers, ignoring invalid polygons."""
    valid = padded["vertex_valid"]
    usable = padded["poly_valid"] & valid.any(-1)
    boxes = polygon_boxes(padded["poly_coords"], valid)
    return boxes.masked_fill(~usable[..., None], 0), usable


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

    def _class_cost(self, logits):
        foreground = logits.float().softmax(-1)[..., 1]
        if not self.focal:
            return -foreground
        p = foreground.clamp(1e-7, 1 - 1e-7)
        return -0.25 * (1 - p).square() * p.log() + 0.75 * p.square() * (1 - p).log()

    @torch.no_grad()
    def match_boxes(self, outputs: dict, gt: Tensor, usable: Tensor) -> tuple[Tensor, list[int]]:
        """Return flat (image, query, object) indices and per-image match counts."""
        logits = outputs["class_logits"]
        batch, queries = logits.shape[:2]
        if not batch or not queries or not gt.size(1):
            return logits.new_empty((3, 0), dtype=torch.long), [0] * batch

        # Within-image costs only: [B, Q, max(M_i)], never [B, Q, sum(M_i)].
        cost = self.cost_class * self._class_cost(logits).unsqueeze(-1)
        cost = cost.expand(-1, -1, gt.size(1))
        if self.cost_bbox or self.cost_giou:
            boxes = outputs["pred_boxes"].float()
            if self.cost_bbox:
                cost = cost + self.cost_bbox * torch.cdist(boxes, gt, p=1)
            if self.cost_giou:
                cost = cost - self.cost_giou * generalized_box_iou(boxes, gt)

        # Carry the mask in one extra row. GPU nonzero/where would synchronize
        # to discover each image's target count before the SciPy transfer.
        packed = torch.cat((cost, usable[:, None].to(cost)), dim=1)
        matrices = packed.detach().cpu().numpy()
        matches, counts = [], []
        for i, matrix in enumerate(matrices):
            objects = np.flatnonzero(matrix[-1])
            if not len(objects):
                counts.append(0)
                continue
            # A simple slice is a view for the common trailing-padding case.
            cols_valid = slice(len(objects)) if objects[-1] == len(objects) - 1 else objects
            rows, cols = linear_sum_assignment(matrix[:-1, cols_valid])
            matches.append(np.stack((np.full_like(rows, i), rows, objects[cols])))
            counts.append(len(rows))
        if not matches:
            return logits.new_empty((3, 0), dtype=torch.long), counts
        indices = torch.from_numpy(np.concatenate(matches, axis=1))
        return indices.to(device=logits.device, dtype=torch.long, non_blocking=True), counts

    @torch.no_grad()
    def forward(self, outputs: dict[str, Tensor], targets: list[dict[str, Tensor]]) -> list[tuple[Tensor, Tensor, Tensor]]:
        if not targets:
            return []
        if not self.cost_coords:
            batch = {key: [t[key] for t in targets] for key in ("poly_coords", "vertex_valid", "poly_valid")}
            padded = pad_targets(batch, outputs["class_logits"].device)
            indices, counts = self.match_boxes(outputs, *box_targets(padded))
            _, queries, objects = indices.unbind()
            shifts = torch.zeros_like(queries)
            return list(zip(queries.split(counts), objects.split(counts), shifts.split(counts)))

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
            cls = self._class_cost(outputs["class_logits"][index])
            distance, shifts = cyclic_l1_cost(coords, expected, valid)
            cost = self.cost_class * cls[:, None] + self.cost_coords * distance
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
