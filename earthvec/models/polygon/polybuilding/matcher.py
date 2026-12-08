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
        coords = batch["poly_coords"][index].to(reference)
        corners = batch["corner_targets"][index].to(reference)
        valid = batch["poly_valid"][index].to(device=reference.device, dtype=torch.bool)
        vertex_valid = batch["vertex_valid"][index].to(device=reference.device, dtype=torch.bool)
        targets.append({"poly_coords": coords, "corner_targets": corners,
                        "poly_valid": valid, "vertex_valid": vertex_valid})
    return targets


class PolygonHungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_coords: float = 5.0) -> None:
        super().__init__()
        if cost_class < 0 or cost_coords < 0 or cost_class + cost_coords == 0:
            raise ValueError("matching costs must be nonnegative and not both zero")
        self.cost_class = float(cost_class)
        self.cost_coords = float(cost_coords)

    @torch.no_grad()
    def forward(self, outputs: dict[str, Tensor], targets: list[dict[str, Tensor]]) -> list[tuple[Tensor, Tensor, Tensor]]:
        assignments = []
        for index, target in enumerate(targets):
            coords = outputs["poly_coords"][index]
            indices = torch.where(target["poly_valid"].to(device=coords.device, dtype=torch.bool))[0]
            if len(indices) == 0:
                empty = torch.empty(0, device=coords.device, dtype=torch.long)
                assignments.append((empty, empty, empty))
                continue
            expected = target["poly_coords"].to(coords)[indices]
            valid = target["vertex_valid"].to(device=coords.device, dtype=torch.bool)[indices]
            distance, shifts = cyclic_l1_cost(coords, expected, valid)
            foreground = outputs["class_logits"][index].softmax(-1)[:, 1]
            cost = self.cost_coords * distance - self.cost_class * foreground[:, None]
            rows, cols = linear_sum_assignment(cost.cpu().numpy())
            rows = torch.as_tensor(rows, device=coords.device, dtype=torch.long)
            cols = torch.as_tensor(cols, device=coords.device, dtype=torch.long)
            assignments.append((rows, indices[cols], shifts[rows, cols]))
        return assignments


__all__ = ["PolygonHungarianMatcher", "cyclic_l1_cost"]
