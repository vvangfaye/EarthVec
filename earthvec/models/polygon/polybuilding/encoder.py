"""Exterior-only, corner-preserving fixed-N polygon targets."""

from __future__ import annotations

import numpy as np
import shapely
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.datasets.encoders import TargetEncoder


def _sample_ring(points: np.ndarray, num_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(points)
    if count > num_vertices:
        indices = np.floor(np.arange(num_vertices) * count / num_vertices).astype(np.int64)
        return points[indices], np.ones(num_vertices, np.float32)
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    allocation = lengths / lengths.sum() * (num_vertices - count)
    counts = np.floor(allocation).astype(np.int64) + 1
    remaining = num_vertices - int(counts.sum())
    order = np.argsort(-(allocation - np.floor(allocation)), kind="stable")
    counts[order[:remaining]] += 1
    samples, corners = [], []
    for index, n in enumerate(counts):
        fraction = np.arange(n, dtype=np.float64)[:, None] / n
        samples.append(points[index] + fraction * (points[(index + 1) % count] - points[index]))
        labels = np.zeros(n, np.float32)
        labels[0] = 1
        corners.append(labels)
    return np.concatenate(samples), np.concatenate(corners)


def _uniform_ring(points, n):
    """Uniform perimeter samples with uniquely assigned original corners (paper III-B)."""
    top = np.lexsort((points[:, 0], points[:, 1]))[0]
    points = np.roll(points, -top, axis=0)
    if len(points) > n:
        return _sample_ring(points, n)
    ring = np.vstack([points, points[0]])
    length = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    arc = np.r_[0, length.cumsum()]
    slots = np.arange(n) * (arc[-1] / n)
    samples = np.stack([np.interp(slots, arc, axis) for axis in ring.T], axis=1)
    rows, cols = linear_sum_assignment(cdist(points, samples))
    samples[cols] = points[rows]
    labels = np.zeros(n, dtype=np.float32)
    labels[cols] = 1
    # Nearby corners may be assigned out of sequence. Restore boundary order.
    slots[cols] = arc[rows]
    order = np.argsort(slots, kind="stable")
    return samples[order], labels[order]


def _polygon_parts(geometry):
    if isinstance(geometry, Polygon):
        if not geometry.is_empty and geometry.area > 0:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _polygon_parts(part)


@ENCODERS.register("polybuilding")
class PolyBuildingEncoder(TargetEncoder):
    def __init__(self, num_vertices: int = 64, uniform_sampling: bool = False) -> None:
        self.uniform_sampling = uniform_sampling
        if num_vertices < 3:
            raise ValueError("num_vertices must be at least three")
        self.num_vertices = int(num_vertices)

    def encode(self, vectors: VectorCollection, height: int, width: int) -> dict[str, torch.Tensor]:
        if height <= 0 or width <= 0:
            raise ValueError("image dimensions must be positive")
        if vectors.coord_space != "pixel":
            raise ValueError("PolyBuilding targets require pixel coordinates")
        coords, corners = [], []
        region = box(0, 0, width, height)
        for feature in vectors.polygons():
            geometry = feature.geometry
            if not geometry.is_valid:
                geometry = shapely.make_valid(geometry)
            for polygon in _polygon_parts(geometry.intersection(region)):
                points = np.asarray(orient(polygon, sign=1.0).exterior.coords, np.float64)[:-1, :2]
                keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 1e-8
                points = points[keep]
                if len(points) < 3:
                    continue
                sampler = _uniform_ring if self.uniform_sampling else _sample_ring
                sampled, labels = sampler(points, self.num_vertices)
                coords.append(np.clip(sampled / np.array([width, height]), 0, 1).astype(np.float32))
                corners.append(labels)
        m, n = len(coords), self.num_vertices
        return {
            "poly_coords": torch.from_numpy(np.asarray(coords, np.float32).reshape(m, n, 2)),
            "corner_targets": torch.from_numpy(np.asarray(corners, np.float32).reshape(m, n)),
            "poly_valid": torch.ones(m, dtype=torch.bool),
            "vertex_valid": torch.ones(m, n, dtype=torch.bool),
        }


__all__ = ["PolyBuildingEncoder"]
