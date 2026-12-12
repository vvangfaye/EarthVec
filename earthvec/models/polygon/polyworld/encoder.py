"""PolyWorld target encoder: polygons -> vertex heatmap, offsets, mask, and permutation."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.datasets.encoders import TargetEncoder
from earthvec.postprocess.polygonize import rasterize_polygons


def _draw_gaussian(heatmap: np.ndarray, row: int, col: int, sigma: float) -> None:
    """Draw a 2D Gaussian peak (max-blended) with peak 1.0 at ``(row, col)``."""
    h, w = heatmap.shape
    if sigma <= 0.0:
        heatmap[row, col] = 1.0
        return
    radius = max(1, int(math.ceil(3.0 * sigma)))
    r0, r1 = max(0, row - radius), min(h, row + radius + 1)
    c0, c1 = max(0, col - radius), min(w, col + radius + 1)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    g = np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    np.maximum(heatmap[r0:r1, c0:c1], g, out=heatmap[r0:r1, c0:c1])


def _clean_ring(coords: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Drop consecutive duplicate vertices from an open ring."""
    if len(coords) < 2:
        return coords
    keep = [0]
    for i in range(1, len(coords)):
        if np.linalg.norm(coords[i] - coords[keep[-1]]) > eps:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(coords[keep[-1]] - coords[keep[0]]) <= eps:
        keep.pop()
    return coords[keep]


@ENCODERS.register("polyworld")
class PolyWorldEncoder(TargetEncoder):
    """Encode pixel-space polygons into PolyWorld training targets.

    Args:
        target_stride: Downsampling stride of the dense vertex heatmap and offset maps.
        max_vertices: Fixed vertex slot budget for ``gt_vertices``, ``gt_perm``, ``gt_valid``.
        heatmap_sigma: Gaussian standard deviation (in target-grid cells) for vertex peaks.
            Set to ``0`` for binary one-hot peaks.
    """

    def __init__(
        self,
        target_stride: int = 4,
        max_vertices: int = 64,
        heatmap_sigma: float = 1.0,
    ) -> None:
        self.target_stride = int(target_stride)
        self.max_vertices = int(max_vertices)
        self.heatmap_sigma = float(heatmap_sigma)

    def target_size(self, height: int, width: int) -> Tuple[int, int]:
        s = self.target_stride
        return int(math.ceil(height / s)), int(math.ceil(width / s))

    def encode_numpy(self, polygons: List[Polygon], height: int, width: int) -> Dict[str, np.ndarray]:
        """Encode a list of Shapely polygons into NumPy target arrays."""
        th, tw = self.target_size(height, width)
        s = float(self.target_stride)

        vertex_heatmap = np.zeros((1, th, tw), dtype=np.float32)
        vertex_offset = np.zeros((2, th, tw), dtype=np.float32)
        vertex_mask = np.zeros((1, th, tw), dtype=np.float32)
        gt_vertices = np.zeros((self.max_vertices, 2), dtype=np.float32)
        gt_perm = np.arange(self.max_vertices, dtype=np.int64)
        gt_valid = np.zeros((self.max_vertices,), dtype=np.float32)

        simple_polys: List[Polygon] = []
        for geom in polygons:
            parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
            for poly in parts:
                if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 0.0:
                    simple_polys.append(poly)

        mask = (
            rasterize_polygons(simple_polys, height, width).astype(np.int64)
            if simple_polys
            else np.zeros((height, width), dtype=np.int64)
        )

        # Sort largest polygons first so the vertex budget retains major buildings.
        simple_polys.sort(key=lambda p: p.area, reverse=True)
        cur_idx = 0

        for poly in simple_polys:
            oriented = orient(poly, sign=1.0)
            pts = np.asarray(oriented.exterior.coords, dtype=np.float64)[:-1].copy()
            pts = _clean_ring(pts)
            if len(pts) < 3:
                continue
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height))

            # Largest accepted ring wins across polygons, first vertex in ring
            # order wins within it. Commit cells only once the whole ring fits.
            cells = {}
            for x, y in pts:
                cell = (min(int(y / s), th - 1), min(int(x / s), tw - 1))
                if not vertex_mask[0][cell]:
                    cells.setdefault(cell, (x, y))
            m = len(cells)
            if m < 3 or cur_idx + m > self.max_vertices:
                continue
            pts = np.asarray(list(cells.values()))
            if Polygon(pts).area == 0:
                continue

            gt_vertices[cur_idx : cur_idx + m] = pts.astype(np.float32)
            gt_valid[cur_idx : cur_idx + m] = 1.0
            for k in range(m):
                gt_perm[cur_idx + k] = cur_idx + ((k + 1) % m)
            cur_idx += m

            for (r, c), (x, y) in cells.items():
                xg, yg = x / s, y / s
                vertex_mask[0, r, c] = 1.0
                vertex_offset[0, r, c] = float(np.clip(xg - c - 0.5, -0.5, 0.5))
                vertex_offset[1, r, c] = float(np.clip(yg - r - 0.5, -0.5, 0.5))
                _draw_gaussian(vertex_heatmap[0], r, c, self.heatmap_sigma)

        return {
            "vertex_heatmap": vertex_heatmap,
            "vertex_offset": vertex_offset,
            "vertex_mask": vertex_mask,
            "mask": mask,
            "gt_vertices": gt_vertices,
            "gt_perm": gt_perm,
            "gt_valid": gt_valid,
        }

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:
        polys = vectors.polygons().geometries if len(vectors) else []
        out = self.encode_numpy(list(polys), height, width)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


__all__ = ["PolyWorldEncoder"]
