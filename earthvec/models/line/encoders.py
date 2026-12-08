"""Target encoders for line / road-network models.

* ``centerline`` (:class:`CenterlineEncoder`) – rasterised centreline mask, orientation
  field ``(cos 2θ, sin 2θ)`` with its validity mask and a Gaussian junction heatmap.
* ``graph`` (:class:`GraphEncoder`) – node heatmap / sub-pixel offsets of a densified
  graph plus padded ``graph_nodes`` / ``graph_edges`` tensors for edge supervision.

Inputs are pixel-space :class:`VectorCollection` objects holding :class:`LineFeature` or
:class:`GraphFeature` objects.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.datasets.encoders import TargetEncoder
from earthvec.postprocess.line_extract import (
    densify_graph,
    graph_to_polylines,
    node_degrees,
    vectors_to_graph,
)

_SHIFT = 4
_SCALE = float(1 << _SHIFT)


def _cv_pts(pts: np.ndarray) -> np.ndarray:
    """Pixel-space (corner convention) -> OpenCV fixed-point coordinates (centre convention)."""
    return np.round((np.asarray(pts, dtype=np.float64) - 0.5) * _SCALE).astype(np.int32)


def rasterize_lines(polylines: List[np.ndarray], height: int, width: int, line_width: int = 3) -> np.ndarray:
    """Rasterise polylines into a ``uint8[H, W]`` mask with stroke width ``line_width``."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    if polylines:
        cv2.polylines(canvas, [_cv_pts(p).reshape(-1, 1, 2) for p in polylines], False, 1, max(int(line_width), 1), cv2.LINE_8, _SHIFT)
    return canvas


def rasterize_direction(
    polylines: List[np.ndarray], height: int, width: int, line_width: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterise the orientation field ``(cos 2θ, sin 2θ)`` (``float32[2, H, W]``) and its mask."""
    c2 = np.zeros((height, width), dtype=np.float32)
    s2 = np.zeros((height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    w = max(int(line_width), 1)
    for pl in polylines:
        cp = _cv_pts(pl)
        for (a, b), (pa, pb) in zip(zip(pl[:-1], pl[1:]), zip(cp[:-1], cp[1:])):
            d = b - a
            if abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9:
                continue
            th = math.atan2(d[1], d[0])
            p1, p2 = tuple(int(v) for v in pa), tuple(int(v) for v in pb)
            cv2.line(c2, p1, p2, float(math.cos(2 * th)), w, cv2.LINE_8, _SHIFT)
            cv2.line(s2, p1, p2, float(math.sin(2 * th)), w, cv2.LINE_8, _SHIFT)
            cv2.line(mask, p1, p2, 1, w, cv2.LINE_8, _SHIFT)
    return np.stack([c2, s2]), mask


def gaussian_heatmap(points: np.ndarray, height: int, width: int, sigma: float = 2.0, peak_one: bool = True) -> np.ndarray:
    """Max-combined Gaussians at ``points`` (``(N, 2)`` pixel coords); peak pixels set to 1."""
    hm = np.zeros((height, width), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return hm
    r = max(int(math.ceil(3 * sigma)), 1)
    for x, y in pts.tolist():
        c, rr = int(math.floor(x)), int(math.floor(y))
        if not (0 <= c < width and 0 <= rr < height):
            c, rr = min(max(c, 0), width - 1), min(max(rr, 0), height - 1)
        r0, r1 = max(rr - r, 0), min(rr + r + 1, height)
        c0, c1 = max(c - r, 0), min(c + r + 1, width)
        yy = np.arange(r0, r1)[:, None] + 0.5
        xx = np.arange(c0, c1)[None, :] + 0.5
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)).astype(np.float32)
        np.maximum(hm[r0:r1, c0:c1], g, out=hm[r0:r1, c0:c1])
        if peak_one:
            hm[rr, c] = 1.0
    return hm


def _inside_margin(pts: np.ndarray, height: int, width: int, margin: float) -> np.ndarray:
    return (
        (pts[:, 0] > margin) & (pts[:, 0] < width - margin) & (pts[:, 1] > margin) & (pts[:, 1] < height - margin)
    )


@ENCODERS.register("centerline")
class CenterlineEncoder(TargetEncoder):
    """Centreline / orientation / junction targets for :class:`CenterlineVec`.

    Produces ``centerline`` ``[1,H,W]``, ``direction`` ``[2,H,W]`` = ``(cos 2θ, sin 2θ)``,
    ``direction_mask`` ``[1,H,W]`` and ``junction`` ``[1,H,W]`` (Gaussians at nodes of
    degree != 2; end points within ``border_margin`` of the tile border are ignored since they
    are artefacts of cropping).
    """

    def __init__(
        self,
        line_width: int = 3,
        direction_width: Optional[int] = None,
        junction_sigma: float = 2.0,
        include_endpoints: bool = True,
        border_margin: float = 1.0,
        snap_tol: float = 1e-3,
        endpoint_tol: float = 0.05,
        planarize: bool = False,
    ) -> None:
        self.line_width = int(line_width)
        self.direction_width = int(direction_width or line_width)
        self.junction_sigma = float(junction_sigma)
        self.include_endpoints = include_endpoints
        self.border_margin = float(border_margin)
        self.snap_tol = snap_tol
        self.endpoint_tol = endpoint_tol
        self.planarize = planarize

    def junction_points(self, nodes: np.ndarray, edges: np.ndarray, height: int, width: int) -> np.ndarray:
        if len(edges) == 0:
            return np.zeros((0, 2))
        deg = node_degrees(len(nodes), edges)
        sel = deg >= 3
        if self.include_endpoints:
            ends = (deg == 1) & _inside_margin(nodes, height, width, self.border_margin)
            sel |= ends
        return nodes[sel]

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:
        nodes, edges = vectors_to_graph(vectors, self.snap_tol, self.planarize, self.endpoint_tol)
        polylines = graph_to_polylines(nodes, edges)
        cl = rasterize_lines(polylines, height, width, self.line_width)
        dirf, dmask = rasterize_direction(polylines, height, width, self.direction_width)
        junc = gaussian_heatmap(self.junction_points(nodes, edges, height, width), height, width, self.junction_sigma)
        return {
            "centerline": torch.from_numpy(cl.astype(np.float32))[None],
            "direction": torch.from_numpy(dirf),
            "direction_mask": torch.from_numpy(dmask.astype(np.float32))[None],
            "junction": torch.from_numpy(junc)[None],
        }


@ENCODERS.register("graph")
class GraphEncoder(TargetEncoder):
    """Node / edge targets for :class:`GraphVec`.

    The ground-truth graph is densified every ``node_spacing`` pixels (junctions and end
    points kept). Produces ``node_heatmap`` ``[1,H,W]`` (Gaussian, peak pixels = 1),
    ``node_offset`` ``[2,H,W]`` (sub-pixel offset of the node w.r.t. the peak pixel centre,
    in ``[-0.5, 0.5]``), ``offset_mask`` ``[1,H,W]``, ``graph_nodes`` ``[max_nodes, 2]``,
    ``graph_edges`` ``[max_edges, 2]`` (padded with -1) and scalar ``num_nodes``/``num_edges``.
    """

    def __init__(
        self,
        node_spacing: float = 10.0,
        sigma: float = 1.5,
        max_nodes: int = 1024,
        max_edges: int = 2048,
        snap_tol: float = 1e-3,
        endpoint_tol: float = 0.05,
        planarize: bool = False,
    ) -> None:
        self.node_spacing = float(node_spacing)
        self.sigma = float(sigma)
        self.max_nodes = int(max_nodes)
        self.max_edges = int(max_edges)
        self.snap_tol = snap_tol
        self.endpoint_tol = endpoint_tol
        self.planarize = planarize

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:
        nodes, edges = vectors_to_graph(vectors, self.snap_tol, self.planarize, self.endpoint_tol)
        if len(edges) and self.node_spacing > 0:
            nodes, edges = densify_graph(nodes, edges, self.node_spacing)
        if len(nodes) > self.max_nodes:
            warnings.warn(f"GraphEncoder: {len(nodes)} nodes > max_nodes={self.max_nodes}; truncating")
            keep = np.zeros(len(nodes), dtype=bool)
            keep[: self.max_nodes] = True
            edges = edges[keep[edges].all(axis=1)]
            nodes = nodes[: self.max_nodes]
        if len(edges) > self.max_edges:
            warnings.warn(f"GraphEncoder: {len(edges)} edges > max_edges={self.max_edges}; truncating")
            edges = edges[: self.max_edges]
        heat = gaussian_heatmap(nodes, height, width, self.sigma)
        offset = np.zeros((2, height, width), dtype=np.float32)
        omask = np.zeros((1, height, width), dtype=np.float32)
        if len(nodes):
            cols = np.clip(np.floor(nodes[:, 0]).astype(int), 0, width - 1)
            rows = np.clip(np.floor(nodes[:, 1]).astype(int), 0, height - 1)
            offset[0, rows, cols] = np.clip(nodes[:, 0] - (cols + 0.5), -0.5, 0.5)
            offset[1, rows, cols] = np.clip(nodes[:, 1] - (rows + 0.5), -0.5, 0.5)
            omask[0, rows, cols] = 1.0
        gn = np.zeros((self.max_nodes, 2), dtype=np.float32)
        gn[: len(nodes)] = nodes
        ge = -np.ones((self.max_edges, 2), dtype=np.int64)
        ge[: len(edges)] = edges
        return {
            "node_heatmap": torch.from_numpy(heat)[None],
            "node_offset": torch.from_numpy(offset),
            "offset_mask": torch.from_numpy(omask),
            "graph_nodes": torch.from_numpy(gn),
            "graph_edges": torch.from_numpy(ge),
            "num_nodes": torch.tensor(len(nodes), dtype=torch.long),
            "num_edges": torch.tensor(len(edges), dtype=torch.long),
        }


__all__ = [
    "CenterlineEncoder",
    "GraphEncoder",
    "rasterize_lines",
    "rasterize_direction",
    "gaussian_heatmap",
]
