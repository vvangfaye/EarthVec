"""PolyWorld post-processing: vertex NMS extraction and permutation-to-polygon decoding."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from torch import Tensor

from earthvec.postprocess.polygonize import make_valid_polygons


def extract_vertices_nms(
    vertex_prob: Union[Tensor, np.ndarray],
    offset: Union[Tensor, np.ndarray],
    max_vertices: int = 64,
    threshold: float = 0.2,
    nms_kernel: int = 3,
    stride: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract top-K candidate vertex coordinates via local-maximum NMS.

    Returned coordinates follow EarthVec's pixel-corner convention: the centre of grid cell
    ``(row=r, col=c)`` is ``(c + 0.5, r + 0.5)``, refined by ``offset[:, r, c]`` and scaled by
    ``stride``.

    Args:
        vertex_prob: Vertex probability heatmap of shape ``[H_s, W_s]`` or ``[1, H_s, W_s]``.
        offset: Sub-cell ``(dx, dy)`` offset map of shape ``[2, H_s, W_s]``.
        max_vertices: Maximum number of vertices to return.
        threshold: Minimum peak probability required to keep a vertex.
        nms_kernel: Odd kernel size for 2D max-pooling NMS.
        stride: Spatial scale multiplier from heatmap grid to pixel coordinates.

    Returns:
        ``(coords, scores)`` where ``coords`` has shape ``(K, 2)`` (``float32``) and
        ``scores`` has shape ``(K,)`` (``float32``), sorted by descending score.
    """
    prob_t = torch.as_tensor(vertex_prob, dtype=torch.float32)
    off_t = torch.as_tensor(offset, dtype=torch.float32, device=prob_t.device)
    if prob_t.ndim == 2:
        prob_t = prob_t.unsqueeze(0).unsqueeze(0)
    elif prob_t.ndim == 3:
        prob_t = prob_t.unsqueeze(0)
    elif prob_t.ndim != 4:
        raise ValueError(f"Expected 2D/3D/4D vertex_prob, got shape {tuple(prob_t.shape)}")

    if off_t.ndim == 4:
        off_t = off_t[0]
    if off_t.ndim != 3 or off_t.shape[0] != 2:
        raise ValueError(f"Expected offset of shape [2, H, W], got {tuple(off_t.shape)}")

    kernel = int(nms_kernel)
    pad = kernel // 2
    pooled = F.max_pool2d(prob_t, kernel_size=kernel, stride=1, padding=pad)
    keep_map = (prob_t == pooled) & (prob_t > float(threshold))
    nms_prob = prob_t * keep_map.float()

    flat_prob = nms_prob[0, 0].reshape(-1)
    width = int(prob_t.shape[-1])
    num_valid = int((flat_prob > float(threshold)).sum().item())
    k = min(int(max_vertices), num_valid)
    if k <= 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    scores, indices = torch.topk(flat_prob, k=k, sorted=True)
    rows = torch.div(indices, width, rounding_mode="floor").float()
    cols = (indices % width).float()
    flat_off = off_t.reshape(2, -1)
    dx = torch.gather(flat_off[0], 0, indices)
    dy = torch.gather(flat_off[1], 0, indices)

    xs = (cols + 0.5 + dx) * float(stride)
    ys = (rows + 0.5 + dy) * float(stride)
    coords = torch.stack([xs, ys], dim=-1).detach().cpu().numpy().astype(np.float32)
    scores_np = scores.detach().cpu().numpy().astype(np.float32)
    return coords, scores_np


def _align_corner_scores(poly: Polygon, orig_pts: np.ndarray, orig_scores: np.ndarray) -> np.ndarray:
    """Align per-vertex scores with ``poly.exterior`` after optional geometry repair."""
    ext = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    if len(ext) == len(orig_pts) and np.allclose(ext, orig_pts, atol=1e-6):
        return orig_scores.astype(np.float32)
    if len(ext) == 0 or len(orig_pts) == 0:
        return np.zeros((len(ext),), dtype=np.float32)
    dists = np.linalg.norm(ext[:, None, :] - orig_pts[None, :, :], axis=-1)
    nearest = np.argmin(dists, axis=1)
    return orig_scores[nearest].astype(np.float32)


def permutation_to_polygons(
    vertices: Union[np.ndarray, Tensor],
    perm_matrix: Union[np.ndarray, Tensor],
    vertex_scores: Optional[Union[np.ndarray, Tensor]] = None,
    min_cycle_len: int = 3,
    min_area: float = 4.0,
    prob_threshold: float = 0.1,
    decode_mode: str = "hungarian",
) -> List[Tuple[Polygon, float, np.ndarray]]:
    """Decode directed simple cycles from a vertex permutation matrix into Shapely polygons.

    Maximizes total probability under a one-to-one constraint, skips self-loops
    (``next_idx == i``) and links below ``prob_threshold``, extracts every simple directed
    cycle of length ``>= min_cycle_len``, repairs invalid geometries via
    :func:`~earthvec.postprocess.polygonize.make_valid_polygons`, and computes polygon
    confidence from mean vertex and edge probabilities.

    Args:
        vertices: Vertex coordinates ``(K, 2)`` in pixel space.
        perm_matrix: Transition probability matrix ``(K, K)``.
        vertex_scores: Optional per-vertex detection scores ``(K,)``.
        min_cycle_len: Minimum number of vertices in a valid polygon cycle.
        min_area: Minimum polygon area (in pixels^2) to retain.
        prob_threshold: Minimum transition probability required for an outgoing edge.
        decode_mode: Global "hungarian" assignment or legacy row-wise "argmax".

    Returns:
        List of ``(polygon, score, corner_scores)`` tuples.
    """
    pts_all = (
        vertices.detach().cpu().numpy() if isinstance(vertices, Tensor) else np.asarray(vertices)
    ).astype(np.float64).reshape(-1, 2)
    perm = (
        perm_matrix.detach().cpu().numpy() if isinstance(perm_matrix, Tensor) else np.asarray(perm_matrix)
    ).astype(np.float64)

    num_v = len(pts_all)
    if num_v < min_cycle_len or perm.size == 0:
        return []
    if perm.shape != (num_v, num_v):
        raise ValueError(f"Expected perm_matrix of shape ({num_v}, {num_v}), got {perm.shape}")

    v_scores_all: Optional[np.ndarray] = None
    if vertex_scores is not None:
        v_scores_all = (
            vertex_scores.detach().cpu().numpy()
            if isinstance(vertex_scores, Tensor)
            else np.asarray(vertex_scores)
        ).astype(np.float64).reshape(-1)

    if decode_mode == "hungarian":
        _, next_idx = linear_sum_assignment(-perm)
    elif decode_mode == "argmax":
        next_idx = np.argmax(perm, axis=1)
    else:
        raise ValueError("decode_mode must be hungarian or argmax")
    edge_probs = perm[np.arange(num_v), next_idx]
    invalid = (next_idx == np.arange(num_v)) | (edge_probs < float(prob_threshold))
    next_idx[invalid] = -1

    # Extract all simple directed cycles from the functional graph (3-color DFS).
    state = np.zeros(num_v, dtype=np.int8)  # 0=unvisited, 1=in current path, 2=done
    cycles: List[List[int]] = []
    for start in range(num_v):
        if state[start] != 0 or next_idx[start] == -1:
            continue
        path: List[int] = []
        pos = {}
        cur = int(start)
        while cur != -1 and state[cur] == 0:
            pos[cur] = len(path)
            path.append(cur)
            state[cur] = 1
            cur = int(next_idx[cur])
        if cur != -1 and state[cur] == 1:
            cycle = path[pos[cur] :]
            if len(cycle) >= min_cycle_len:
                cycles.append(cycle)
        for node in path:
            state[node] = 2

    results: List[Tuple[Polygon, float, np.ndarray]] = []
    for cycle in cycles:
        cyc_pts = pts_all[cycle]
        cyc_edges = np.array(
            [perm[cycle[i], cycle[(i + 1) % len(cycle)]] for i in range(len(cycle))],
            dtype=np.float64,
        )
        if v_scores_all is not None:
            cyc_vscores = np.clip(v_scores_all[cycle], 0.0, 1.0)
            poly_score = float(np.clip(0.5 * (cyc_vscores.mean() + cyc_edges.mean()), 0.0, 1.0))
            raw_corner_scores = cyc_vscores
        else:
            cyc_edges_clipped = np.clip(cyc_edges, 0.0, 1.0)
            poly_score = float(cyc_edges_clipped.mean())
            raw_corner_scores = cyc_edges_clipped

        raw_poly = Polygon(cyc_pts)
        for poly in make_valid_polygons(raw_poly):
            if poly.area < float(min_area):
                continue
            c_scores = _align_corner_scores(poly, cyc_pts, raw_corner_scores)
            results.append((poly, poly_score, c_scores))

    return results


__all__ = ["extract_vertices_nms", "permutation_to_polygons"]
