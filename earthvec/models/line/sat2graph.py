"""Sat2Graph: Road Graph Extraction through Graph-Tensor Encoding (He et al., ECCV 2020).

Graph Tensor Encoding (GTE) represents an arbitrary road graph densely on a 2D spatial
grid of stride ``S`` (e.g. 2 or 4) with ``D`` angular direction sectors (default ``D = 6``,
each covering ``2π / D`` radians):

* ``v_logits`` ``[B, 1, Hs, Ws]`` – vertex presence logits (densified road vertices +
  exact junctions and endpoints),
* ``v_offset`` ``[B, 2, Hs, Ws]`` – normalized sub-pixel offset ``(dx, dy) / S`` from the
  cell centre ``((c + 0.5) * S, (r + 0.5) * S)`` bounded by ``tanh``,
* ``e_logits`` ``[B, D, Hs, Ws]`` – probability logits that an outgoing neighbor exists in
  angular sector ``d``,
* ``e_vec`` ``[B, 2*D, Hs, Ws]`` – normalized 2D vector ``(ex, ey) / max_edge_len`` to that
  neighbor bounded by ``tanh``.

The optional ``official_19ch`` mode packs a vertex logit and six triplets of
(edge logit, dx, dy) into ``gte [B,19,H,W]``. Vectors are linear at stride one.

Because ``forward_raw`` predicts pure dense tensors, Sat2Graph exports directly to ONNX,
while :func:`decode_gte` converts the predicted graph tensor into a clean pixel-space
:class:`~earthvec.core.structures.GraphFeature`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree
from torch import Tensor, nn

from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GraphFeature, VectorCollection
from earthvec.datasets.encoders import TargetEncoder
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BaseLineVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder
from earthvec.postprocess.line_extract import (
    compact_graph,
    densify_graph,
    graph_to_collection,
    node_degrees,
    simplify_graph,
    vectors_to_graph,
)

from .centerline_vec import make_head
from .gte import encode_official, match_direction, road_graph, split_gte


def _stride(mode, stride, directions):
    if mode not in ("offset_21ch", "official_19ch"):
        raise ValueError(f"Unknown gte_mode {mode}")
    if mode == "official_19ch":
        if stride not in (None, 1) or directions != 6:
            raise ValueError("official_19ch requires stride 1 and six directions")
        return 1
    return 4 if stride is None else int(stride)


# ============================================================================ #
# Graph Tensor Encoding (GTE) encode / decode
# ============================================================================ #
def _to_numpy(x: Union[Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _extract_nodes_edges(graph: Union[GraphFeature, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(graph, GraphFeature):
        return compact_graph(graph.nodes, graph.edges)
    return compact_graph(graph[0], graph[1])


def encode_gte(
    graph: Union[GraphFeature, Tuple[np.ndarray, np.ndarray]],
    height: int,
    width: int,
    stride: Optional[int] = None,
    num_directions: int = 6,
    node_spacing: float = 12.0,
    max_edge_len: float = 24.0,
    gte_mode: str = "offset_21ch",
    conflict_radius: int = 5,
    max_degree: Optional[int] = None,
) -> Dict[str, Tensor]:
    """Encode a pixel-space road graph into a Sat2Graph Graph Tensor Encoding (GTE).

    Parameters
    ----------
    graph:
        Pixel-space :class:`GraphFeature` (or ``(nodes, edges)`` tuple) following the
        EarthVec pixel-corner convention ``(x, y) = (col, row)``.
    height, width:
        Input image dimensions in pixels.
    stride:
        Spatial downsampling stride of the GTE grid (e.g. ``2`` or ``4``).
    num_directions:
        Number of angular bins ``D`` partitioning ``[0, 2π)`` uniformly.
    node_spacing:
        Target spacing (px) when densifying long edges while preserving junctions/endpoints.
    max_edge_len:
        Normalization denominator (px) for edge vectors ``e_vec``.

    Returns
    -------
    dict[str, Tensor]
        For official_19ch, ``gte [19,H,W]`` with probabilities. Otherwise
        ``v_target [1, Hs, Ws]``, ``v_offset [2, Hs, Ws]``, ``v_mask [1, Hs, Ws]``,
        ``e_prob [D, Hs, Ws]``, ``e_vec [D, 2, Hs, Ws]``, and ``e_mask [D, Hs, Ws]``.
    """
    d_bins = int(num_directions if max_degree is None else max_degree)
    s = _stride(gte_mode, stride, d_bins)
    max_len = float(max_edge_len)
    if s < 1 or d_bins < 1 or max_len <= 0 or height < 1 or width < 1:
        raise ValueError("Image size, stride, num_directions and max_edge_len must be positive")
    nodes, edges = _extract_nodes_edges(graph)
    if node_spacing > 0:
        nodes, edges = densify_graph(nodes, edges, min(float(node_spacing), max_len))
    if gte_mode == "official_19ch":
        return {"gte": encode_official(nodes, edges, height, width, max_len, conflict_radius)}
    hs = (int(height) + s - 1) // s
    ws = (int(width) + s - 1) // s

    v_target = np.zeros((1, hs, ws), dtype=np.float32)
    v_offset = np.zeros((2, hs, ws), dtype=np.float32)
    v_mask = np.zeros((1, hs, ws), dtype=np.float32)
    e_prob = np.zeros((d_bins, hs, ws), dtype=np.float32)
    e_vec = np.zeros((d_bins, 2, hs, ws), dtype=np.float32)
    e_mask = np.zeros((d_bins, hs, ws), dtype=np.float32)

    if len(nodes) == 0 or len(edges) == 0:
        return {
            "v_target": torch.from_numpy(v_target),
            "v_offset": torch.from_numpy(v_offset),
            "v_mask": torch.from_numpy(v_mask),
            "e_prob": torch.from_numpy(e_prob),
            "e_vec": torch.from_numpy(e_vec),
            "e_mask": torch.from_numpy(e_mask),
        }

    num_nodes = len(nodes)
    deg = node_degrees(num_nodes, edges)
    # Prioritize junctions (deg >= 3), then endpoints (deg == 1), then degree-2 vertices.
    order = sorted(
        range(num_nodes),
        key=lambda idx: (0 if deg[idx] >= 3 else (1 if deg[idx] == 1 else 2), -int(deg[idx]), idx),
    )

    cell_owner: Dict[Tuple[int, int], int] = {}
    node_cell: Dict[int, Tuple[int, int]] = {}
    node_rep = np.arange(num_nodes, dtype=np.int64)

    for u in order:
        x, y = float(nodes[u, 0]), float(nodes[u, 1])
        c = int(np.clip(math.floor(x / s), 0, ws - 1))
        r = int(np.clip(math.floor(y / s), 0, hs - 1))
        cell = (r, c)
        if cell not in cell_owner:
            cell_owner[cell] = u
            node_cell[u] = cell
            node_rep[u] = u
            v_target[0, r, c] = 1.0
            v_mask[0, r, c] = 1.0
            v_offset[0, r, c] = float(np.clip((x / s) - (c + 0.5), -1.0, 1.0))
            v_offset[1, r, c] = float(np.clip((y / s) - (r + 0.5), -1.0, 1.0))
        else:
            rep = cell_owner[cell]
            node_rep[u] = rep
            node_cell[u] = cell

    # Collect unique undirected edges between cell representatives.
    directed_adj: Dict[int, List[int]] = {u: [] for u in cell_owner.values()}
    seen_undirected: set[Tuple[int, int]] = set()
    for a, b in edges.tolist():
        ra, rb = int(node_rep[a]), int(node_rep[b])
        if ra == rb:
            continue
        key = (min(ra, rb), max(ra, rb))
        if key in seen_undirected:
            continue
        seen_undirected.add(key)
        directed_adj[ra].append(rb)
        directed_adj[rb].append(ra)

    sector = (2.0 * math.pi) / d_bins
    for u, neighbors in directed_adj.items():
        if not neighbors:
            continue
        r, c = node_cell[u]
        pu = nodes[u]
        # Sort neighbors by distance so closer true edges claim their canonical bin first.
        neighbors_sorted = sorted(neighbors, key=lambda v: float(np.linalg.norm(nodes[v] - pu)))
        for v in neighbors_sorted:
            dx = float(nodes[v, 0] - pu[0])
            dy = float(nodes[v, 1] - pu[1])
            angle = math.atan2(dy, dx) % (2.0 * math.pi)
            bin_idx = int(math.floor(angle / sector)) % d_bins
            chosen = bin_idx
            if e_mask[chosen, r, c] > 0.5:
                # If an acute fork collides in the same sector, spill to nearest free sector.
                found = -1
                for step in range(1, d_bins):
                    for cand in ((bin_idx + step) % d_bins, (bin_idx - step) % d_bins):
                        if e_mask[cand, r, c] < 0.5:
                            found = cand
                            break
                    if found >= 0:
                        break
                if found < 0:
                    continue
                chosen = found
            e_prob[chosen, r, c] = 1.0
            e_vec[chosen, 0, r, c] = float(np.clip(dx / max_len, -1.0, 1.0))
            e_vec[chosen, 1, r, c] = float(np.clip(dy / max_len, -1.0, 1.0))
            e_mask[chosen, r, c] = 1.0

    return {
        "v_target": torch.from_numpy(v_target),
        "v_offset": torch.from_numpy(v_offset),
        "v_mask": torch.from_numpy(v_mask),
        "e_prob": torch.from_numpy(e_prob),
        "e_vec": torch.from_numpy(e_vec),
        "e_mask": torch.from_numpy(e_mask),
    }


def decode_gte(
    v_prob: Union[Tensor, np.ndarray],
    v_offset: Optional[Union[Tensor, np.ndarray]] = None,
    e_prob: Optional[Union[Tensor, np.ndarray]] = None,
    e_vec: Optional[Union[Tensor, np.ndarray]] = None,
    stride: Optional[int] = None,
    max_edge_len: float = 24.0,
    vertex_threshold: float = 0.35,
    edge_threshold: float = 0.35,
    nms_radius: int = 2,
    match_radius: float = 10.0,
    image_size: Optional[Tuple[int, int]] = None,
    gte_mode: str = "offset_21ch",
    angle_weight: float = 100.0,
) -> GraphFeature:
    """Decode a Sat2Graph Graph Tensor Encoding (GTE) into a pixel-space :class:`GraphFeature`.

    Parameters
    ----------
    v_prob:
        Vertex probability map ``[Hs, Ws]`` or ``[1, Hs, Ws]``, or a complete
        ``[19,H,W]`` official target with probabilities and normalized vectors.
    image_size:
        True (height, width) for clipping partial stride cells. Defaults to grid size times stride.
    v_offset:
        Sub-pixel offset map ``[2, Hs, Ws]`` (units of grid cells from cell centre).
    e_prob:
        Directional edge probabilities ``[D, Hs, Ws]``.
    e_vec:
        Normalized outgoing edge vectors ``[D, 2, Hs, Ws]`` or ``[2*D, Hs, Ws]``.
    stride:
        GTE spatial stride in pixels.
    max_edge_len:
        Scale factor (px) multiplying ``e_vec``.
    vertex_threshold, edge_threshold:
        Confidence thresholds for vertex peaks and active directional edge slots.
    nms_radius:
        2D local-maximum filter radius (in GTE grid cells) for vertex NMS.
    match_radius:
        Maximum distance (px) between a projected edge tip and a candidate neighbor vertex.
    """
    official = gte_mode == "official_19ch"
    stride = _stride(gte_mode, stride, 6)
    if official and e_prob is None and e_vec is None:
        v_prob, e_prob, e_vec = split_gte(v_prob)
    if e_prob is None or e_vec is None or (not official and v_offset is None):
        raise ValueError("Missing GTE planes")
    vp = _to_numpy(v_prob)
    while vp.ndim > 2:
        vp = vp[0]
    hs, ws = vp.shape

    height, width = image_size if image_size is not None else (hs * stride, ws * stride)
    if min(height, width) < 1:
        raise ValueError("image_size must be positive")

    ep = _to_numpy(e_prob)
    if ep.ndim == 4:
        ep = ep[0]
    d_bins = ep.shape[0]

    ev = _to_numpy(e_vec)
    if ev.ndim == 4 and ev.shape[0] == 1 and ev.shape[1] == 2 * d_bins:
        ev = ev[0].reshape(d_bins, 2, hs, ws)
    elif ev.ndim == 3:
        ev = ev.reshape(d_bins, 2, hs, ws)

    # 2D NMS on vertex probabilities.
    if nms_radius > 0:
        max_vp = ndimage.maximum_filter(vp, size=2 * int(nms_radius) + 1, mode="constant", cval=-np.inf)
        peak_mask = (vp > float(vertex_threshold)) & (vp == max_vp)
    else:
        peak_mask = vp > float(vertex_threshold)

    rows, cols = np.nonzero(peak_mask)
    if len(rows) < 2:
        return GraphFeature(np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.int64))

    nodes = np.stack((cols, rows), axis=1).astype(np.float64)
    if not official:
        voff = _to_numpy(v_offset).reshape(2, hs, ws)
        nodes = (nodes + 0.5 + voff[:, rows, cols].T) * stride
    # A ceil-divided grid cannot encode the extent of its last partial cell.
    nodes = np.clip(nodes, 0, [width - 1, height - 1])
    num_v = len(nodes)

    # Collect active outgoing projected tips per vertex.
    active_tips: List[List[Tuple[np.ndarray, float]]] = [[] for _ in range(num_v)]
    max_len = float(max_edge_len)
    ethr = float(edge_threshold)
    for u in range(num_v):
        r, c = int(rows[u]), int(cols[u])
        pu = nodes[u]
        for d in range(d_bins):
            prob = float(ep[d, r, c])
            if prob > ethr:
                tip = pu + np.array([float(ev[d, 0, r, c]), float(ev[d, 1, r, c])], dtype=np.float64) * max_len
                active_tips[u].append((tip, prob))

    tree = cKDTree(nodes)
    m_rad = float(match_radius)
    edge_probs: Dict[Tuple[int, int], List[float]] = {}

    for u in range(num_v):
        pu = nodes[u]
        for tip, prob in active_tips[u]:
            cands = [v for v in tree.query_ball_point(tip, m_rad) if v != u]
            if not cands:
                continue
            if official:
                v = match_direction(pu, tip, cands, nodes, active_tips, m_rad, angle_weight)
                if v >= 0:
                    edge_probs.setdefault((min(u, v), max(u, v)), []).append(prob)
                continue
            best_v = -1
            best_key = (2, math.inf)
            for v in cands:
                dist_uv = float(np.linalg.norm(nodes[v] - tip))
                # Check whether v also projects an active tip back onto u (mutual agreement).
                rev_dist = math.inf
                for rev_tip, _ in active_tips[v]:
                    d_vu = float(np.linalg.norm(pu - rev_tip))
                    if d_vu < rev_dist:
                        rev_dist = d_vu
                if rev_dist <= m_rad:
                    key = (0, dist_uv + rev_dist)
                else:
                    key = (1, dist_uv)
                if key < best_key:
                    best_key = key
                    best_v = v
            if best_v >= 0:
                edge_key = (min(u, best_v), max(u, best_v))
                edge_probs.setdefault(edge_key, []).append(prob)

    if not edge_probs:
        return GraphFeature(np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.int64))

    sorted_keys = sorted(edge_probs.keys())
    raw_edges = np.asarray(sorted_keys, dtype=np.int64).reshape(-1, 2)
    raw_scores = np.asarray([float(np.mean(edge_probs[k])) for k in sorted_keys], dtype=np.float64)

    # Compact graph while preserving sorted edge order and aligned edge_scores.
    used = np.zeros(num_v, dtype=bool)
    used[raw_edges.ravel()] = True
    remap = -np.ones(num_v, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    out_nodes = nodes[used].copy()
    out_edges = remap[raw_edges].reshape(-1, 2)
    return GraphFeature(
        out_nodes,
        out_edges,
        edge_scores=raw_scores,
        score=float(raw_scores.mean()) if len(raw_scores) else 1.0,
    )


# ============================================================================ #
# Target encoder
# ============================================================================ #
@ENCODERS.register("sat2graph")
class Sat2GraphEncoder(TargetEncoder):
    """Target encoder converting line / graph vectors into Sat2Graph GTE targets.

    Produces ``v_target [1, Hs, Ws]``, ``v_offset [2, Hs, Ws]``, ``v_mask [1, Hs, Ws]``,
    ``e_prob [D, Hs, Ws]``, ``e_vec [D, 2, Hs, Ws]``, and ``e_mask [D, Hs, Ws]``.
    """

    def __init__(
        self,
        target_stride: Optional[int] = None,
        num_directions: int = 6,
        node_spacing: float = 12.0,
        max_edge_len: float = 24.0,
        snap_tol: float = 1e-3,
        endpoint_tol: float = 0.05,
        planarize: bool = False,
        stride: Optional[int] = None,
        gte_mode: str = "offset_21ch",
        max_degree: Optional[int] = None,
        conflict_radius: int = 5,
    ) -> None:
        self.gte_mode = gte_mode
        self.conflict_radius = conflict_radius
        self.num_directions = int(num_directions if max_degree is None else max_degree)
        self.target_stride = _stride(gte_mode, stride if stride is not None else target_stride, self.num_directions)
        self.node_spacing = float(node_spacing)
        self.max_edge_len = float(max_edge_len)
        self.snap_tol = float(snap_tol)
        self.endpoint_tol = float(endpoint_tol)
        self.planarize = bool(planarize)

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, Tensor]:
        if self.gte_mode == "official_19ch" and not self.planarize:
            nodes, edges = road_graph(vectors, self.snap_tol, self.endpoint_tol)
        else:
            nodes, edges = vectors_to_graph(vectors, self.snap_tol, self.planarize, self.endpoint_tol)
        graph = GraphFeature(nodes, edges)
        return encode_gte(
            graph,
            height=height,
            width=width,
            stride=self.target_stride,
            num_directions=self.num_directions,
            node_spacing=self.node_spacing,
            gte_mode=self.gte_mode,
            conflict_radius=self.conflict_radius,
            max_edge_len=self.max_edge_len,
        )


# ============================================================================ #
# Loss helper & model
# ============================================================================ #
def _binary_focal_loss(logits: Tensor, target: Tensor, gamma: float = 2.0, alpha: float = 0.25) -> Tensor:
    """Numerically stable binary focal loss over dense spatial logits."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - pt) ** gamma * bce).mean()


@MODELS.register("sat2graph")
class Sat2GraphVectorizer(BaseLineVectorizer):
    """Sat2Graph dense Graph-Tensor Encoding (GTE) road network vectorizer.

    Parameters
    ----------
    backbone, pretrained, in_channels:
        Any registered EarthVec backbone (e.g. ``"resnet34"``, ``"resnet18"``,
        ``"hrnet_w18"``, ``"unet"``).
    target_stride:
        Spatial stride of the GTE grid (default ``4``; use ``2`` for finer resolution).
    num_directions:
        Number of directional edge bins ``D`` per grid cell (default ``6``).
    max_edge_len:
        Normalization denominator (px) for outgoing edge vectors ``e_vec``.
    vertex_threshold, edge_threshold, nms_radius, match_radius:
        Decoding parameters passed to :func:`decode_gte`.
    simplify_tolerance:
        Optional Douglas-Peucker simplification tolerance applied after decoding.
    as_lines:
        If ``True``, return :class:`LineFeature` polylines instead of a :class:`GraphFeature`.
    """

    default_encoder = "sat2graph"

    def __init__(
        self,
        backbone: Optional[Union[str, Dict[str, Any]]] = None,
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64),
        feat_channels: int = 64,
        target_stride: Optional[int] = None,
        num_directions: int = 6,
        max_edge_len: float = 24.0,
        vertex_threshold: float = 0.35,
        edge_threshold: float = 0.35,
        nms_radius: int = 2,
        match_radius: float = 10.0,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        simplify_tolerance: float = 0.0,
        as_lines: bool = False,
        loss_weights: Optional[Dict[str, float]] = None,
        gte_mode: str = "offset_21ch",
        max_degree: Optional[int] = None,
        angle_weight: float = 100.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.gte_mode = gte_mode
        self.angle_weight = angle_weight
        self.num_directions = int(num_directions if max_degree is None else max_degree)
        self.target_stride = _stride(gte_mode, target_stride, self.num_directions)
        if backbone is None:
            backbone = "dla_sat2graph" if gte_mode == "official_19ch" else "resnet34"
        self.max_edge_len = float(max_edge_len)
        self.vertex_threshold = float(vertex_threshold)
        self.edge_threshold = float(edge_threshold)
        self.nms_radius = int(nms_radius)
        self.match_radius = float(match_radius)
        self.use_focal_loss = bool(use_focal_loss)
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)
        self.simplify_tolerance = float(simplify_tolerance)
        self.as_lines = bool(as_lines)

        bb_cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        bb_cfg.setdefault("pretrained", pretrained)
        bb_cfg.setdefault("in_channels", in_channels)
        self.backbone = build_backbone(bb_cfg)
        if gte_mode == "official_19ch":
            if self.backbone.strides != [1]:
                raise ValueError("official_19ch needs a full-resolution DLA backbone")
            self.gte_head = nn.Conv2d(self.backbone.out_channels[0], 19, 3, padding=1)
            self.loss_weights = {"v": 1.0, "e": 10.0, "evec": 1000.0}
            self.loss_weights.update(loss_weights or {})
            return
        self.decoder = UNetDecoder(
            self.backbone.out_channels,
            self.backbone.strides,
            decoder_channels,
            out_channels=feat_channels,
            final_stride=self.target_stride,
        )
        c = self.decoder.out_channels
        self.v_head = make_head(c, 1, c, bias_init=-2.19)
        self.voff_head = make_head(c, 2, c)
        self.e_head = make_head(c, self.num_directions, c, bias_init=-2.19)
        self.evec_head = make_head(c, 2 * self.num_directions, c)

        self.loss_weights = {"v": 1.0, "voff": 1.0, "e": 1.0, "evec": 1.0}
        self.loss_weights.update(loss_weights or {})

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        """Run backbone + U-Net decoder + GTE heads (pure tensor ops, ONNX friendly)."""
        if self.gte_mode == "official_19ch":
            return {"gte": self.gte_head(self.backbone(image)[0])}
        h, w = image.shape[-2], image.shape[-1]
        target_h = (h + self.target_stride - 1) // self.target_stride
        target_w = (w + self.target_stride - 1) // self.target_stride
        feat = self.decoder(self.backbone(image))
        feat = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return {
            "v_logits": self.v_head(feat),
            "v_offset": torch.tanh(self.voff_head(feat)),
            "e_logits": self.e_head(feat),
            "e_vec": torch.tanh(self.evec_head(feat)),
        }

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Compute Sat2Graph GTE supervision losses."""
        if self.gte_mode == "official_19ch":
            # A single logit is the difference of the release's foreground/background
            # logits. Vector targets are linear, normalized by max_edge_len.
            vertex, edges, vectors = split_gte(outputs["gte"].float())
            v_gt, e_gt, vec_gt = split_gte(batch["gte"].to(vertex))
            soft = v_gt.clamp_min(0.01)
            losses = {
                "loss_v": F.binary_cross_entropy_with_logits(vertex, v_gt),
                "loss_e": (soft * F.binary_cross_entropy_with_logits(edges, e_gt, reduction="none")).mean(),
                "loss_evec": (soft[:, :, None] * (vectors - vec_gt).square()).mean(),
            }
            losses["loss"] = sum(self.loss_weights[k[5:]] * v for k, v in losses.items())
            return losses
        v_logits = outputs["v_logits"]
        v_target = batch["v_target"].to(v_logits).reshape(v_logits.shape)
        if self.use_focal_loss:
            loss_v = _binary_focal_loss(v_logits, v_target, gamma=self.focal_gamma, alpha=self.focal_alpha)
        else:
            loss_v = F.binary_cross_entropy_with_logits(v_logits, v_target)

        v_mask = batch["v_mask"].to(v_logits).reshape(v_logits.shape)
        v_denom = v_mask.sum().clamp(min=1.0)
        gt_voff = batch["v_offset"].to(v_logits)
        loss_voff = ((outputs["v_offset"] - gt_voff).abs().sum(dim=1, keepdim=True) * v_mask).sum() / (2.0 * v_denom)

        e_logits = outputs["e_logits"]
        gt_eprob = batch["e_prob"].to(e_logits)
        e_bce = F.binary_cross_entropy_with_logits(e_logits, gt_eprob, reduction="none")
        loss_e = (e_bce * v_mask).sum() / (v_denom * float(self.num_directions))

        bsz, _, hs, ws = e_logits.shape
        pred_evec = outputs["e_vec"].reshape(bsz, self.num_directions, 2, hs, ws)
        gt_evec = batch["e_vec"].to(pred_evec).reshape(bsz, self.num_directions, 2, hs, ws)
        e_mask = batch["e_mask"].to(pred_evec)
        e_denom = e_mask.sum().clamp(min=1.0)
        loss_evec = ((pred_evec - gt_evec).abs().sum(dim=2) * e_mask).sum() / (2.0 * e_denom)

        w = self.loss_weights
        total = (
            w.get("v", 1.0) * loss_v
            + w.get("voff", 1.0) * loss_voff
            + w.get("e", 1.0) * loss_e
            + w.get("evec", 1.0) * loss_evec
        )
        return {
            "loss_v": loss_v,
            "loss_voff": loss_voff,
            "loss_e": loss_e,
            "loss_evec": loss_evec,
            "loss": total,
        }

    @torch.no_grad()
    def postprocess(
        self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None
    ) -> List[VectorCollection]:
        """Decode GTE predictions into one pixel-space :class:`VectorCollection` per image."""
        if self.gte_mode == "official_19ch":
            v_logits, e_logits, e_vec = split_gte(outputs["gte"].float())
            v_offset = None
        else:
            v_logits, e_logits = outputs["v_logits"].float(), outputs["e_logits"].float()
            v_offset, e_vec = outputs["v_offset"].float(), outputs["e_vec"].float()
        bsz, _, hs, ws = v_logits.shape
        h, w = hs * self.target_stride, ws * self.target_stride
        if batch is not None and isinstance(batch.get("image"), Tensor):
            h, w = int(batch["image"].shape[-2]), int(batch["image"].shape[-1])
        metas = batch_metas(batch, bsz, h, w)

        v_prob = torch.sigmoid(v_logits)
        e_prob = torch.sigmoid(e_logits)

        results: List[VectorCollection] = []
        for b in range(bsz):
            gf = decode_gte(
                v_prob[b, 0],
                None if v_offset is None else v_offset[b],
                e_prob[b],
                e_vec[b],
                stride=self.target_stride,
                max_edge_len=self.max_edge_len,
                vertex_threshold=self.vertex_threshold,
                edge_threshold=self.edge_threshold,
                nms_radius=self.nms_radius,
                match_radius=self.match_radius,
                gte_mode=self.gte_mode,
                angle_weight=self.angle_weight,
                image_size=(min(h, metas[b].height), min(w, metas[b].width)),
            )
            if len(gf.edges) == 0:
                results.append(VectorCollection([], metas[b]))
                continue
            nodes, edges, scores = gf.nodes, gf.edges, gf.edge_scores
            if self.simplify_tolerance > 0:
                nodes, edges = simplify_graph(nodes, edges, self.simplify_tolerance)
                scores = None
            results.append(graph_to_collection(nodes, edges, scores, metas[b], self.as_lines))
        return results


__all__ = [
    "encode_gte",
    "split_gte",
    "decode_gte",
    "Sat2GraphEncoder",
    "Sat2GraphVectorizer",
]
