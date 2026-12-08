"""GraphVec: node detection + learned edge scoring for direct road-graph prediction.

``forward_raw`` (ONNX friendly, dense only) predicts

* ``node_logits`` ``[B,1,H,W]`` – keypoint heatmap of graph vertices (junctions, end points
  and points densified every ``node_spacing`` px along roads),
* ``node_offset`` ``[B,2,H,W]`` – sub-pixel offset of the vertex w.r.t. the pixel centre,
* ``embedding`` ``[B,D,H,W]`` – dense per-pixel embedding used to score edges.

Edge prediction is done by a separate small :class:`EdgeHead` (see :meth:`GraphVec.score_edges`)
on top of candidate node pairs within ``edge_radius``: node features, features sampled along the
segment and a symmetric geometric encoding are fed to an MLP (or a tiny transformer) producing
an adjacency logit. Training uses jittered ground-truth vertices and the GT adjacency; at
inference the top-K NMS peaks are used. The design can be extended to RNGDet++ / SAM-Road
style decoders.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import VectorCollection
from earthvec.models.base import BaseLineVectorizer, batch_metas
from earthvec.postprocess.line_extract import compact_graph, graph_to_collection, simplify_graph

from . import encoders as _encoders  # noqa: F401  (registers the "graph" encoder)
from .centerline_vec import DenseLineNet, heatmap_focal_loss, make_head


def candidate_pairs(nodes: Tensor, radius: float, max_neighbors: int = 8) -> Tensor:
    """Unique undirected pairs ``(i<j)`` of nodes within ``radius`` (k-nearest per node)."""
    K = nodes.shape[0]
    if K < 2:
        return torch.zeros((0, 2), dtype=torch.long, device=nodes.device)
    d = torch.cdist(nodes.float(), nodes.float())
    d.fill_diagonal_(float("inf"))
    d = d.masked_fill(d > radius, float("inf"))
    k = min(int(max_neighbors), K - 1)
    vals, idx = d.topk(k, dim=1, largest=False)
    valid = torch.isfinite(vals)
    src = torch.arange(K, device=nodes.device)[:, None].expand(-1, k)
    pairs = torch.stack([src[valid], idx[valid]], dim=1)
    if pairs.numel() == 0:
        return pairs.reshape(0, 2).long()
    pairs = torch.sort(pairs, dim=1).values
    return torch.unique(pairs, dim=0).long()


def sample_features(features: Tensor, points: Tensor) -> Tensor:
    """Bilinearly sample ``features`` ``[D,H,W]`` at pixel-space ``points`` ``[..., 2]`` -> ``[..., D]``."""
    D, H, W = features.shape
    shape = points.shape[:-1]
    pts = points.reshape(1, -1, 1, 2).to(features)
    grid = torch.stack([pts[..., 0] / W * 2 - 1, pts[..., 1] / H * 2 - 1], dim=-1)
    out = F.grid_sample(features[None], grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, :, 0].t().reshape(*shape, D)


class EdgeHead(nn.Module):
    """Scores candidate edges from a dense embedding.

    ``head_type="mlp"`` uses an order-invariant aggregation (``f_i + f_j``, ``|f_i - f_j|``,
    mean / max of features sampled along the segment, doubled-angle geometry). ``"transformer"``
    runs a tiny transformer over ``[node_i, samples..., node_j]`` tokens and averages both
    orientations so the score stays symmetric.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        hidden: int = 128,
        num_samples: int = 8,
        radius: float = 40.0,
        head_type: str = "mlp",
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if head_type not in ("mlp", "transformer"):
            raise ValueError("head_type must be 'mlp' or 'transformer'")
        self.num_samples = int(num_samples)
        self.radius = float(radius)
        self.head_type = head_type
        self.proj = nn.Sequential(nn.Linear(embed_dim, hidden), nn.ReLU(inplace=True))
        self.geo = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(inplace=True))
        if head_type == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(5 * hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1)
            )
        else:
            self.pos = nn.Parameter(torch.zeros(1, self.num_samples + 2, hidden))
            layer = nn.TransformerEncoderLayer(hidden, num_heads, hidden * 2, dropout=0.0, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers)
            self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, features: Tensor, nodes: Tensor, pairs: Tensor) -> Tensor:
        """``features`` ``[D,H,W]``, ``nodes`` ``[K,2]`` (pixel), ``pairs`` ``[P,2]`` -> logits ``[P]``."""
        if pairs.numel() == 0:
            return features.new_zeros((0,))
        a, b = nodes[pairs[:, 0]].to(features), nodes[pairs[:, 1]].to(features)
        t = torch.linspace(0, 1, self.num_samples + 2, device=features.device, dtype=features.dtype)
        pts = a[:, None] + t[None, :, None] * (b - a)[:, None]  # [P, S+2, 2]
        f = self.proj(sample_features(features, pts))  # [P, S+2, h]
        d = b - a
        L = d.norm(dim=1, keepdim=True).clamp(min=1e-6)
        geo = torch.cat([L / self.radius, (d[:, :1] ** 2 - d[:, 1:] ** 2) / L**2, 2 * d[:, :1] * d[:, 1:] / L**2], dim=1)
        g = self.geo(geo)
        if self.head_type == "mlp":
            fi, fj, line = f[:, 0], f[:, -1], f[:, 1:-1]
            x = torch.cat([fi + fj, (fi - fj).abs(), line.mean(1), line.max(1).values, g], dim=1)
            return self.mlp(x).squeeze(1)
        logits = []
        for seq in (f, f.flip(1)):
            h = self.encoder(seq + self.pos + g[:, None])
            logits.append(self.out(torch.cat([h.mean(1), g], dim=1)).squeeze(1))
        return 0.5 * (logits[0] + logits[1])


@MODELS.register("graph_vec")
class GraphVec(BaseLineVectorizer):
    """Keypoint heatmap + sub-pixel offsets + learned edge classifier -> road graph.

    Parameters
    ----------
    edge_radius, max_neighbors:
        Candidate pairs are the ``max_neighbors`` nearest nodes within ``edge_radius`` px.
    max_nodes, node_threshold, nms_radius:
        Inference node extraction (top-K peaks above threshold, greedy radius NMS).
    edge_threshold:
        Adjacency probability threshold.
    node_jitter:
        Std (px) of Gaussian noise added to GT nodes when training the edge head.
    """

    default_encoder = "graph"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet34",
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64),
        feat_channels: int = 64,
        embed_dim: int = 64,
        edge_radius: float = 40.0,
        max_neighbors: int = 8,
        num_line_samples: int = 8,
        edge_hidden: int = 128,
        edge_head_type: str = "mlp",
        max_nodes: int = 512,
        node_threshold: float = 0.3,
        nms_radius: float = 4.0,
        edge_threshold: float = 0.5,
        max_degree: int = 4,
        node_jitter: float = 1.0,
        max_train_nodes: int = 512,
        simplify_tolerance: float = 0.0,
        as_lines: bool = False,
        loss_weights: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.net = DenseLineNet(backbone, pretrained, in_channels, decoder_channels, feat_channels)
        c = self.net.out_channels
        self.node_head = make_head(c, 1, c, bias_init=-2.19)
        self.offset_head = make_head(c, 2, c)
        self.embed_head = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, embed_dim, 1))
        self.edge_head = EdgeHead(embed_dim, edge_hidden, num_line_samples, edge_radius, edge_head_type)
        self.edge_radius = float(edge_radius)
        self.max_neighbors = int(max_neighbors)
        self.max_nodes = int(max_nodes)
        self.node_threshold = float(node_threshold)
        self.nms_radius = float(nms_radius)
        self.edge_threshold = float(edge_threshold)
        self.max_degree = int(max_degree)
        self.node_jitter = float(node_jitter)
        self.max_train_nodes = int(max_train_nodes)
        self.simplify_tolerance = float(simplify_tolerance)
        self.as_lines = as_lines
        self.loss_weights = {"node": 1.0, "offset": 1.0, "edge": 1.0}
        self.loss_weights.update(loss_weights or {})

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        f = self.net(image)
        return {
            "node_logits": self.node_head(f),
            "node_offset": torch.sigmoid(self.offset_head(f)) - 0.5,
            "embedding": self.embed_head(f),
        }

    def score_edges(
        self, features: Tensor, nodes: Union[Tensor, np.ndarray], pairs: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Score candidate edges between ``nodes`` (``[K,2]`` pixel coords) of one image.

        ``features`` is the image's ``embedding`` (``[D,H,W]`` or ``[1,D,H,W]``). Returns
        ``(pairs [P,2], logits [P])``; pairs default to :func:`candidate_pairs`.
        """
        if features.dim() == 4:
            features = features[0]
        nodes = torch.as_tensor(nodes, dtype=features.dtype, device=features.device).reshape(-1, 2)
        if pairs is None:
            pairs = candidate_pairs(nodes, self.edge_radius, self.max_neighbors)
        return pairs, self.edge_head(features, nodes, pairs)

    # ------------------------------------------------------------------ #
    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        w = self.loss_weights
        nl = outputs["node_logits"]
        losses: Dict[str, Tensor] = {}
        losses["loss_node"] = heatmap_focal_loss(nl, batch["node_heatmap"].to(nl).reshape(nl.shape))
        m = batch["offset_mask"].to(nl)
        off = (outputs["node_offset"] - batch["node_offset"].to(nl)).abs().sum(1, keepdim=True)
        losses["loss_offset"] = (off * m).sum() / m.sum().clamp(min=1.0)
        losses["loss_edge"] = self._edge_loss(outputs["embedding"], batch)
        total = nl.new_zeros(())
        for k, v in losses.items():
            total = total + w.get(k[5:], 1.0) * v
        losses["loss"] = total
        return losses

    def _edge_loss(self, embedding: Tensor, batch: Dict[str, Any]) -> Tensor:
        B, _, H, W = embedding.shape
        all_logits, all_labels = [], []
        for b in range(B):
            n = int(batch["num_nodes"][b])
            ne = int(batch["num_edges"][b])
            if n < 2 or ne == 0:
                continue
            nodes = batch["graph_nodes"][b, :n].to(embedding)
            edges = batch["graph_edges"][b, :ne].to(embedding.device).long()
            keep = torch.arange(n, device=embedding.device)
            if n > self.max_train_nodes:
                keep = torch.randperm(n, device=embedding.device)[: self.max_train_nodes]
            adj = torch.zeros((n, n), dtype=torch.bool, device=embedding.device)
            adj[edges[:, 0], edges[:, 1]] = True
            adj[edges[:, 1], edges[:, 0]] = True
            nodes = nodes[keep]
            adj = adj[keep][:, keep]
            if self.training and self.node_jitter > 0:
                nodes = nodes + torch.randn_like(nodes) * self.node_jitter
            nodes = torch.stack([nodes[:, 0].clamp(0, W), nodes[:, 1].clamp(0, H)], dim=1)
            pairs, logits = self.score_edges(embedding[b], nodes)
            if len(pairs) == 0:
                continue
            all_logits.append(logits)
            all_labels.append(adj[pairs[:, 0], pairs[:, 1]].float())
        if not all_logits:
            return embedding.sum() * 0.0
        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        pos, neg = labels > 0.5, labels <= 0.5
        terms = [loss[pos].mean()] if pos.any() else []
        if neg.any():
            terms.append(loss[neg].mean())
        return torch.stack(terms).mean()

    # ------------------------------------------------------------------ #
    def extract_nodes(self, node_logits: Tensor, node_offset: Tensor) -> Tuple[Tensor, Tensor]:
        """Top-K NMS peaks of one heatmap ``[1,H,W]`` -> ``(nodes [K,2], scores [K])``."""
        heat = torch.sigmoid(node_logits.float())
        H, W = heat.shape[-2:]
        peaks = heat * (heat == F.max_pool2d(heat[None], 3, 1, 1)[0]).float()
        flat = peaks.reshape(-1)
        k = min(self.max_nodes * 4, flat.numel())
        scores, idx = flat.topk(k)
        sel = scores > self.node_threshold
        scores, idx = scores[sel], idx[sel]
        rows, cols = idx // W, idx % W
        off = node_offset.float()
        xs = cols.float() + 0.5 + off[0, rows, cols]
        ys = rows.float() + 0.5 + off[1, rows, cols]
        pts = torch.stack([xs, ys], dim=1)
        # greedy radius NMS (scores are sorted in descending order)
        keep: List[int] = []
        if len(pts):
            d = torch.cdist(pts, pts)
            suppressed = torch.zeros(len(pts), dtype=torch.bool)
            for i in range(len(pts)):
                if suppressed[i]:
                    continue
                keep.append(i)
                if len(keep) >= self.max_nodes:
                    break
                suppressed |= (d[i] < self.nms_radius).cpu()
        keep_t = torch.as_tensor(keep, dtype=torch.long, device=pts.device)
        return pts[keep_t], scores[keep_t]

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        nl = outputs["node_logits"]
        B, _, H, W = nl.shape
        metas = batch_metas(batch, B, H, W)
        results: List[VectorCollection] = []
        for b in range(B):
            nodes, _ = self.extract_nodes(nl[b], outputs["node_offset"][b])
            if len(nodes) < 2:
                results.append(VectorCollection([], metas[b]))
                continue
            pairs, logits = self.score_edges(outputs["embedding"][b].float(), nodes)
            probs = torch.sigmoid(logits)
            sel = probs > self.edge_threshold
            pairs, probs = pairs[sel].cpu().numpy(), probs[sel].cpu().numpy()
            pairs, probs = self._limit_degree(pairs, probs, len(nodes))
            nodes_np = nodes.cpu().numpy().astype(np.float64)
            if len(pairs) == 0:
                results.append(VectorCollection([], metas[b]))
                continue
            scores: Optional[np.ndarray] = probs
            n2, e2 = compact_graph(nodes_np, pairs)
            if len(e2) != len(pairs):
                scores = None
            else:
                # compact_graph sorts edges; recompute scores in the new order
                order = np.lexsort((np.sort(pairs, 1)[:, 1], np.sort(pairs, 1)[:, 0]))
                scores = probs[order]
            if self.simplify_tolerance > 0:
                n2, e2 = simplify_graph(n2, e2, self.simplify_tolerance)
                scores = None
            results.append(graph_to_collection(n2, e2, scores, metas[b], self.as_lines))
        return results

    def _limit_degree(self, pairs: np.ndarray, probs: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Keep the most confident edges so that no node exceeds ``max_degree``."""
        if self.max_degree <= 0 or len(pairs) == 0:
            return pairs, probs
        deg = np.zeros(n, dtype=np.int64)
        keep = []
        for k in np.argsort(-probs).tolist():
            i, j = pairs[k]
            if deg[i] < self.max_degree and deg[j] < self.max_degree:
                keep.append(k)
                deg[i] += 1
                deg[j] += 1
        keep_a = np.asarray(sorted(keep), dtype=np.int64)
        return pairs[keep_a].reshape(-1, 2), probs[keep_a]


__all__ = ["GraphVec", "EdgeHead", "candidate_pairs", "sample_features"]
