"""Road graph prediction with either a lightweight backbone or SAM-Road ViT-B."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import VectorCollection
from earthvec.models.backbones.base import Backbone
from earthvec.models.backbones.sam_vit import ImageEncoderViT
from earthvec.models.base import BaseLineVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder
from earthvec.postprocess.line_extract import (
    compact_graph,
    graph_to_collection,
    graph_to_polylines,
    node_degrees,
    vectors_to_graph,
)

from .centerline_vec import build_line_backbone, heatmap_focal_loss, make_head
from .encoders import GraphEncoder, gaussian_heatmap, rasterize_lines
from .sam_topology import BilinearSampler, TopoNet, load_encoder_weights, map_decoder, read_weights


@ENCODERS.register("sam_road")
class SAMRoadEncoder(GraphEncoder):
    """GraphEncoder targets plus a pixel-aligned keypoint heatmap and road mask."""

    def __init__(self, line_width: int = 3, architecture: str = "mini", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.line_width = int(line_width)
        self.architecture = architecture

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, Tensor]:
        targets = super().encode(vectors, height, width)
        # Rasterise the full graph, not the potentially truncated supervision graph.
        nodes, edges = vectors_to_graph(vectors, self.snap_tol, self.planarize, self.endpoint_tol)
        road = rasterize_lines(graph_to_polylines(nodes, edges), height, width, self.line_width)
        targets["keypoint_heatmap"] = targets["node_heatmap"]
        if self.architecture == "official":
            keypoints = nodes[node_degrees(len(nodes), edges) != 2]
            heat = gaussian_heatmap(keypoints, height, width, self.sigma)
            targets["keypoint_heatmap"] = torch.from_numpy(heat)[None]
        targets["road_mask"] = torch.from_numpy(road.astype(np.float32))[None]
        return targets


class _MiniViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: Tensor) -> Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
        x = x + self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.norm2(x))


class MiniViTBackbone(Backbone):
    """Small convolution/ViT pyramid; neither variant is an official SAM backbone."""

    def __init__(self, variant: str = "vit_tiny", in_channels: int = 3, pretrained: bool = False) -> None:
        super().__init__()
        if variant not in ("vit_tiny", "vit_base"):
            raise ValueError("MiniViT variant must be vit_tiny or vit_base")
        if pretrained:
            raise ValueError("MiniViT has no pretrained SAM weights; use pretrained=False")
        channels = [24, 48, 96, 128] if variant == "vit_tiny" else [32, 64, 128, 192]
        self.out_channels = channels
        self.strides = [4, 8, 16, 32]
        self.stem = nn.Sequential(nn.Conv2d(in_channels, channels[0], 7, 4, 3), nn.GELU())
        self.down1 = nn.Sequential(nn.Conv2d(channels[0], channels[1], 3, 2, 1), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(channels[1], channels[2], 3, 2, 1), nn.GELU())
        self.position = nn.Conv2d(channels[2], channels[2], 3, padding=1, groups=channels[2])
        self.blocks = nn.Sequential(*[_MiniViTBlock(channels[2], 4) for _ in range(2 if variant == "vit_tiny" else 4)])
        self.down3 = nn.Sequential(nn.Conv2d(channels[2], channels[3], 3, 2, 1), nn.GELU())

    def forward(self, image: Tensor) -> List[Tensor]:
        c1 = self.stem(image)
        c2 = self.down1(c1)
        c3 = self.down2(c2)
        b, c, h, w = c3.shape
        tokens = (c3 + self.position(c3)).flatten(2).transpose(1, 2)
        c3 = self.blocks(tokens).transpose(1, 2).reshape(b, c, h, w)
        return [c1, c2, c3, self.down3(c3)]


class TopoNetEdgeClassifier(nn.Module):
    """Sample segments in INPUT pixel coordinates, then attend over neighbors per source."""

    def __init__(
        self,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_sample_pts: int = 5,
        radius: float = 40.0,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if radius <= 0 or num_sample_pts < 2 or num_layers < 1:
            raise ValueError("radius must be positive, num_sample_pts >= 2 and num_layers >= 1")
        self.radius = float(radius)
        self.num_sample_pts = int(num_sample_pts)
        self.proj = nn.Linear(embed_dim * self.num_sample_pts + 3, hidden_dim)
        layer = nn.TransformerEncoderLayer(hidden_dim, num_heads, hidden_dim * 2, dropout=0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_dim, 1)

    def geometry(self, src: Tensor, dst: Tensor) -> Tensor:
        delta = (dst - src) / self.radius
        return torch.cat([delta, torch.linalg.vector_norm(delta, dim=-1, keepdim=True)], dim=-1)

    def sample_segments(self, features: Tensor, src: Tensor, dst: Tensor, image_size: Tuple[int, int]) -> Tensor:
        b, m, k, _ = src.shape
        h, w = image_size
        t = torch.linspace(0, 1, self.num_sample_pts, device=features.device, dtype=features.dtype)
        pts = src[..., None, :] + (dst - src)[..., None, :] * t[:, None]
        # Corner-convention coordinates: pixel centers are x+0.5, y+0.5.
        grid = torch.stack([2 * pts[..., 0] / w - 1, 2 * pts[..., 1] / h - 1], dim=-1)
        sampled = F.grid_sample(features, grid.reshape(b, m * k, self.num_sample_pts, 2),
                                padding_mode="border", align_corners=False)
        return sampled.permute(0, 2, 3, 1).reshape(b, m, k, -1)

    def zero_loss(self, features: Tensor) -> Tensor:
        return features.sum() * 0 + sum(p.sum() * 0 for p in self.parameters())

    def forward(
        self,
        features: Tensor,
        src: Tensor,
        dst: Tensor,
        image_size: Tuple[int, int],
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if src.shape != dst.shape or src.ndim != 4 or src.shape[-1] != 2 or src.shape[0] != features.shape[0]:
            raise ValueError("src and dst must have shape [B,M,K,2] matching features batch")
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("image_size must be the positive INPUT (height, width)")
        b, m, k, _ = src.shape
        valid = torch.ones((b, m, k), dtype=torch.bool, device=features.device) if mask is None else mask.to(
            device=features.device, dtype=torch.bool
        )
        if valid.shape != (b, m, k):
            raise ValueError("mask must have shape [B,M,K], True for valid candidates")
        if b == 0 or m == 0 or k == 0:
            return features.new_zeros((b, m, k)) + self.zero_loss(features)
        # Ignore even NaN coordinates in padding before sampling or computing geometry.
        src = torch.where(valid[..., None], src.to(features), 0.0)
        dst = torch.where(valid[..., None], dst.to(features), 0.0)
        sampled = self.sample_segments(features, src, dst, image_size)
        tokens = self.proj(torch.cat([sampled, self.geometry(src, dst)], dim=-1))
        tokens = tokens.masked_fill(~valid[..., None], 0).reshape(b * m, k, -1)
        padding = ~valid.reshape(b * m, k)
        # One unmasked zero token prevents NaNs in empty attention rows.
        first = torch.arange(k, device=features.device) == 0
        safe_padding = padding & ~(padding.all(1, keepdim=True) & first[None])
        encoded = self.transformer(tokens, src_key_padding_mask=safe_padding)
        logits = self.head(encoded).reshape(b, m, k)
        return logits.masked_fill(~valid, 0.0)


def candidate_neighbors(
    nodes: Tensor, radius: float, max_neighbors: int, adjacency: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Directed nearest neighbors; training always retains GT positives, including long edges."""
    n = len(nodes)
    if n < 2:
        return (torch.empty((n, 0), dtype=torch.long, device=nodes.device),
                torch.empty((n, 0), dtype=torch.bool, device=nodes.device))
    distance = torch.cdist(nodes.float(), nodes.float())
    diagonal = torch.eye(n, dtype=torch.bool, device=nodes.device)
    allowed = (distance <= radius) & ~diagonal
    k = min(max_neighbors, n - 1)
    if adjacency is not None:
        positives = adjacency & ~diagonal
        allowed |= positives
        # Room for every positive and at least one negative where available.
        k = min(max(k, int(positives.sum(1).max()) + 1), n - 1)
        distance = distance.masked_fill(positives, -1.0)
    values, indices = distance.masked_fill(~allowed, float("inf")).topk(k, largest=False, dim=1)
    return indices, torch.isfinite(values)


@MODELS.register("sam_road")
class SAMRoadVectorizer(BaseLineVectorizer):
    """Dense road/keypoint prediction and a separately supervised topology classifier."""

    default_encoder = "sam_road"

    def __init__(
        self,
        backbone: Optional[Union[str, Dict[str, Any]]] = None,
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (64, 32, 16),
        feat_channels: int = 32,
        embed_dim: int = 32,
        edge_hidden: int = 64,
        num_sample_pts: int = 5,
        edge_radius: float = 40.0,
        max_neighbors: Optional[int] = None,
        num_heads: int = 4,
        num_layers: int = 2,
        max_nodes: int = 512,
        max_train_nodes: int = 512,
        node_threshold: Optional[float] = None,
        nms_radius: Optional[float] = None,
        edge_threshold: float = 0.5,
        node_jitter: float = 0.0,
        as_lines: bool = False,
        loss_weights: Optional[Dict[str, float]] = None,
        architecture: str = "mini",
        image_size: int = 512,
        neighbor_radius: Optional[float] = None,
        road_threshold: float = 0.364,
        road_nms_radius: float = 16.0,
    ) -> None:
        super().__init__()
        if architecture not in ("mini", "official"):
            raise ValueError("architecture must be mini or official")
        self.architecture = architecture
        official = architecture == "official"
        if backbone is None:
            backbone = "sam_vit_b" if official else "vit_tiny"
        if max_neighbors is None:
            max_neighbors = 16 if official else 8
        if nms_radius is None:
            nms_radius = 8.0 if official else 4.0
        if node_threshold is None:
            node_threshold = 0.248 if official else 0.3
        if neighbor_radius is None:
            neighbor_radius = 64.0 if official else edge_radius
        if neighbor_radius <= 0 or road_nms_radius < 0:
            raise ValueError("neighbor_radius must be positive and road_nms_radius nonnegative")
        self.road_threshold = road_threshold
        self.road_nms_radius = road_nms_radius
        if max_neighbors < 1 or max_nodes < 1 or max_train_nodes < 1 or nms_radius < 0 or node_jitter < 0:
            raise ValueError("node/neighbor limits must be positive, NMS radius and jitter nonnegative")
        self.in_channels = int(in_channels)
        cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        name = cfg.pop("type")
        cfg.setdefault("pretrained", pretrained)
        cfg.setdefault("in_channels", in_channels)
        if official:
            if name != "sam_vit_b":
                raise ValueError("official SAM-Road requires sam_vit_b")
            cfg.setdefault("img_size", image_size)
            self.image_encoder = ImageEncoderViT(**cfg)
            if self.image_encoder.patch_size != 16:
                raise ValueError("SAM-Road map_decoder requires patch_size=16")
            self.image_size = self.image_encoder.img_size
            channels = self.image_encoder.out_channels[0]
            self.map_decoder = map_decoder(channels)
            self.bilinear_sampler = BilinearSampler()
            self.topo_net = TopoNet(channels)
        else:
            if name in ("vit_tiny", "vit_base"):
                self.backbone = MiniViTBackbone(name, **cfg)
            else:
                self.backbone = build_line_backbone({"type": name, **cfg}, pretrained, in_channels)
            self.decoder = UNetDecoder(self.backbone.out_channels, self.backbone.strides,
                                       decoder_channels, feat_channels, final_stride=4)
            self.keypoint_head = make_head(feat_channels, 1, feat_channels, bias_init=-2.19)
            self.road_head = make_head(feat_channels, 1, feat_channels)
            self.embed_head = nn.Conv2d(feat_channels, embed_dim, 1)
            self.topo_net = TopoNetEdgeClassifier(embed_dim, edge_hidden, num_sample_pts, neighbor_radius, num_heads, num_layers)
        self.edge_radius = self.neighbor_radius = float(neighbor_radius)
        self.max_neighbors = int(max_neighbors)
        self.max_nodes = int(max_nodes)
        self.max_train_nodes = int(max_train_nodes)
        self.node_threshold = float(node_threshold)
        self.nms_radius = float(nms_radius)
        self.edge_threshold = float(edge_threshold)
        self.node_jitter = float(node_jitter)
        self.as_lines = as_lines
        mask_weight = 0.5 if official else 1.0
        self.loss_weights = {"keypoint": mask_weight, "road": mask_weight, "topology": 1.0}
        self.loss_weights.update(loss_weights or {})

    def load_sam_backbone(self, checkpoint_path, *, interpolation="bicubic"):
        """Import Meta image_encoder weights. Use bilinear to reproduce htcr initialization."""
        if self.architecture != "official":
            raise ValueError("SAM weights require architecture='official'")
        return load_encoder_weights(self.image_encoder, checkpoint_path, interpolation)

    @classmethod
    def from_official(cls, checkpoint_path, **kwargs):
        """Load a complete htcr/sam_road checkpoint at its trained patch resolution."""
        weights = read_weights(checkpoint_path)
        pos = weights.get("image_encoder.pos_embed")
        if pos is None or pos.ndim != 4:
            raise RuntimeError("Missing or invalid image_encoder.pos_embed")
        kwargs.setdefault("image_size", pos.shape[1] * 16)
        kwargs.setdefault("architecture", "official")
        if kwargs["architecture"] != "official":
            raise ValueError("Official SAM-Road weights require architecture='official'")
        model = cls(**kwargs)
        model.load_state_dict(weights, strict=True)
        return model

    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        if self.architecture == "official":
            features = self.image_encoder(image)
            masks = self.map_decoder(features)[:, :, :image.shape[2], :image.shape[3]]
            return {"keypoint_logits": masks[:, :1], "road_logits": masks[:, 1:], "image_embed": features}
        features = self.decoder(self.backbone(image))
        return {
            "keypoint_logits": F.interpolate(self.keypoint_head(features), size=image.shape[-2:],
                                             mode="bilinear", align_corners=False),
            "road_logits": F.interpolate(self.road_head(features), size=image.shape[-2:],
                                         mode="bilinear", align_corners=False),
            "image_embed": self.embed_head(features),
        }

    def score_neighbors(
        self, features: Tensor, nodes: Tensor, image_size: Tuple[int, int], adjacency: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if self.architecture == "official":
            # Ground truth labels candidates, never changes the candidate set.
            indices, mask = candidate_neighbors(nodes, self.neighbor_radius, self.max_neighbors)
            src = torch.arange(len(nodes), device=nodes.device)[:, None].expand_as(indices)
            pairs = torch.stack((src, indices), -1)
            sampled = self.bilinear_sampler(features[None], nodes[None])
            logits, _ = self.topo_net(nodes[None], sampled, pairs[None], mask[None])
            return indices, mask, logits[0, ..., 0]
        indices, mask = candidate_neighbors(nodes, self.edge_radius, self.max_neighbors, adjacency)
        src = nodes[:, None].expand(-1, indices.shape[1], -1)
        dst = nodes[indices]
        logits = self.topo_net(features[None], src[None], dst[None], image_size, mask[None])[0]
        return indices, mask, logits

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        keypoint = outputs["keypoint_logits"]
        road = outputs["road_logits"]
        keypoint_loss = F.binary_cross_entropy_with_logits if self.architecture == "official" else heatmap_focal_loss
        losses = {
            "loss_keypoint": keypoint_loss(keypoint, batch["keypoint_heatmap"].to(keypoint)),
            "loss_road": F.binary_cross_entropy_with_logits(road, batch["road_mask"].to(road)),
            "loss_topology": self._topology_loss(outputs["image_embed"], batch, keypoint.shape[-2:]),
        }
        losses["loss"] = sum(self.loss_weights[name[5:]] * loss for name, loss in losses.items())
        return losses

    def _topology_loss(self, embedding: Tensor, batch: Dict[str, Any], image_size: Tuple[int, int]) -> Tensor:
        logits_list, labels_list = [], []
        h, w = image_size
        for b in range(embedding.shape[0]):
            n = min(int(batch["num_nodes"][b]), batch["graph_nodes"].shape[1], self.max_train_nodes)
            if n < 2:
                continue
            nodes = batch["graph_nodes"][b, :n].to(embedding)
            ne = int(batch["num_edges"][b])
            edges = batch["graph_edges"][b, :ne].to(device=embedding.device, dtype=torch.long)
            edges = edges[((edges >= 0) & (edges < n)).all(1)]
            adjacency = torch.zeros((n, n), dtype=torch.bool, device=embedding.device)
            adjacency[edges[:, 0], edges[:, 1]] = True
            adjacency[edges[:, 1], edges[:, 0]] = True
            if self.training and self.node_jitter:
                nodes = nodes + torch.randn_like(nodes) * self.node_jitter
            nodes = torch.stack([nodes[:, 0].clamp(0, w), nodes[:, 1].clamp(0, h)], dim=-1)
            indices, mask, logits = self.score_neighbors(embedding[b], nodes, image_size, adjacency)
            labels = adjacency.gather(1, indices)
            logits_list.append(logits[mask])
            labels_list.append(labels[mask].to(logits))
        if not logits_list or not any(logits.numel() for logits in logits_list):
            return self.topo_net.zero_loss(embedding)
        logits, labels = torch.cat(logits_list), torch.cat(labels_list)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if self.architecture == "official":
            return loss.mean()
        pos = labels > 0.5
        terms = [loss[subset].mean() for subset in (pos, ~pos) if subset.any()]
        return torch.stack(terms).mean()

    def extract_nodes(self, keypoint_logits: Tensor) -> Tuple[Tensor, Tensor]:
        heat = keypoint_logits.float().sigmoid()
        _, h, w = heat.shape
        peaks = heat * (heat == F.max_pool2d(heat[None], 3, 1, 1)[0])
        scores, indices = peaks.flatten().topk(min(self.max_nodes * 4, h * w))
        selected = scores > self.node_threshold
        scores, indices = scores[selected], indices[selected]
        nodes = torch.stack([indices % w + 0.5, indices // w + 0.5], dim=-1).float()
        keep = []
        suppressed = torch.zeros(len(nodes), dtype=torch.bool, device=nodes.device)
        for i in range(len(nodes)):
            if bool(suppressed[i]):
                continue
            keep.append(i)
            if len(keep) >= self.max_nodes:
                break
            suppressed |= torch.linalg.vector_norm(nodes - nodes[i], dim=-1) < self.nms_radius
        keep_tensor = torch.tensor(keep, dtype=torch.long, device=nodes.device)
        return nodes[keep_tensor], scores[keep_tensor]

    def _road_nodes(self, keypoints: Tensor, roads: Tensor) -> Tensor:
        """Greedy disk NMS with intersections taking priority over road pixels."""
        h, w = roads.shape[-2:]
        occupied = np.zeros((h, w), dtype=bool)
        nodes = []
        for logits, threshold, radius in (
            (keypoints, self.node_threshold, self.nms_radius),
            (roads, self.road_threshold, self.road_nms_radius),
        ):
            score = logits[0].float().sigmoid().cpu().numpy()
            ys, xs = np.nonzero(score > threshold)
            order = np.argsort(-score[ys, xs], kind="stable")
            r = int(np.ceil(radius))
            dy, dx = np.ogrid[-r:r+1, -r:r+1]
            disk = dx**2 + dy**2 <= radius**2
            for i in order:
                y, x = ys[i], xs[i]
                if occupied[y, x]:
                    continue
                nodes.append((x+0.5, y+0.5))
                if len(nodes) >= self.max_nodes:
                    break
                y0, x0 = max(0, y-r), max(0, x-r)
                y1, x1 = min(h, y+r+1), min(w, x+r+1)
                occupied[y0:y1, x0:x1] |= disk[y0-y+r:y1-y+r, x0-x+r:x1-x+r]
            if len(nodes) >= self.max_nodes:
                break
        return keypoints.new_tensor(nodes, dtype=torch.float32).reshape(-1, 2)

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        keypoint = outputs["keypoint_logits"]
        bsize, _, h, w = keypoint.shape
        metas = batch_metas(batch, bsize, h, w)
        results = []
        for b in range(bsize):
            if self.architecture == "official":
                nodes = self._road_nodes(keypoint[b], outputs["road_logits"][b])
            else:
                nodes, _ = self.extract_nodes(keypoint[b])
            indices, mask, logits = self.score_neighbors(outputs["image_embed"][b].float(), nodes, (h, w))
            src = torch.arange(len(nodes), device=nodes.device)[:, None].expand_as(indices)
            pairs = torch.stack([src[mask], indices[mask]], dim=-1).sort(dim=-1).values
            unique, inverse = torch.unique(pairs, dim=0, return_inverse=True)
            # Average both directed predictions when both endpoints propose the edge.
            probs = logits[mask].sigmoid()
            scores = probs.new_zeros(len(unique)).scatter_add_(0, inverse, probs)
            counts = probs.new_zeros(len(unique)).scatter_add_(0, inverse, torch.ones_like(probs))
            scores = scores / counts.clamp_min(1)
            selected = scores > self.edge_threshold
            edges = unique[selected].cpu().numpy()
            scores_np = scores[selected].cpu().numpy()
            nodes_np, edges_np = compact_graph(nodes.cpu().numpy().astype(np.float64), edges)
            results.append(graph_to_collection(nodes_np, edges_np, scores_np, metas[b], self.as_lines))
        return results


__all__ = ["SAMRoadEncoder", "MiniViTBackbone", "TopoNetEdgeClassifier", "SAMRoadVectorizer", "candidate_neighbors"]
