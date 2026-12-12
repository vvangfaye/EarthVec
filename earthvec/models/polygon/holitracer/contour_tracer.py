"""HoliTracer stage-2 contour tracer (VLRAs model).

Port of ``earthvec/vector/models`` (``VLROffset``, ``VLRCls``, ``VLRAsModel``):
a frozen backbone produces a stride-``down_ratio`` feature map of an image crop; point features
are bilinearly sampled along a window of ``num_points`` contour points; ``num_evolve``
transformer "evolvers" iteratively regress point offsets; a transformer classifier predicts
per-point corner logits from point features, coordinates and multi-neighbourhood vertex angles.

Sub-module and parameter names inside :class:`VLROffset` / :class:`VLRCls` are identical to
the original so that legacy checkpoints map with simple prefix renaming
(``evolve_vlr{i}.`` -> ``evolvers.{i}.``, ``vlr_cls.`` -> ``classifier.``).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "PositionalEncoding",
    "VLROffset",
    "VLRCls",
    "PolygonSequenceTracer",
    "sample_point_features",
    "canonical_points",
    "polygon_angles",
]


# ============================================================================ #
# Point-sequence helpers (vectorised versions of vector/models/utils.py)
# ============================================================================ #
def sample_point_features(features: Tensor, points: Tensor) -> Tensor:
    """Bilinearly sample ``features[B, C, H, W]`` at ``points[B, N, 2]`` (feature pixel coords).

    Uses the original normalisation ``x / (W / 2) - 1`` with ``align_corners=True``. Returns
    ``[B, C, N]``.
    """
    h, w = features.shape[-2:]
    scale = points.new_tensor([w / 2.0, h / 2.0])
    grid = points / scale - 1.0
    out = F.grid_sample(features, grid.unsqueeze(2), align_corners=True)
    return out.squeeze(3)


def canonical_points(points: Tensor, valid_mask: Tensor) -> Tensor:
    """Subtract per-window min x / min y (over valid points) from valid points."""
    if points.shape[0] == 0:
        return torch.zeros_like(points)
    valid = valid_mask.bool().unsqueeze(-1).expand_as(points)
    big = torch.finfo(points.dtype).max
    mins = torch.where(valid, points, torch.full_like(points, big)).min(dim=1, keepdim=True).values
    return torch.where(valid, points - mins, points)


def polygon_angles(points: Tensor, valid_mask: Tensor, n: int = 1) -> Tensor:
    """Vertex angle using ``n`` neighbours on each side (min over neighbour pairs).

    Vectorised equivalent of ``compute_polygon_angles_with_loop_n_neighbors``:

    * windows whose points are all valid are treated as *open* sequences (the first/last ``n``
      points get angle 0);
    * windows with padding are treated as *closed rings* over their valid points (needs at
      least ``2n + 1`` valid points, otherwise all zeros).

    Returns ``[B, N]`` angles in radians (0 for invalid points).
    """
    b, num, _ = points.shape
    device = points.device
    if b == 0 or num == 0:
        return points.new_zeros(b, num)
    valid = valid_mask.bool()
    m = valid.sum(1)  # (B,)
    full = m == num
    order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
    pts = torch.gather(points, 1, order.unsqueeze(-1).expand(-1, -1, 2))
    k = torch.arange(num, device=device).unsqueeze(0).expand(b, -1)
    mc = m.clamp(min=1).unsqueeze(1)
    fullc = full.unsqueeze(1)

    def nb(offset: int) -> Tensor:
        ring = torch.remainder(k + offset, mc)
        lin = (k + offset).clamp(0, num - 1)
        idx = torch.where(fullc, lin, ring)
        return torch.gather(pts, 1, idx.unsqueeze(-1).expand(-1, -1, 2))

    best = None
    lefts = [nb(-j) - pts for j in range(1, n + 1)]
    rights = [nb(j) - pts for j in range(1, n + 1)]
    for vl in lefts:
        nl = vl.norm(dim=-1).clamp(min=1e-8)
        for vr in rights:
            nr = vr.norm(dim=-1).clamp(min=1e-8)
            cos = ((vl * vr).sum(-1) / (nl * nr + 1e-8)).clamp(-1.0, 1.0)
            # acos has an infinite derivative at ±1, common on straight edges.
            # Keep the legacy value exactly and give those endpoints zero gradient.
            if cos.requires_grad:
                endpoint = cos.abs() == 1
                interior = torch.acos(cos.masked_fill(endpoint, 0))
                ang = torch.where(endpoint, torch.acos(cos.detach()), interior)
            else:
                ang = torch.acos(cos)
            best = ang if best is None else torch.minimum(best, ang)
    assert best is not None
    ok_full = fullc & (k >= n) & (k < num - n) & (num >= 2 * n + 1)
    ok_ring = (~fullc) & (k < m.unsqueeze(1)) & (m.unsqueeze(1) >= 2 * n + 1)
    best = torch.where(ok_full | ok_ring, best, torch.zeros_like(best))
    return torch.zeros_like(best).scatter(1, order, best)


# ============================================================================ #
# Transformer modules (parameter names identical to the original)
# ============================================================================ #
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerBlock(nn.Module):
    """Post-norm transformer encoder block (sequence-first MHA as in the original)."""

    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        xt = x.transpose(0, 1)
        attn, _ = self.self_attn(xt, xt, xt, need_weights=False)
        x = self.norm1(x + self.dropout1(attn.transpose(0, 1)))
        ff = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm2(x + self.dropout2(ff))


class FusionLayer(nn.Module):
    def __init__(self, embed_dim: int, fusion_dim: int) -> None:
        super().__init__()
        self.fusion_linear = nn.Linear(embed_dim * 2, fusion_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, states: Sequence[Tensor]) -> Tensor:
        state = torch.cat(list(states), dim=2)
        glob = state.max(dim=1, keepdim=True).values.expand(-1, state.size(1), -1)
        return self.relu(self.fusion_linear(torch.cat([state, glob], dim=2)))


class PredictionLayer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 2) -> None:
        super().__init__()
        self.prediction = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.prediction(x)


class VLROffset(nn.Module):
    """Transformer offset regressor: ``[B, F, N] -> [B, 2, N]``."""

    def __init__(
        self,
        state_dim: int,
        feature_dim: int,
        num_layers: int = 7,
        num_heads: int = 8,
        fusion_dim: int = 256,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_points: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dim = state_dim
        self.num_layers = num_layers
        self.input_linear = nn.Linear(feature_dim, state_dim)
        self.positional_encoding = PositionalEncoding(state_dim, max_len=num_points)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(state_dim, num_heads, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.fusion = FusionLayer(state_dim * (num_layers + 1), fusion_dim)
        self.prediction = PredictionLayer(fusion_dim, hidden_dim=256, output_dim=2)

    def forward(self, x: Tensor) -> Tensor:
        x = self.positional_encoding(self.input_linear(x.permute(0, 2, 1)))
        states = [x]
        for blk in self.transformer_blocks:
            x = blk(x)
            states.append(x)
        return self.prediction(self.fusion(states)).permute(0, 2, 1)


class VLRCls(nn.Module):
    """Transformer corner classifier: ``[B, F, N] -> [B, N]`` logits."""

    def __init__(
        self,
        state_dim: int,
        feature_dim: int,
        num_layers: int = 3,
        num_heads: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_points: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dim = state_dim
        self.num_points = num_points
        self.input_linear = nn.Linear(feature_dim, state_dim)
        self.positional_encoding = PositionalEncoding(state_dim, max_len=num_points)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(state_dim, num_heads, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.classifier = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        x = self.positional_encoding(self.input_linear(x.permute(0, 2, 1)))
        for blk in self.transformer_blocks:
            x = blk(x)
        return self.classifier(x).squeeze(-1)


# ============================================================================ #
# Tracer
# ============================================================================ #
class PolygonSequenceTracer(nn.Module):
    """VLRAs contour tracer.

    Parameters
    ----------
    backbone:
        A :class:`~earthvec.models.backbones.Backbone`. Only stage ``feature_index`` is used
        (stride must equal ``down_ratio``).
    freeze_backbone:
        Freeze the backbone (no gradients, kept in eval mode) as in the original, where it
        is initialised from the stage-1 segmentation backbone.

    ``forward(image, points, valid_mask)`` takes window points in *feature* coordinates
    (crop pixel coordinates / ``down_ratio``) and returns ``(refined_points, corner_logits)``
    with refined points in crop pixel coordinates (``x down_ratio``), exactly like the
    original ``VLRAsModel``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_points: int = 32,
        num_evolve: int = 4,
        down_ratio: int = 4,
        state_dim: int = 256,
        offset_layers: int = 7,
        offset_heads: int = 8,
        offset_ff: int = 2048,
        fusion_dim: int = 256,
        cls_layers: int = 3,
        cls_heads: int = 8,
        cls_ff: int = 512,
        dropout: float = 0.1,
        angle_neighbors: Sequence[int] = (1, 2, 3),
        feature_index: int = 0,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_points = num_points
        self.num_evolve = num_evolve
        self.down_ratio = down_ratio
        self.stride = 4  # offset scale used by the original model
        self.feature_index = feature_index
        self.angle_neighbors = tuple(int(n) for n in angle_neighbors)
        self.freeze_backbone = freeze_backbone
        feat_dim = int(backbone.out_channels[feature_index])
        self.feature_dim = feat_dim
        self.evolvers = nn.ModuleList(
            [
                VLROffset(state_dim, feat_dim + 2, offset_layers, offset_heads, fusion_dim, offset_ff, dropout, num_points)
                for _ in range(num_evolve)
            ]
        )
        self.classifier = VLRCls(
            state_dim, feat_dim + 2 + len(self.angle_neighbors), cls_layers, cls_heads, cls_ff, dropout, num_points
        )
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "PolygonSequenceTracer":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    # ------------------------------------------------------------------ #
    def extract_features(self, image: Tensor) -> Tensor:
        """Stride-``down_ratio`` feature map of an image (crop) batch."""

        def run() -> Tensor:
            if hasattr(self.backbone, "forward_stage"):
                return self.backbone.forward_stage(image, self.feature_index)
            return self.backbone(image)[self.feature_index]

        if self.freeze_backbone:
            with torch.no_grad():
                return run()
        return run()

    def forward_features(self, features: Tensor, points: Tensor, valid_mask: Tensor) -> Tuple[Tensor, Tensor]:
        """Run the evolvers + classifier on precomputed features."""
        valid = valid_mask.to(points.dtype)
        py = points
        for evolver in self.evolvers:
            can = canonical_points(py, valid)
            feat = sample_point_features(features, py) * valid.unsqueeze(1)
            offset = evolver(torch.cat([feat, can.permute(0, 2, 1)], dim=1)).permute(0, 2, 1)
            py = py + offset * valid.unsqueeze(2) * self.stride
        feat = sample_point_features(features, py) * valid.unsqueeze(1)
        with torch.no_grad():
            angles = [polygon_angles(py, valid, n).unsqueeze(1) for n in self.angle_neighbors]
        cls_in = torch.cat([feat, py.permute(0, 2, 1), *angles], dim=1)
        logits = self.classifier(cls_in, valid)
        return py * self.down_ratio, logits

    def forward(self, image: Tensor, points: Tensor, valid_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if valid_mask is None:
            valid_mask = points.new_ones(points.shape[:2])
        return self.forward_features(self.extract_features(image), points, valid_mask)
