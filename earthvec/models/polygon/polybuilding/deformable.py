"""Four-level Deformable DETR for PolyBuilding, using opset-17 PyTorch operators."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .transformer import PositionEmbeddingSine2D, _Attention


class FeaturePyramid(nn.Module):
    """Project C3–C5 and downsample C5 once for the stride-64 level."""

    def __init__(self, channels, dim):
        super().__init__()
        # At least two channels per group even for 1x1 maps in small test models.
        groups = math.gcd(32, dim // 2)

        def project(cin, stride):
            return nn.Sequential(
                nn.Conv2d(cin, dim, 1 if stride == 1 else 3, stride, stride - 1),
                nn.GroupNorm(groups, dim),
            )

        self.projections = nn.ModuleList(project(c, 1) for c in channels[-3:])
        self.extra = project(channels[-1], 2)

    def forward(self, features):
        return [layer(x) for layer, x in zip(self.projections, features[-3:])] + [self.extra(features[-1])]


def _level_geometry(x):
    """Pixel centers and (width, height) in grid_sample's align_corners=False convention."""
    ones = torch.ones_like(x[:, 0], dtype=torch.float32)
    col, row = ones.cumsum(2), ones.cumsum(1)
    size = torch.stack((col[:, 0, -1], row[:, -1, 0]), -1)
    centers = (torch.stack((col, row), -1).flatten(1, 2) - 0.5) / size[:, None]
    return centers, size


class MultiScaleDeformableAttention(nn.Module):
    """Sample learned offsets in level pixels and normalize weights over all L × K points."""

    def __init__(self, hidden_dim=256, nheads=8, num_levels=4, num_sampling_points=4):
        super().__init__()
        if min(nheads, num_levels, num_sampling_points) < 1 or hidden_dim % nheads:
            raise ValueError("Invalid sampling parameters or hidden_dim not divisible by nheads")
        self.heads = nheads
        self.head_dim = hidden_dim // nheads
        self.levels = num_levels
        self.points = num_sampling_points
        count = nheads * num_levels * self.points
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.sampling_offsets = nn.Linear(hidden_dim, 2 * count)
        self.attention_weights = nn.Linear(hidden_dim, count)
        # Each head starts along a different radial direction, at radii 1...K.
        angles = torch.arange(nheads) * (2 * math.pi / nheads)
        rays = torch.stack((angles.cos(), angles.sin()), -1)
        rays = rays / rays.abs().amax(-1, keepdim=True)
        offsets = rays[:, None, None] * torch.arange(1, self.points + 1)[:, None]
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(offsets.expand(-1, num_levels, -1, -1).flatten())
        nn.init.zeros_(self.sampling_offsets.weight)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for proj in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, query: Tensor, reference_points: Tensor, value: Tensor, shapes, sizes: Tensor):
        """Query [B,Q,C], normalized xy [B,Q,2], flattened pyramid [B,sum(HW),C]."""
        b, q, dim = query.shape
        h, k = self.heads, self.points
        offsets = self.sampling_offsets(query).reshape(b, q, h, self.levels, k, 2)
        weights = self.attention_weights(query).reshape(b, q, h, self.levels * k).softmax(-1)
        weights = weights.reshape(b, q, h, self.levels, k)
        values = self.value_proj(value)
        start = 0
        result = 0
        for level, (height, width) in enumerate(shapes):
            end = start + height * width
            plane = values[:, start:end].transpose(1, 2).reshape(b * h, self.head_dim, height, width)
            start = end
            delta = offsets[:, :, :, level] / sizes[:, None, None, None, level, :]
            grid = reference_points[:, :, None, None, :] + delta
            grid = grid.transpose(1, 2).reshape(b * h, q, k, 2)
            samples = F.grid_sample(plane, (2 * grid - 1).to(plane.dtype), align_corners=False)
            samples = samples.reshape(b, h, self.head_dim, q, k).permute(0, 3, 1, 4, 2)
            result = result + (samples * weights[:, :, :, level, :, None]).sum(3)
        return self.output_proj(result.reshape(b, q, dim))


class _DeformableLayer(nn.Module):
    def __init__(self, dim, heads, points, ff, dropout, decoder=False):
        super().__init__()
        self.self_attn = _Attention(dim, heads, dropout) if decoder else None
        if decoder:
            self.self_norm = nn.LayerNorm(dim)
        self.attn = MultiScaleDeformableAttention(dim, heads, 4, points)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.out_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, position, reference, memory, shapes, sizes):
        if self.self_attn is not None:
            q = x + position
            x = self.self_norm(x + self.dropout(self.self_attn(q, q, x)))
        message = self.attn(x + position, reference, memory, shapes, sizes)
        x = self.norm(x + self.dropout(message))
        return self.out_norm(x + self.dropout(self.ffn(x)))


class DeformableTransformer(nn.Module):
    def __init__(self, hidden_dim=256, num_queries=300, nheads=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=1024, dropout=0.1, num_sampling_points=4):
        super().__init__()
        if min(num_encoder_layers, num_decoder_layers, num_queries, dim_feedforward) < 1:
            raise ValueError("Layer, query and feedforward counts must be positive")
        self.position = PositionEmbeddingSine2D(hidden_dim)
        self.level_embed = nn.Embedding(4, hidden_dim)
        self.query_embed = nn.Embedding(num_queries, 2 * hidden_dim)
        self.reference = nn.Linear(hidden_dim, 2)
        args = hidden_dim, nheads, num_sampling_points, dim_feedforward, dropout
        self.encoder = nn.ModuleList(_DeformableLayer(*args) for _ in range(num_encoder_layers))
        self.decoder = nn.ModuleList(_DeformableLayer(*args, decoder=True) for _ in range(num_decoder_layers))

    def forward(self, features, *, return_reference: bool = False):
        """Optionally expose the shared decoder reference without changing the list API."""
        shapes = [x.shape[-2:] for x in features]
        centers, sizes = zip(*(_level_geometry(x) for x in features))
        sizes = torch.stack(sizes, 1)
        centers = torch.cat(centers, 1)
        position = torch.cat([
            self.position(x).flatten(2).transpose(1, 2) + self.level_embed.weight[i]
            for i, x in enumerate(features)
        ], 1)
        memory = torch.cat([x.flatten(2).transpose(1, 2) for x in features], 1)
        for layer in self.encoder:
            memory = layer(memory, position, centers, memory, shapes, sizes)
        queries = self.query_embed.weight[None].expand(memory.size(0), -1, -1)
        query_pos, target = queries.chunk(2, dim=-1)
        reference = self.reference(query_pos).sigmoid()
        outputs = []
        for layer in self.decoder:
            target = layer(target, query_pos, reference, memory, shapes, sizes)
            outputs.append(target)
        return (outputs, reference) if return_reference else outputs
