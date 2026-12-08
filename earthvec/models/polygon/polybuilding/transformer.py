"""Pure PyTorch polygon-query transformer, inspired by DETR."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, hidden_dim: int, temperature: float = 10000.0) -> None:
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 4:
            raise ValueError("hidden_dim must be a positive multiple of four")
        self.num_features = hidden_dim // 2
        self.temperature = temperature

    def forward(self, features: Tensor) -> Tensor:
        grid = torch.ones_like(features[:, 0], dtype=torch.float32)
        y = grid.cumsum(1)
        x = grid.cumsum(2)
        y = y / y[:, -1:, :].clamp_min(1.0) * (2 * math.pi)
        x = x / x[:, :, -1:].clamp_min(1.0) * (2 * math.pi)
        dim = torch.arange(self.num_features, dtype=torch.float32, device=features.device)
        dim = self.temperature ** (2 * torch.floor(dim / 2) / self.num_features)
        x, y = x.unsqueeze(-1) / dim, y.unsqueeze(-1) / dim
        x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), -1).flatten(-2)
        y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), -1).flatten(-2)
        return torch.cat((y, x), -1).permute(0, 3, 1, 2).to(features.dtype)


class _Attention(nn.Module):
    def __init__(self, hidden_dim: int, nheads: int, dropout: float) -> None:
        super().__init__()
        self.nheads = nheads
        self.head_dim = hidden_dim // nheads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        b = query.shape[0]
        q = self.q_proj(query).reshape(b, -1, self.nheads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(b, -1, self.nheads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(b, -1, self.nheads, self.head_dim).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
        result = self.dropout(weights.softmax(-1)) @ v
        return self.out_proj(result.transpose(1, 2).reshape(b, -1, self.nheads * self.head_dim))


class _EncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, nheads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.attn = _Attention(hidden_dim, nheads, dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, dim_feedforward), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim_feedforward, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, source: Tensor, position: Tensor) -> Tensor:
        source = self.norm1(source + self.dropout(self.attn(source + position, source + position, source)))
        return self.norm2(source + self.dropout(self.ffn(source)))


class _DecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, nheads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = _Attention(hidden_dim, nheads, dropout)
        self.cross_attn = _Attention(hidden_dim, nheads, dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, dim_feedforward), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim_feedforward, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target: Tensor, memory: Tensor, position: Tensor, query_position: Tensor) -> Tensor:
        q = target + query_position
        target = self.norm1(target + self.dropout(self.self_attn(q, q, target)))
        target = self.norm2(target + self.dropout(self.cross_attn(target + query_position, memory + position, memory)))
        return self.norm3(target + self.dropout(self.ffn(target)))


class PolygonQueryTransformer(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_queries: int = 100, nheads: int = 8,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 3,
                 dim_feedforward: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        if nheads < 1 or hidden_dim % nheads:
            raise ValueError("hidden_dim must be divisible by nheads")
        if min(num_queries, num_encoder_layers, num_decoder_layers, dim_feedforward) < 1:
            raise ValueError("query, layer and feedforward counts must be positive")
        self.position_embedding = PositionEmbeddingSine2D(hidden_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.encoder = nn.ModuleList([
            _EncoderLayer(hidden_dim, nheads, dim_feedforward, dropout) for _ in range(num_encoder_layers)
        ])
        self.decoder = nn.ModuleList([
            _DecoderLayer(hidden_dim, nheads, dim_feedforward, dropout) for _ in range(num_decoder_layers)
        ])
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, features: Tensor) -> Tensor:
        position = self.position_embedding(features).flatten(2).transpose(1, 2)
        memory = features.flatten(2).transpose(1, 2)
        for layer in self.encoder:
            memory = layer(memory, position)
        query_position = self.query_embed.weight.unsqueeze(0).expand(features.shape[0], -1, -1)
        target = torch.zeros_like(query_position)
        for layer in self.decoder:
            target = layer(target, memory, position, query_position)
        return target


__all__ = ["PositionEmbeddingSine2D", "PolygonQueryTransformer"]
