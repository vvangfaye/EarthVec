"""Attentional Graph Neural Network for PolyWorld vertex refinement and matching."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn


class _AttentionalLayer(nn.Module):
    """Single multi-head self-attention + message MLP layer over polygon vertices."""

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.msg_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        bsz, num_v, dim = x.shape
        q = self.q_proj(x).view(bsz, num_v, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, num_v, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, num_v, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if valid_mask is not None:
            key_invalid = ~valid_mask.bool()  # [B, K]
            mask_2d = key_invalid[:, None, None, :].expand(bsz, 1, num_v, num_v)
            eye = torch.eye(num_v, dtype=torch.bool, device=x.device)[None, None]
            # Self-attending padded queries keep all-padded attention finite.
            attn = attn.masked_fill(mask_2d & (~eye), -torch.inf)

        weights = self.attn_drop(torch.softmax(attn, dim=-1))
        msg = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, num_v, dim)
        msg = self.out_proj(msg)

        out = self.norm(x + self.msg_mlp(torch.cat([x, msg], dim=-1)))
        if valid_mask is not None:
            out = out * valid_mask.to(out.dtype).unsqueeze(-1)
        return out


class AttentionalGNN(nn.Module):
    """PolyWorld Attentional GNN for vertex coordinate refinement and clockwise matching.

    Fuses visual vertex embeddings with 2D normalized coordinates through ``num_layers``
    self-attention message passing blocks and predicts:

    * ``delta_xy``: ``[B, K, 2]`` refined vertex offsets;
    * ``src_desc`` / ``dst_desc``: ``[B, K, D]`` directional clockwise source and target
      descriptors;
    * ``scores``: ``[B, K, K]`` pairwise affinity matrix
      ``M[b, i, j] = (src[b, i] · dst[b, j]) / sqrt(D)`` with a learnable self-loop /
      dustbin bias added to the diagonal.
    """

    def __init__(
        self,
        embed_dim: int,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)

        self.coord_encoder = nn.Sequential(
            nn.Linear(2, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        self.layers = nn.ModuleList(
            [_AttentionalLayer(self.embed_dim, self.num_heads, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.offset_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, 2),
        )
        nn.init.normal_(self.offset_head[-1].weight, std=0.01)
        nn.init.zeros_(self.offset_head[-1].bias)

        self.src_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.dst_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.diag_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        vertex_feat: Tensor,
        norm_coords: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Run attentional message passing over candidate vertices.

        Args:
            vertex_feat: Sampled visual features ``[B, K, embed_dim]``.
            norm_coords: Normalized 2D vertex coordinates ``[B, K, 2]`` (e.g. in ``[-1, 1]``).
            valid_mask: Optional validity mask ``[B, K]`` (``1`` for valid, ``0`` for padded).

        Returns:
            Dict with keys ``delta_xy``, ``src_desc``, ``dst_desc``, and ``scores``.
        """
        bsz, num_v, _ = vertex_feat.shape
        if num_v == 0:
            empty_xy = vertex_feat.new_zeros((bsz, 0, 2))
            empty_desc = vertex_feat.new_zeros((bsz, 0, self.embed_dim))
            empty_scores = vertex_feat.new_zeros((bsz, 0, 0))
            return {
                "delta_xy": empty_xy,
                "src_desc": empty_desc,
                "dst_desc": empty_desc,
                "scores": empty_scores,
            }

        x = vertex_feat + self.coord_encoder(norm_coords)
        if valid_mask is not None:
            x = x * valid_mask.to(x.dtype).unsqueeze(-1)

        for layer in self.layers:
            x = layer(x, valid_mask=valid_mask)

        delta_xy = self.offset_head(x)
        if valid_mask is not None:
            delta_xy = delta_xy * valid_mask.to(delta_xy.dtype).unsqueeze(-1)

        src_desc = self.src_proj(x)
        dst_desc = self.dst_proj(x)
        if valid_mask is not None:
            src_desc = src_desc * valid_mask.to(src_desc.dtype).unsqueeze(-1)
            dst_desc = dst_desc * valid_mask.to(dst_desc.dtype).unsqueeze(-1)
        scores = torch.matmul(src_desc, dst_desc.transpose(-2, -1)) / math.sqrt(self.embed_dim)
        eye = torch.eye(num_v, device=scores.device, dtype=scores.dtype).unsqueeze(0)
        scores = scores + eye * self.diag_bias

        return {
            "delta_xy": delta_xy,
            "src_desc": src_desc,
            "dst_desc": dst_desc,
            "scores": scores,
        }


__all__ = ["AttentionalGNN"]
