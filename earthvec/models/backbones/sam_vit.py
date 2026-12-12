"""SAM ViT-B with Meta-compatible parameter names and dynamic rectangular inputs."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES

from .base import Backbone


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        centered = x - x.mean(1, keepdim=True)
        norm = centered / torch.sqrt(centered.square().mean(1, keepdim=True) + 1e-6)
        return self.weight[:, None, None] * norm + self.bias[:, None, None]


class _PatchEmbed(nn.Module):
    def __init__(self, in_channels, dim, patch):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, patch, stride=patch)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class _MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden)
        self.lin2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.lin2(F.gelu(self.lin1(x)))


def _relative_index(length, device):
    index = torch.arange(length, device=device)
    return index[:, None] - index[None, :] + length - 1


def _relative(table, length, index):
    """Decomposed relative positions for equal-sized queries and keys."""
    dynamic = False
    if torch.jit.is_tracing():
        from earthvec.deploy.export_onnx import DYNAMIC_SPATIAL_EXPORT

        dynamic = not torch.onnx.is_in_onnx_export() or DYNAMIC_SPATIAL_EXPORT.get()
    if not dynamic and length == index.shape[0]:
        return table[index]
    size = 2 * length - 1
    table = F.interpolate(table.T[None], size=size, mode="linear", align_corners=False)[0].T
    return table[_relative_index(length, table.device)]


class _Attention(nn.Module):
    def __init__(self, dim, heads, side, use_rel_pos):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = use_rel_pos
        if use_rel_pos:
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * side - 1, dim // heads))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * side - 1, dim // heads))
            self.register_buffer("rel_pos_index", _relative_index(side, self.rel_pos_h.device), persistent=False)

    def forward(self, x):
        b, h, w, c = x.shape
        qkv = self.qkv(x).reshape(b, h * w, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).reshape(3, b * self.heads, h * w, -1).unbind(0)
        scores = (q * self.scale) @ k.transpose(-1, -2)
        if self.use_rel_pos:
            query = q.reshape(-1, h, w, c // self.heads)
            rh = torch.einsum("bhwc,hkc->bhwk", query, _relative(self.rel_pos_h, h, self.rel_pos_index))
            rw = torch.einsum("bhwc,wkc->bhwk", query, _relative(self.rel_pos_w, w, self.rel_pos_index))
            scores = scores.reshape(-1, h, w, h, w) + rh[..., None] + rw[..., None, :]
            scores = scores.reshape(-1, h * w, h * w)
        values = (scores.softmax(-1) @ v).reshape(b, self.heads, h, w, -1)
        return self.proj(values.permute(0, 2, 3, 1, 4).reshape(b, h, w, c))


class _Block(nn.Module):
    def __init__(self, dim, heads, grid, window, ratio, use_rel_pos):
        super().__init__()
        self.window_size = window
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads, window or grid, use_rel_pos)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _MLP(dim, int(dim * ratio))

    def forward(self, x):
        y = self.norm1(x)
        s = self.window_size
        if s:
            b, h, w, c = y.shape
            y = F.pad(y, (0, 0, 0, (-w) % s, 0, (-h) % s))
            hp, wp = y.shape[1:3]
            y = y.reshape(b, hp // s, s, wp // s, s, c).transpose(2, 3)
            y = self.attn(y.reshape(-1, s, s, c))
            y = y.reshape(b, hp // s, wp // s, s, s, c).transpose(2, 3)
            y = y.reshape(b, hp, wp, c)[:, :h, :w]
        else:
            y = self.attn(y)
        x = x + y
        return x + self.mlp(self.norm2(x))


class ImageEncoderViT(nn.Module):
    """Tensor-returning SAM image encoder. Inputs use ImageNet normalization."""

    def __init__(
        self,
        img_size: int = 1024,
        in_channels: int = 3,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        window_size: int = 14,
        global_attn_indexes: Sequence[int] = (2, 5, 8, 11),
        out_chans: int = 256,
        use_rel_pos: bool = True,
        pretrained: bool = False,
    ):
        super().__init__()
        if pretrained:
            raise ValueError("Load SAM weights with SAMRoadVectorizer.load_sam_backbone(path)")
        if img_size < 1 or patch_size < 1 or embed_dim % num_heads:
            raise ValueError("Invalid patch grid or attention head dimension")
        self.img_size = img_size
        self.patch_size = patch_size
        self.out_channels = [out_chans]
        self.strides = [patch_size]
        grid = (img_size + patch_size - 1) // patch_size
        self.patch_embed = _PatchEmbed(in_channels, embed_dim, patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, embed_dim))
        self.blocks = nn.ModuleList(
            _Block(embed_dim, num_heads, grid, 0 if i in global_attn_indexes else window_size, mlp_ratio, use_rel_pos)
            for i in range(depth)
        )
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, 1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, 3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )

    def forward(self, x: Tensor) -> Tensor:
        p = self.patch_size
        x = self.patch_embed(F.pad(x, (0, (-x.shape[3]) % p, 0, (-x.shape[2]) % p)))
        pos = self.pos_embed
        if torch.jit.is_tracing() or x.shape[1:3] != pos.shape[1:3]:
            pos = F.interpolate(pos.permute(0, 3, 1, 2), size=x.shape[1:3], mode="bicubic", align_corners=False)
            pos = pos.permute(0, 2, 3, 1)
        x = x + pos
        for block in self.blocks:
            x = block(x)
        return self.neck(x.permute(0, 3, 1, 2))


@BACKBONES.register("sam_vit_b")
class SAMViTB(ImageEncoderViT, Backbone):
    """Expose the same state dict via the EarthVec feature list convention."""

    def forward(self, x: Tensor) -> list[Tensor]:
        return [super().forward(x)]
