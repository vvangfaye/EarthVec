"""Swin Transformer backbone (single deduplicated copy).

This is the Swin implementation used by the original HoliTracer segmentation
(``earthvec/seg``) and contour tracer (``earthvec/vector``) code bases, merged into one module.
Parameter / buffer names are identical to the original implementation, therefore original
HoliTracer checkpoints (``backbone.*`` sub-dicts) load without any key renaming.

Registered names (in :data:`earthvec.core.registry.BACKBONES`):

* ``swin_t``      – Swin-T (embed 96, depths 2-2-6-2, window 7) – handy for tests.
* ``swin_s``      – Swin-S (embed 96, depths 2-2-18-2, window 7).
* ``swin_b``      – Swin-B (embed 128, window 12, 384px ImageNet-22k pretraining).
* ``swin_b_224``  – Swin-B (embed 128, window 7, 224px ImageNet-22k pretraining).
* ``swin_l``      – Swin-L (embed 192, window 12, 384px ImageNet-22k pretraining).

Every factory accepts ``pretrained`` (``False`` | ``True`` | path to a checkpoint), ``in_channels``
and any :class:`SwinTransformer` keyword to override the preset (e.g. ``depths=[1, 1, 1, 1]``).
``pretrained=False`` (the default) never touches the network or the file system.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES

from .base import Backbone

logger = logging.getLogger(__name__)

__all__ = ["SwinTransformer", "load_swin_pretrained", "SWIN_PRESETS"]


# ---------------------------------------------------------------------------- #
# Small helpers (replacing the timm dependency of the original code)
# ---------------------------------------------------------------------------- #
def to_2tuple(x: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(x, (tuple, list)):
        return int(x[0]), int(x[1])
    return int(x), int(x)


def trunc_normal_(tensor: Tensor, std: float = 0.02) -> Tensor:
    return nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)


class DropPath(nn.Module):
    """Stochastic depth per sample (identical semantics to ``timm.layers.DropPath``)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob}"


# ---------------------------------------------------------------------------- #
# Building blocks
# ---------------------------------------------------------------------------- #
class Mlp(nn.Module):
    """Two-layer perceptron."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


def window_partition(x: Tensor, window_size: int) -> Tensor:
    """``(B, H, W, C)`` -> ``(B * nW, ws, ws, C)``."""
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def window_reverse(windows: Tensor, window_size: int, h: int, w: int) -> Tensor:
    """``(B * nW, ws, ws, C)`` -> ``(B, H, W, C)``."""
    c = windows.shape[-1]
    x = windows.view(-1, h // window_size, w // window_size, window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, h, w, c)


class WindowAttention(nn.Module):
    """Window based multi-head self attention with relative position bias."""

    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        # persistent buffer: original checkpoints contain it
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)

        ws = self.window_size[0] * self.window_size[1]
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(ws, ws, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(-1, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = self.attn_drop(self.softmax(attn))

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock(nn.Module):
    """Swin Transformer block (W-MSA or SW-MSA + MLP)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type = nn.GELU,
        norm_layer: type = nn.LayerNorm,
    ) -> None:
        super().__init__()
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must be in [0, window_size)")
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x: Tensor, h: int, w: int, mask_matrix: Optional[Tensor]) -> Tensor:
        _, _, c = x.shape
        shortcut = x
        x = self.norm1(x).view(-1, h, w, c)

        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = x.shape[1], x.shape[2]

        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted = x
            attn_mask = None

        windows = window_partition(shifted, self.window_size).view(-1, self.window_size * self.window_size, c)
        windows = self.attn(windows, mask=attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted = window_reverse(windows, self.window_size, hp, wp)

        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted
        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()
        x = x.view(-1, h * w, c)

        x = shortcut + self.drop_path(x)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """2x2 patch merging (downsampling) layer."""

    def __init__(self, dim: int, norm_layer: type = nn.LayerNorm) -> None:
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        _, _, c = x.shape
        x = x.view(-1, h, w, c)
        if h % 2 == 1 or w % 2 == 1:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1).flatten(1, 2)
        return self.reduction(self.norm(x))


class BasicLayer(nn.Module):
    """One Swin stage: ``depth`` blocks followed by optional patch merging."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: Union[float, List[float]] = 0.0,
        norm_layer: type = nn.LayerNorm,
        downsample: Optional[type] = None,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def _attn_mask(self, h: int, w: int, device: torch.device) -> Tensor:
        ws, ss = self.window_size, self.shift_size
        hp = int(math.ceil(h / ws)) * ws
        wp = int(math.ceil(w / ws)) * ws
        img_mask = torch.zeros((1, hp, wp, 1), device=device)
        slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt = 0
        for hs in slices:
            for wsl in slices:
                img_mask[:, hs, wsl, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, ws).view(-1, ws * ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: Tensor, h: int, w: int) -> Tuple[Tensor, int, int, Tensor, int, int]:
        attn_mask = self._attn_mask(h, w, x.device)
        for blk in self.blocks:
            if self.use_checkpoint and x.requires_grad:
                x = checkpoint.checkpoint(blk, x, h, w, attn_mask, use_reentrant=False)
            else:
                x = blk(x, h, w, attn_mask)
        if self.downsample is not None:
            x_down = self.downsample(x, h, w)
            return x, h, w, x_down, (h + 1) // 2, (w + 1) // 2
        return x, h, w, x, h, w


class PatchEmbed(nn.Module):
    """Image to patch embedding (non-overlapping conv)."""

    def __init__(
        self, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 96, norm_layer: Optional[type] = None
    ) -> None:
        super().__init__()
        self.patch_size = to_2tuple(patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape
        if w % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
        if h % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))
        x = self.proj(x)
        if self.norm is not None:
            wh, ww = x.size(2), x.size(3)
            x = self.norm(x.flatten(2).transpose(1, 2))
            x = x.transpose(1, 2).reshape(-1, self.embed_dim, wh, ww)
        return x


# ---------------------------------------------------------------------------- #
# Backbone
# ---------------------------------------------------------------------------- #
class SwinTransformer(Backbone):
    """Swin Transformer backbone returning four feature maps (strides 4, 8, 16, 32).

    Arguments follow the original implementation. ``out_indices`` selects the returned stages
    (``out_channels`` / ``strides`` follow the selection); computation stops after the last
    requested stage. :meth:`forward_stage` returns a single stage (used by the contour tracer,
    which only consumes the stride-4 map, mirroring the original vector code).
    """

    def __init__(
        self,
        pretrain_img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        depths: Sequence[int] = (2, 2, 6, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.2,
        norm_layer: type = nn.LayerNorm,
        ape: bool = False,
        patch_norm: bool = True,
        out_indices: Sequence[int] = (0, 1, 2, 3),
        frozen_stages: int = -1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        depths = list(depths)
        num_heads = list(num_heads)
        self.pretrain_img_size = pretrain_img_size
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.out_indices = tuple(int(i) for i in out_indices)
        self.frozen_stages = frozen_stages
        self.window_size = window_size

        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None,
        )
        if ape:
            img = to_2tuple(pretrain_img_size)
            ps = to_2tuple(patch_size)
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, img[0] // ps[0], img[1] // ps[1]))
            trunc_normal_(self.absolute_pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        total_depth = sum(depths)
        dpr = [drop_path_rate * i / max(total_depth - 1, 1) for i in range(total_depth)]
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.layers.append(
                BasicLayer(
                    dim=int(embed_dim * 2**i),
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    norm_layer=norm_layer,
                    downsample=PatchMerging if i < self.num_layers - 1 else None,
                    use_checkpoint=use_checkpoint,
                )
            )
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        for i in self.out_indices:
            self.add_module(f"norm{i}", norm_layer(self.num_features[i]))

        self.out_channels = [self.num_features[i] for i in self.out_indices]
        self.strides = [int(patch_size) * 2**i for i in self.out_indices]
        # alias kept for code written against the original backbone
        self.channels = list(self.out_channels)

        self.apply(self._init_weights)
        self._freeze_stages()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _freeze_stages(self) -> None:
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for p in self.patch_embed.parameters():
                p.requires_grad = False
        if self.frozen_stages >= 1 and self.ape:
            self.absolute_pos_embed.requires_grad = False
        if self.frozen_stages >= 2:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages - 1):
                m = self.layers[i]
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True) -> "SwinTransformer":
        super().train(mode)
        self._freeze_stages()
        return self

    # ------------------------------------------------------------------ #
    def _embed(self, x: Tensor) -> Tuple[Tensor, int, int]:
        x = self.patch_embed(x)
        wh, ww = x.size(2), x.size(3)
        if self.ape:
            pos = F.interpolate(self.absolute_pos_embed, size=(wh, ww), mode="bicubic")
            x = x + pos
        x = self.pos_drop(x.flatten(2).transpose(1, 2))
        return x, wh, ww

    def _run(self, x: Tensor, indices: Sequence[int]) -> List[Tensor]:
        x, wh, ww = self._embed(x)
        outs: List[Tensor] = []
        last = max(indices)
        for i in range(last + 1):
            x_out, h, w, x, wh, ww = self.layers[i](x, wh, ww)
            if i in indices:
                x_out = getattr(self, f"norm{i}")(x_out)
                outs.append(x_out.view(-1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
        return outs

    def forward(self, x: Tensor) -> List[Tensor]:
        return self._run(x, self.out_indices)

    def forward_stage(self, x: Tensor, index: int = 0) -> Tensor:
        """Return only stage ``index`` (computation stops there)."""
        if index not in self.out_indices:
            raise ValueError(f"Stage {index} has no output norm (out_indices={self.out_indices})")
        return self._run(x, (index,))[0]

    def base_forward(self, x: Tensor) -> List[Tensor]:
        """Alias used by the original HoliTracer code."""
        return self.forward(x)

    def init_weights(self, pretrained: Optional[str] = None) -> None:
        """Original API: re-initialise and optionally load a checkpoint path."""
        self.apply(self._init_weights)
        if pretrained:
            load_swin_pretrained(self, pretrained)


# ---------------------------------------------------------------------------- #
# Pretrained weights
# ---------------------------------------------------------------------------- #
_URL_ROOT = "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/"

SWIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "swin_t": dict(
        pretrain_img_size=224, embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
        window_size=7, drop_path_rate=0.2, _url=_URL_ROOT + "swin_tiny_patch4_window7_224.pth",
    ),
    "swin_s": dict(
        pretrain_img_size=224, embed_dim=96, depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24),
        window_size=7, drop_path_rate=0.3, _url=_URL_ROOT + "swin_small_patch4_window7_224.pth",
    ),
    "swin_b": dict(
        pretrain_img_size=384, embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        window_size=12, drop_path_rate=0.3, _url=_URL_ROOT + "swin_base_patch4_window12_384_22k.pth",
    ),
    "swin_b_224": dict(
        pretrain_img_size=224, embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        window_size=7, drop_path_rate=0.3, _url=_URL_ROOT + "swin_base_patch4_window7_224_22k.pth",
    ),
    "swin_l": dict(
        pretrain_img_size=384, embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
        window_size=12, drop_path_rate=0.3, _url=_URL_ROOT + "swin_large_patch4_window12_384_22k.pth",
    ),
}


def _extract_state_dict(ckpt: Any) -> Dict[str, Tensor]:
    state = ckpt
    for key in ("state_dict", "model", "net"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if not isinstance(state, dict):
        raise RuntimeError("No state dict found in checkpoint")
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    if state and all(k.startswith("encoder.") for k in state if not k.startswith("decoder")):
        state = {k[8:]: v for k, v in state.items() if k.startswith("encoder.")}
    if any(k.startswith("backbone.") for k in state):
        state = {k[9:]: v for k, v in state.items() if k.startswith("backbone.")}
    return state


def load_swin_pretrained(
    model: SwinTransformer, source: Union[str, os.PathLike, Dict[str, Tensor]], strict: bool = False
):
    """Load official / mmseg / HoliTracer Swin weights into ``model``.

    Handles ``module.`` / ``backbone.`` prefixes, absolute position embedding reshaping,
    bicubic resizing of relative position bias tables (different window sizes) and different
    numbers of input channels (filters are copied cyclically). Returns the
    ``load_state_dict`` result.
    """
    if isinstance(source, (str, os.PathLike)):
        ckpt = torch.load(os.fspath(source), map_location="cpu", weights_only=False)
    else:
        ckpt = source
    state = dict(_extract_state_dict(ckpt))
    own = model.state_dict()

    ape = state.get("absolute_pos_embed")
    if ape is not None and hasattr(model, "absolute_pos_embed"):
        if ape.dim() == 3:
            n1, l, c1 = ape.shape
            n2, c2, h, w = model.absolute_pos_embed.shape
            if n1 == n2 and c1 == c2 and l == h * w:
                state["absolute_pos_embed"] = ape.view(n2, h, w, c2).permute(0, 3, 1, 2)
            else:
                state.pop("absolute_pos_embed")

    for key in [k for k in state if "relative_position_bias_table" in k]:
        if key not in own:
            continue
        src, dst = state[key], own[key]
        if src.shape == dst.shape:
            continue
        l1, nh1 = src.shape
        l2, nh2 = dst.shape
        if nh1 != nh2:
            state.pop(key)
            continue
        s1, s2 = int(l1**0.5), int(l2**0.5)
        resized = F.interpolate(src.permute(1, 0).reshape(1, nh1, s1, s1), size=(s2, s2), mode="bicubic")
        state[key] = resized.reshape(nh2, l2).permute(1, 0)
    for key in [k for k in state if "relative_position_index" in k]:
        if key in own and state[key].shape != own[key].shape:
            state[key] = own[key]

    w = state.get("patch_embed.proj.weight")
    if w is not None and w.shape[1] != own["patch_embed.proj.weight"].shape[1]:
        cin = own["patch_embed.proj.weight"].shape[1]
        idx = torch.arange(cin) % w.shape[1]
        state["patch_embed.proj.weight"] = w[:, idx] * (w.shape[1] / cin)

    # drop keys whose shapes do not match (e.g. classification head)
    state = {k: v for k, v in state.items() if k not in own or own[k].shape == v.shape}
    result = model.load_state_dict(state, strict=strict)
    if result.missing_keys:
        logger.info("Swin pretrained: %d missing keys", len(result.missing_keys))
    return result


def _build(
    name: str, pretrained: Union[bool, str, os.PathLike] = False, in_channels: int = 3, **kwargs: Any
) -> SwinTransformer:
    cfg = dict(SWIN_PRESETS[name])
    url = cfg.pop("_url")
    kwargs.pop("in_chans", None)
    cfg.update(kwargs)
    model = SwinTransformer(in_chans=in_channels, **cfg)
    if isinstance(pretrained, (str, os.PathLike)) and os.fspath(pretrained):
        load_swin_pretrained(model, pretrained)
    elif pretrained is True:
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
        load_swin_pretrained(model, state)
    return model


for _name in SWIN_PRESETS:
    BACKBONES.register(
        _name,
        obj=(lambda n: (lambda pretrained=False, in_channels=3, **kw: _build(n, pretrained, in_channels, **kw)))(_name),
    )
