"""HoliTracer stage-1: context-aggregation segmentation network (CAN).

``ContextUPerNet`` is a port of the original ``UPerNet`` (``earthvec/seg/models/unpernet.py``)
with its ``Global_Context_Module`` (GCM): the fine view and two coarser context views
(downsample factors e.g. ``(1, 3, 6)``, all resized to the tile size) go through a shared
backbone; for stages 2-4 the fine-view features attend to the context features with
multi-head cross attention and are fused by a 1x1 conv; a PPM + FPN UPerNet head decodes the
fused pyramid.

Differences to the original (behaviour preserving):

* ``SynchronizedBatchNorm2d`` -> ``nn.BatchNorm2d`` (convert with
  ``nn.SyncBatchNorm.convert_sync_batchnorm`` for DDP); identical parameter names.
* any :mod:`earthvec.models.backbones` backbone (``swin_*``, ``resnet*``, dilated legacy
  ``resnet*_dilated`` ...) can be used; channels are read from ``backbone.out_channels``.
* no attention-map visualisation / matplotlib side effects.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import BACKBONES
from earthvec.models.backbones import Backbone, build_backbone

__all__ = ["GlobalContextModule", "ContextUPerNet", "DilatedResNetBackbone", "build_seg_backbone"]


# ============================================================================ #
# Legacy dilated ResNet backbone (original HoliTracer resnet50/101: strides 4, 8, 8, 8)
# ============================================================================ #
class DilatedResNetBackbone(Backbone):
    """torchvision ResNet with ``replace_stride_with_dilation=[False, True, True]``.

    Parameter names follow the original HoliTracer ResNet (``conv1``, ``bn1``, ``layer1`` ...)
    so legacy ``backbone.*`` weights load directly.
    """

    _SPECS = {"resnet50": (256, 512, 1024, 2048), "resnet101": (256, 512, 1024, 2048), "resnet152": (256, 512, 1024, 2048)}

    def __init__(self, depth: int = 50, pretrained: bool = False, in_channels: int = 3) -> None:
        super().__init__()
        import torchvision

        name = f"resnet{depth}"
        if name not in self._SPECS:
            raise ValueError(f"Unsupported dilated ResNet depth {depth}")
        net = getattr(torchvision.models, name)(
            weights="DEFAULT" if pretrained else None, replace_stride_with_dilation=[False, True, True]
        )
        if in_channels != 3:
            old = net.conv1
            new = nn.Conv2d(in_channels, old.out_channels, 7, 2, 3, bias=False)
            with torch.no_grad():
                idx = torch.arange(in_channels) % 3
                new.weight.copy_(old.weight[:, idx] * 3.0 / in_channels)
            net.conv1 = new
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.out_channels = list(self._SPECS[name])
        self.strides = [4, 8, 8, 8]

    def forward(self, x: Tensor) -> List[Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


for _d in (50, 101, 152):
    if f"resnet{_d}_dilated" not in BACKBONES:
        BACKBONES.register(
            f"resnet{_d}_dilated",
            obj=(lambda d: (lambda pretrained=False, in_channels=3, **kw: DilatedResNetBackbone(d, pretrained, in_channels)))(_d),
        )


def build_seg_backbone(backbone: Union[str, Dict[str, Any], nn.Module], pretrained: Union[bool, str] = False, in_channels: int = 3) -> nn.Module:
    """Build a backbone from a name / config dict (or pass a module through)."""
    if isinstance(backbone, nn.Module):
        return backbone
    cfg: Dict[str, Any] = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
    cfg.setdefault("pretrained", pretrained)
    cfg.setdefault("in_channels", in_channels)
    return build_backbone(cfg)


# ============================================================================ #
# Global context module
# ============================================================================ #
class GlobalContextModule(nn.Module):
    """Cross-attention fusion of fine-view features with two context views (stages 2-4).

    Attribute names map to the original ``Global_Context_Module`` as
    ``attention12 -> attention12``, ``attention13 -> attention13``, ``Squeue -> squeeze``.
    """

    def __init__(self, channels: Sequence[int], num_heads: int = 2, num_views: int = 3) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("GlobalContextModule expects 4 feature levels")
        if num_views != 3:
            raise ValueError("GlobalContextModule fuses exactly 3 views")
        self.attention12 = nn.ModuleList()
        self.attention13 = nn.ModuleList()
        self.squeeze = nn.ModuleList()
        for c in channels[1:]:
            self.attention12.append(nn.MultiheadAttention(embed_dim=c, num_heads=num_heads))
            self.attention13.append(nn.MultiheadAttention(embed_dim=c, num_heads=num_heads))
            self.squeeze.append(nn.Conv2d(c * num_views, c, kernel_size=1))

    @staticmethod
    def cross_attend(q: Tensor, kv: Tensor, attention: nn.MultiheadAttention) -> Tensor:
        _, c, h, w = q.shape
        if torch.onnx.is_in_onnx_export():
            # MHA's default SDPA export computes the scale from Shape(query)
            # at runtime for each of the six attention calls. Head width is fixed
            # by the checkpoint. Keep shape tensors out of the attention math.
            batch = q.shape[0]
            heads, width = attention.num_heads, attention.head_dim
            q_weight, kv_weight = attention.in_proj_weight.split([attention.embed_dim, 2 * attention.embed_dim])
            q_bias, kv_bias = attention.in_proj_bias.split([attention.embed_dim, 2 * attention.embed_dim])
            query = F.linear(q.flatten(2).transpose(1, 2), q_weight, q_bias)
            key, value = F.linear(kv.flatten(2).transpose(1, 2), kv_weight, kv_bias).chunk(2, dim=-1)

            def split_heads(x: Tensor) -> Tensor:
                return x.reshape(batch, -1, heads, width).transpose(1, 2)

            scale = width ** -0.25
            scores = (split_heads(query) * scale) @ (split_heads(key).transpose(-2, -1) * scale)
            attended = scores.softmax(-1) @ split_heads(value)
            out = attention.out_proj(attended.transpose(1, 2).reshape(batch, -1, attention.embed_dim))
            return out.transpose(1, 2).reshape(batch, attention.embed_dim, h, w)
        qs = q.flatten(2).permute(2, 0, 1)
        kvs = kv.flatten(2).permute(2, 0, 1)
        out, _ = attention(qs, kvs, kvs, need_weights=False)
        return out.permute(1, 2, 0).reshape(-1, c, h, w)

    def forward(self, f1: Sequence[Tensor], f2: Sequence[Tensor], f3: Sequence[Tensor]) -> List[Tensor]:
        outs: List[Tensor] = [f1[0]]
        for i in range(1, len(f1)):
            a1 = self.cross_attend(f1[i], f2[i], self.attention12[i - 1])
            a2 = self.cross_attend(f1[i], f3[i], self.attention13[i - 1])
            outs.append(self.squeeze[i - 1](torch.cat([f1[i], a1, a2], dim=1)))
        return outs


def _conv3x3_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _adaptive_avg_pool2d(x: Tensor, pool: nn.AdaptiveAvgPool2d) -> Tensor:
    """Run ``AdaptiveAvgPool2d`` with an exact ONNX-exportable fallback."""
    if not torch.onnx.is_in_onnx_export():
        return pool(x)
    out_size = pool.output_size
    oh, ow = (out_size, out_size) if isinstance(out_size, int) else out_size
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if oh == 1 and ow == 1:
        return x.mean(dim=(-2, -1), keepdim=True)
    if oh == h and ow == w:
        return x

    def _weights(inp: int, out: int) -> Tensor:
        bins = torch.arange(out, device=x.device)[:, None]
        positions = torch.arange(inp, device=x.device)
        starts = (bins * inp) // out
        stops = ((bins + 1) * inp + out - 1) // out
        # Round each reciprocal once, just like the original constant matrix.
        weights = (stops - starts).to(torch.float64).reciprocal().to(x.dtype)
        return ((positions >= starts) & (positions < stops)).to(x.dtype) * weights

    return torch.matmul(_weights(h, oh), torch.matmul(x, _weights(w, ow).t()))


# ============================================================================ #
# UPerNet with optional context
# ============================================================================ #
class ContextUPerNet(nn.Module):
    """UPerNet (PPM + FPN) with optional multi-view global context (CAN).

    ``forward`` accepts ``[B, S, C, H, W]`` (``S >= 3`` views, view 0 = finest) when
    ``use_context`` is True, or ``[B, C, H, W]``. Without context views a 4-D input is used
    for all three views (graceful fallback); with ``use_context=False`` only view 0 is used.
    Returns logits ``[B, num_classes, H, W]``.
    """

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any], nn.Module] = "swin_l",
        num_classes: int = 2,
        pretrained: Union[bool, str] = False,
        in_channels: int = 3,
        use_context: bool = True,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        fpn_dim: int = 512,
        ppm_dim: int = 512,
        gcm_heads: int = 2,
        context_grad: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = build_seg_backbone(backbone, pretrained, in_channels)
        chans = list(self.backbone.out_channels)
        if len(chans) != 4:
            raise ValueError("ContextUPerNet needs a 4-level backbone")
        self.num_classes = num_classes
        self.use_context = use_context
        self.context_grad = context_grad
        self.gcm = GlobalContextModule(chans, num_heads=gcm_heads) if use_context else None

        fc_dim = chans[-1]
        self.ppm_pooling = nn.ModuleList([nn.AdaptiveAvgPool2d(s) for s in pool_scales])
        self.ppm_conv = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(fc_dim, ppm_dim, 1, bias=False), nn.BatchNorm2d(ppm_dim), nn.ReLU(inplace=True))
                for _ in pool_scales
            ]
        )
        self.ppm_last_conv = _conv3x3_bn_relu(fc_dim + len(pool_scales) * ppm_dim, fpn_dim)
        self.fpn_in = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(c, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.ReLU(inplace=True))
                for c in chans[:-1]
            ]
        )
        # nested Sequential kept for checkpoint compatibility (fpn_out.{i}.0.{0,1})
        self.fpn_out = nn.ModuleList([nn.Sequential(_conv3x3_bn_relu(fpn_dim, fpn_dim)) for _ in chans[:-1]])
        self.conv_fusion = _conv3x3_bn_relu(len(chans) * fpn_dim, fpn_dim)
        self.object_head = nn.Sequential(_conv3x3_bn_relu(fpn_dim, fpn_dim), nn.Conv2d(fpn_dim, num_classes, 1, bias=True))

    # ------------------------------------------------------------------ #
    def _features(self, x: Tensor) -> List[Tensor]:
        return list(self.backbone(x))

    def encode(self, image: Tensor) -> List[Tensor]:
        """Backbone (+ GCM) feature pyramid of the fine view."""
        if image.dim() == 5:
            x1 = image[:, 0]
            if self.use_context:
                if image.shape[1] >= 3:
                    x2, x3 = image[:, 1], image[:, 2]
                else:
                    x2 = x3 = image[:, -1]
        else:
            x1 = image
            x2 = x3 = image
        if not self.use_context:
            return self._features(x1)
        if self.context_grad:
            f2, f3 = self._features(x2), self._features(x3)
        else:
            with torch.no_grad():
                f2 = self._features(x2)
                f3 = self._features(x3)
        f1 = self._features(x1)
        assert self.gcm is not None
        return self.gcm(f1, f2, f3)

    def decode(self, feats: Sequence[Tensor]) -> Tensor:
        """UPerNet head: pyramid -> logits at stride of ``feats[0]``."""
        conv5 = feats[-1]
        size5 = conv5.shape[-2:]
        ppm = [conv5]
        for pool, conv in zip(self.ppm_pooling, self.ppm_conv):
            ppm.append(conv(F.interpolate(_adaptive_avg_pool2d(conv5, pool), size5, mode="bilinear", align_corners=False)))
        f = self.ppm_last_conv(torch.cat(ppm, 1))
        pyramid = [f]
        for i in reversed(range(len(feats) - 1)):
            lat = self.fpn_in[i](feats[i])
            f = lat + F.interpolate(f, size=lat.shape[-2:], mode="bilinear", align_corners=False)
            pyramid.append(self.fpn_out[i](f))
        pyramid.reverse()
        size = pyramid[0].shape[-2:]
        fused = [pyramid[0]] + [F.interpolate(p, size, mode="bilinear", align_corners=False) for p in pyramid[1:]]
        return self.object_head(self.conv_fusion(torch.cat(fused, 1)))

    def forward(self, image: Tensor) -> Tensor:
        size = image.shape[-2:]
        logits = self.decode(self.encode(image))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
