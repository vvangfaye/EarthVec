"""``FFLVectorizer`` – Frame Field Learning (Girard et al., CVPR 2021) in the EarthVec contract."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder

from .encoder import FFLEncoder
from .heads import FFLHeads
from .losses import FFLLoss
from .polygonize import FFLPolygonizer


@MODELS.register("ffl")
class FFLVectorizer(BasePolygonVectorizer):
    """Frame Field Learning: U-Net features → seg (interior, edge[, vertex]) + frame field.

    Args:
        backbone: backbone name / config (``"resnet50"`` default; ``"unet"`` gives the plain
            U-Net of the paper). Features are brought to full resolution by
            :class:`~earthvec.models.necks.UNetDecoder`.
        pretrained: load ImageNet weights for the backbone when available.
        in_channels: number of input bands.
        compute_vertex: also predict the vertex channel (official default: ``False``).
        compute_crossfield: predict the frame field (``False`` = plain seg baseline).
        decoder_channels: decoder widths (default: mirrored encoder for stride-1 backbones,
            ``(256, 128, 64, 32)`` otherwise).
        features: channels of the full-resolution feature map fed to the heads.
        polygonize_method: ``"simple"``, ``"acm"`` or ``"asm"``.
        polygonize_params: extra parameters of :class:`.polygonize.FFLPolygonizer`
            (``tolerance``, ``data_level``, ``steps``, ``snap_corner_max_shift`` ...).
        seg_threshold: minimum mean interior probability of an output polygon.
        min_area: minimum polygon area (pixels²).
        loss_weights: per-term coefficients (see :data:`.losses.DEFAULT_LOSS_WEIGHTS`).
        seg_loss_params: BCE/Dice parameters (see :data:`.losses.DEFAULT_SEG_LOSS_PARAMS`).
        normalize_losses: official running normalisation of each loss term.
        norm_batches: number of training batches used to estimate the loss norms.
        encoder_params: parameters of the on-the-fly :class:`.encoder.FFLEncoder` used when a
            batch carries ``vectors`` but no FFL targets.
        category_id: category assigned to the output polygons.
    """

    default_encoder = "ffl"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet50",
        pretrained: bool = False,
        in_channels: int = 3,
        compute_vertex: bool = False,
        compute_crossfield: bool = True,
        decoder_channels: Optional[Sequence[int]] = None,
        features: Optional[int] = None,
        polygonize_method: str = "simple",
        polygonize_params: Optional[Dict[str, Any]] = None,
        seg_threshold: float = 0.5,
        min_area: float = 10.0,
        loss_weights: Optional[Dict[str, Any]] = None,
        seg_loss_params: Optional[Dict[str, Any]] = None,
        normalize_losses: bool = False,
        norm_batches: int = 100,
        encoder_params: Optional[Dict[str, Any]] = None,
        category_id: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        if isinstance(backbone, dict):
            cfg = dict(backbone)
            cfg.setdefault("pretrained", pretrained)
            cfg.setdefault("in_channels", in_channels)
            self.backbone = build_backbone(cfg)
        else:
            self.backbone = build_backbone(backbone, pretrained=pretrained, in_channels=in_channels)
        out_ch = list(self.backbone.out_channels)
        strides = list(self.backbone.strides)
        if decoder_channels is None:
            decoder_channels = list(reversed(out_ch[:-1])) if strides[0] == 1 else [256, 128, 64, 32]
        if features is None:
            features = out_ch[0] if strides[0] == 1 else 64
        self.decoder = UNetDecoder(out_ch, strides, decoder_channels, features)

        self.compute_vertex = bool(compute_vertex)
        self.compute_crossfield = bool(compute_crossfield)
        self.seg_channels = 3 if self.compute_vertex else 2
        self.heads = FFLHeads(features, self.seg_channels, self.compute_crossfield)
        self.criterion = FFLLoss(
            self.seg_channels, self.compute_crossfield, loss_weights, seg_loss_params, normalize_losses, norm_batches
        )
        self.seg_threshold = seg_threshold
        self.min_area = min_area
        self.category_id = category_id
        self.polygonize_method = polygonize_method
        self.polygonize_params = dict(polygonize_params or {})
        self.polygonizer = FFLPolygonizer(
            polygonize_method, min_area=min_area, seg_threshold=seg_threshold, **self.polygonize_params
        )
        self._encoder = FFLEncoder(**(encoder_params or {}))

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        feats = self.decoder(self.backbone(image))
        if feats.shape[-2:] != image.shape[-2:]:
            feats = F.interpolate(feats, size=image.shape[-2:], mode="bilinear", align_corners=False)
        seg, crossfield = self.heads(feats)
        out = {"seg": seg}
        if crossfield is not None:
            out["crossfield"] = crossfield
        return out

    def set_epoch(self, epoch: Optional[float]) -> None:
        """Set the epoch used by the scheduled (list-valued) loss coefficients."""
        self.criterion.set_epoch(epoch)

    def _ensure_targets(self, batch: Dict[str, Any], ref: Tensor) -> Dict[str, Any]:
        if "gt_seg" in batch:
            return batch
        if batch.get("vectors") is None:
            raise KeyError("FFL compute_loss needs 'gt_seg' (encoder 'ffl') or 'vectors' in the batch")
        h, w = ref.shape[-2:]
        encoded = [self._encoder.encode(v, h, w) for v in batch["vectors"]]
        batch = dict(batch)
        for k in encoded[0]:
            batch[k] = torch.stack([e[k] for e in encoded]).to(ref.device)
        return batch

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        batch = self._ensure_targets(batch, outputs["seg"])
        return self.criterion(outputs, batch)

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        seg = outputs["seg"].detach().float().cpu().numpy()
        cf = outputs.get("crossfield")
        cf = None if cf is None else cf.detach().float().cpu().numpy()
        n, _, h, w = seg.shape
        metas = batch_metas(batch, n, h, w)
        results: List[VectorCollection] = []
        for i in range(n):
            polys = self.polygonizer(seg[i], None if cf is None else cf[i])
            feats = [PolygonFeature(p, self.category_id, float(s)) for p, s in polys]
            results.append(VectorCollection(feats, metas[i]))
        return results


__all__ = ["FFLVectorizer"]
