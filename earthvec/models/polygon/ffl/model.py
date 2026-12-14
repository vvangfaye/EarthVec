"""``FFLVectorizer`` – Frame Field Learning (Girard et al., CVPR 2021) in the EarthVec contract."""

from __future__ import annotations

from itertools import islice
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder
from earthvec.models.polygon._checkpoint import read_weights

from .encoder import FFLEncoder
from .heads import FFLHeads
from .losses import FFLLoss
from .official import PlainDecoder, ResNetDecoder, convert_weights, infer_seg_channels
from .polygonize import FFLPolygonizer


@MODELS.register("ffl")
class FFLVectorizer(BasePolygonVectorizer):
    """Frame Field Learning: U-Net features → seg (interior[, edge[, vertex]]) + frame field.

    Args:
        backbone: backbone name / config (``"resnet50"`` default; ``"unet"`` gives the plain
            U-Net of the paper). Features are brought to full resolution by
            :class:`~earthvec.models.necks.UNetDecoder`.
        pretrained: load ImageNet weights for the backbone when available.
        in_channels: number of input bands.
        seg_channels: 1 for interior only or 2 for interior and edge (default).
        compute_vertex: append a vertex channel to interior and edge predictions.
        compute_crossfield: predict the frame field (``False`` = plain seg baseline).
        decoder_channels: decoder widths (default: mirrored encoder for stride-1 backbones,
            ``(256, 128, 64, 32)`` otherwise).
        features: channels of the full-resolution feature map fed to the heads.
        official_decoder: use the Lydorn UNet or UResNet decoder for released checkpoints.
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
        official_decoder: bool = False,
        seg_channels: int = 2,
    ) -> None:
        super().__init__()
        if seg_channels not in (1, 2):
            raise ValueError("seg_channels must be 1 (interior) or 2 (interior and edge)")
        if compute_vertex and seg_channels == 1:
            raise ValueError("compute_vertex requires seg_channels=2")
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
        if official_decoder and strides[0] == 1:
            features = out_ch[0]
            self.decoder = PlainDecoder(out_ch)
        elif official_decoder:
            if out_ch != [256, 512, 1024, 2048]:
                raise ValueError("Official UResNet expects a bottleneck ResNet")
            self.backbone.stem[3] = nn.MaxPool2d(2)
            features = features or 32
            self.decoder = ResNetDecoder(features)
        else:
            if features is None:
                features = out_ch[0] if strides[0] == 1 else 64
            self.decoder = UNetDecoder(out_ch, strides, decoder_channels, features)

        self.compute_vertex = bool(compute_vertex)
        self.compute_crossfield = bool(compute_crossfield)
        self.seg_channels = 3 if self.compute_vertex else seg_channels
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
        # A divisible tracing example must not remove resizing for odd inference tiles.
        if torch.onnx.is_in_onnx_export() or torch.jit.is_tracing() or feats.shape[-2:] != image.shape[-2:]:
            feats = F.interpolate(feats, size=image.shape[-2:], mode="bilinear", align_corners=False)
        seg, crossfield = self.heads(feats)
        out = {"seg": seg}
        if crossfield is not None:
            out["crossfield"] = crossfield
        return out

    @classmethod
    def from_official(cls, checkpoint_path, backbone=None, **kwargs):
        """Load a Lydorn UNet16 or UResNet101 checkpoint, inferring the variant by default."""
        state = convert_weights(read_weights(checkpoint_path))
        if not kwargs.get("compute_vertex") and "seg_channels" not in kwargs:
            kwargs["seg_channels"] = infer_seg_channels(state)
        if backbone is None:
            backbone = "unet16" if "backbone.inc.0.weight" in state else "uresnet101"
        if isinstance(backbone, str):
            name = backbone.lower()
            if name in ("unet", "unet16"):
                backbone = {"type": "unet", "base_channels": 16}
            elif name in ("uresnet101", "resnet101"):
                backbone = "resnet101"
                if "heads.seg_head.block.0.weight" in state:
                    kwargs.setdefault("features", state["heads.seg_head.block.0.weight"].shape[0])
            else:
                raise ValueError(f"Unsupported FFL release {backbone}")
        model = cls(backbone=backbone, official_decoder=True, **kwargs)
        # The original release has no EarthVec loss buffers. Require every network tensor.
        state.update({"criterion." + k: v for k, v in model.criterion.state_dict().items()})
        model.load_state_dict(state, strict=True)
        return model.eval()

    @torch.no_grad()
    def calibrate_loss_norms(self, dataloader, num_batches=None):
        """Estimate and freeze loss scales before training, without updating BatchNorm.

        Defaults to the configured norm_batches. The scales and freeze marker are
        checkpoint buffers. Call criterion.reset_norm() to resume rolling estimates.
        """
        criterion = self.criterion
        limit = criterion.norm_batches if num_batches is None else num_batches
        device = next(self.parameters()).device
        modes = {m: m.training for m in self.modules()}
        sums, counts = {}, {}
        self.eval()
        try:
            for batch in islice(dataloader, limit):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                pred = self.forward_raw(batch["image"])
                targets = self._ensure_targets(batch, pred["seg"])
                n = len(batch["image"])
                for term, value in criterion.raw_terms(pred, targets):
                    if torch.isfinite(value) and value > 0:
                        sums[term] = sums.get(term, 0.0) + float(value) * n
                        counts[term] = counts.get(term, 0) + n
        finally:
            for module, mode in modes.items():
                module.training = mode
        if not counts:
            raise ValueError("Calibration needs at least one batch with positive finite losses")
        criterion.reset_norm()
        for term in counts:
            term.update_norm(term.norm.new_tensor(sums[term] / counts[term]), counts[term])
        criterion.normalize = True
        criterion.norm_updates.fill_(criterion.norm_batches)
        return {t.name: t.norm.item() for t in criterion.terms}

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
        n, channels, h, w = seg.shape
        if channels == 1:
            seg = seg[:, 0]  # Interior probabilities, without a synthetic edge map.
        metas = batch_metas(batch, n, h, w)
        results: List[VectorCollection] = []
        for i in range(n):
            polys = self.polygonizer(seg[i], None if cf is None else cf[i])
            feats = [PolygonFeature(p, self.category_id, float(s)) for p, s in polys]
            results.append(VectorCollection(feats, metas[i]))
        return results


__all__ = ["FFLVectorizer"]
