"""HoliTracer models, target encoders and legacy checkpoint loading.

Registered models (:data:`earthvec.core.registry.MODELS`):

* ``holitracer_seg``     – :class:`HoliTracerSeg`, stage-1 context-aggregation segmentation.
* ``holitracer_tracer``  – :class:`HoliTracerTracer`, stage-2 polygon sequence tracer.
* ``holitracer``         – :class:`HoliTracerVectorizer`, full two-stage pipeline
  (segmentation -> mask contour reconstruction -> tracer refinement + corner selection).

Registered encoders (:data:`earthvec.core.registry.ENCODERS`): ``holitracer_seg`` (mask),
``holitracer_tracer`` (point-sequence windows) and ``holitracer`` (both).
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from shapely.geometry import MultiPolygon, Polygon
from torch import Tensor, nn

from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.datasets.encoders import MaskEncoder, TargetEncoder
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.postprocess.polygonize import make_valid_polygons, simplify_polygon

from .context_seg import ContextUPerNet, build_seg_backbone
from .contour_tracer import PolygonSequenceTracer
from .losses import SegmentationLoss, TracerLoss
from .polygonize import (
    LEGACY_OFFSET,
    group_points,
    make_training_windows,
    mask_contour_reconstruction,
    match_polygon_points,
    match_polygons,
    perturb_polygon_mask,
    prepare_tracing_rings,
    restore_group_points,
    window_crop_box,
)

__all__ = [
    "HoliTracerSeg",
    "HoliTracerTracer",
    "HoliTracerVectorizer",
    "HoliTracerSegEncoder",
    "HoliTracerTracerEncoder",
    "HoliTracerEncoder",
    "crop_and_resize",
    "load_legacy_holitracer_checkpoint",
    "convert_legacy_seg_state_dict",
    "convert_legacy_tracer_state_dict",
    "to_legacy_seg_state_dict",
    "to_legacy_tracer_state_dict",
]

TRACER_KEYS = ("tracer_points", "tracer_gt", "tracer_corner", "tracer_valid", "tracer_boxes", "tracer_window_mask")


# ============================================================================ #
# Helpers
# ============================================================================ #
def _fine_view(image: Tensor) -> Tensor:
    return image[:, 0] if image.dim() == 5 else image


def crop_and_resize(image: Tensor, boxes: Tensor, size: int) -> Tensor:
    """Crop ``image[C, H, W]`` at integer ``boxes[K, 4]`` (x0, y0, x1, y1) and resize to ``size``.

    Bilinear (``align_corners=False``), matching ``cv2.resize(..., INTER_LINEAR)`` used by the
    original tracer pipeline.
    """
    crops = []
    for x0, y0, x1, y1 in boxes.round().long().tolist():
        crop = image[:, y0:y1, x0:x1].unsqueeze(0)
        crops.append(F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False))
    if not crops:
        return image.new_zeros((0, image.shape[0], size, size))
    return torch.cat(crops, 0)


def _to_crop(points: Tensor, boxes: Tensor, size: int, offset: float) -> Tensor:
    """Input-pixel corner coords -> legacy crop coords (resized crop of ``size`` px)."""
    xy0 = boxes[:, None, :2]
    wh = (boxes[:, None, 2:] - boxes[:, None, :2]).clamp(min=1.0)
    return (points - offset - xy0) * (size / wh)


def _from_crop(points: Tensor, boxes: Tensor, size: int, offset: float) -> Tensor:
    xy0 = boxes[:, None, :2]
    wh = (boxes[:, None, 2:] - boxes[:, None, :2]).clamp(min=1.0)
    return points * (wh / size) + xy0 + offset


def _zero_loss(module: nn.Module) -> Tensor:
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return torch.zeros((), requires_grad=True)
    return sum(p.sum() * 0.0 for p in params)  # type: ignore[return-value]


def _extract_state(state: Any) -> Dict[str, Tensor]:
    """Unwrap ``{"state_dict"|"model_state_dict"|"model"|"net": ...}`` and strip DDP ``module.`` prefixes."""
    if isinstance(state, (str, os.PathLike)):
        state = torch.load(os.fspath(state), map_location="cpu", weights_only=False)
    for key in ("state_dict", "model_state_dict", "model", "net"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if not isinstance(state, dict):
        raise TypeError("Expected a state dict")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}


def _polygon_parts(geom: Any) -> List[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


# ============================================================================ #
# Legacy key mapping
# ============================================================================ #
_SYNC_BN_TMP_SUFFIXES = ("._tmp_running_mean", "._tmp_running_var", "._running_iter")


def convert_legacy_seg_state_dict(state: Any, resnet_stem: bool = False, prefix: str = "") -> Dict[str, Tensor]:
    """Map original ``UPerNet`` keys onto :class:`ContextUPerNet` keys.

    ``GCM.attention1x`` -> ``gcm.attention1x``, ``GCM.Squeue`` -> ``gcm.squeeze``; everything
    else (``backbone.*``, ``ppm_*``, ``fpn_*``, ``conv_fusion``, ``object_head``) keeps its name.
    Scratch buffers from legacy ``SynchronizedBatchNorm2d`` are dropped automatically.
    ``resnet_stem=True`` renames legacy ResNet ``backbone.conv1/bn1`` to ``backbone.stem.0/1``
    (registry ResNets); dilated ``resnet*_dilated`` backbones keep the legacy names.
    """
    out: Dict[str, Tensor] = {}
    for k, v in _extract_state(state).items():
        if k.endswith(_SYNC_BN_TMP_SUFFIXES):
            continue
        if k.startswith("GCM."):
            k = "gcm." + k[4:]
            k = k.replace("gcm.Squeue.", "gcm.squeeze.")
        if resnet_stem:
            k = k.replace("backbone.conv1.", "backbone.stem.0.").replace("backbone.bn1.", "backbone.stem.1.")
        out[prefix + k] = v
    return out


def to_legacy_seg_state_dict(state: Dict[str, Tensor], prefix: str = "") -> Dict[str, Tensor]:
    """Inverse of :func:`convert_legacy_seg_state_dict` (new -> original key names)."""
    out: Dict[str, Tensor] = {}
    for k, v in state.items():
        if prefix:
            if not k.startswith(prefix):
                continue
            k = k[len(prefix) :]
        k = k.replace("backbone.stem.0.", "backbone.conv1.").replace("backbone.stem.1.", "backbone.bn1.")
        if k.startswith("gcm."):
            k = "GCM." + k[4:]
            k = k.replace("GCM.squeeze.", "GCM.Squeue.")
        out[k] = v
    return out


_EVOLVE = re.compile(r"^evolve_vlr(\d+)\.")
_EVOLVERS = re.compile(r"^evolvers\.(\d+)\.")


def convert_legacy_tracer_state_dict(state: Any, prefix: str = "") -> Dict[str, Tensor]:
    """Map original ``VLRAsModel`` keys onto :class:`PolygonSequenceTracer` keys.

    ``evolve_vlr{i}.`` -> ``evolvers.{i}.``, ``vlr_cls.`` -> ``classifier.``, ``backbone.`` kept.
    """
    out: Dict[str, Tensor] = {}
    for k, v in _extract_state(state).items():
        k = _EVOLVE.sub(lambda m: f"evolvers.{m.group(1)}.", k)
        if k.startswith("vlr_cls."):
            k = "classifier." + k[len("vlr_cls.") :]
        out[prefix + k] = v
    return out


def to_legacy_tracer_state_dict(state: Dict[str, Tensor], prefix: str = "") -> Dict[str, Tensor]:
    """Inverse of :func:`convert_legacy_tracer_state_dict`."""
    out: Dict[str, Tensor] = {}
    for k, v in state.items():
        if prefix:
            if not k.startswith(prefix):
                continue
            k = k[len(prefix) :]
        k = _EVOLVERS.sub(lambda m: f"evolve_vlr{m.group(1)}.", k)
        if k.startswith("classifier."):
            k = "vlr_cls." + k[len("classifier.") :]
        out[k] = v
    return out


def _is_tracer_state(state: Dict[str, Tensor]) -> bool:
    return any(k.startswith(("evolve_vlr", "vlr_cls.", "evolvers.", "tracer.")) for k in state)


# ============================================================================ #
# Target encoders
# ============================================================================ #
@ENCODERS.register("holitracer_seg")
class HoliTracerSegEncoder(MaskEncoder):
    """Semantic ``mask`` target for :class:`HoliTracerSeg` (binary by default)."""

    def __init__(self, binary: bool = True, with_boundary: bool = False, boundary_width: int = 2) -> None:
        super().__init__(binary=binary, with_boundary=with_boundary, boundary_width=boundary_width)


@ENCODERS.register("holitracer_tracer")
class HoliTracerTracerEncoder(TargetEncoder):
    """Build tracer training windows on the fly from ground-truth polygons.

    For every GT polygon a *predicted* contour is obtained either from
    ``sample[pred_key]`` (a :class:`VectorCollection` of predicted polygons, IoU matched with
    threshold ``iou_threshold``) or – when no predictions are available – by rasterising the GT
    polygon, randomly shifting/dilating/eroding it and re-polygonising it with MCR. The contour
    is DP-simplified (``simplify_tolerance``), resampled every ``d`` px, matched point-by-point
    to the GT (:func:`match_polygon_points`) and cut into windows of ``num_points`` with stride
    ``step`` (:func:`make_training_windows`), exactly like ``tools/dataset/make_vector_h5.py``.

    Produces fixed-size tensors (``max_windows`` windows, zero padded):
    ``tracer_points``/``tracer_gt`` ``[K, L, 2]``, ``tracer_corner``/``tracer_valid`` ``[K, L]``,
    ``tracer_boxes`` ``[K, 4]`` (integer crop boxes) and ``tracer_window_mask`` ``[K]``.
    """

    def __init__(
        self,
        num_points: int = 32,
        step: int = 4,
        d: float = 25.0,
        margin: int = 50,
        max_windows: int = 16,
        simplify_tolerance: float = 3.0,
        iou_threshold: float = 0.8,
        point_jitter: float = 0.0,
        max_morph: int = 2,
        max_shift: float = 1.5,
        min_area: float = 16.0,
        pred_key: str = "pred_vectors",
        seed: Optional[int] = None,
    ) -> None:
        self.num_points = num_points
        self.step = step
        self.d = d
        self.margin = margin
        self.max_windows = max_windows
        self.simplify_tolerance = simplify_tolerance
        self.iou_threshold = iou_threshold
        self.point_jitter = point_jitter
        self.max_morph = max_morph
        self.max_shift = max_shift
        self.min_area = min_area
        self.pred_key = pred_key
        self._rng = np.random.default_rng(seed) if seed is not None else None

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample["image"]
        h, w = int(image.shape[-2]), int(image.shape[-1])
        vectors = sample.get("vectors") or VectorCollection()
        sample.update(self.encode(vectors, h, w, sample.get(self.pred_key)))
        return sample

    def _pairs(
        self, gts: List[Polygon], preds: Optional[List[Polygon]], h: int, w: int, rng: np.random.Generator
    ) -> List[Tuple[Polygon, Polygon]]:
        if preds:
            return [(preds[i], gts[j]) for i, j in match_polygons(preds, gts, self.iou_threshold).items()]
        pairs = []
        for g in gts:
            p = perturb_polygon_mask(g, h, w, rng, self.max_morph, self.max_shift)
            if p is not None and not p.is_empty:
                pairs.append((p, g))
        return pairs

    def windows(
        self, vectors: VectorCollection, height: int, width: int, pred_vectors: Optional[VectorCollection] = None
    ) -> List[Dict[str, np.ndarray]]:
        """All candidate windows of a sample (before sub-sampling / padding)."""
        rng = self._rng if self._rng is not None else np.random.default_rng()
        gts: List[Polygon] = []
        for geom in vectors.polygons().geometries:
            for part in _polygon_parts(geom):
                if part.area >= self.min_area:
                    gts.append(Polygon(part.exterior))
        preds = None
        if pred_vectors is not None and len(pred_vectors):
            preds = [Polygon(p.exterior) for g in pred_vectors.polygons().geometries for p in _polygon_parts(g)]
        out: List[Dict[str, np.ndarray]] = []
        for pred, gt in self._pairs(gts, preds, height, width, rng):
            if self.simplify_tolerance > 0:
                pred = simplify_polygon(pred, self.simplify_tolerance)
            if not pred.is_valid or pred.is_empty or not gt.is_valid:
                continue
            matched = match_polygon_points(pred, gt, self.d)
            if matched is None:
                continue
            pp, gg, vv = matched
            if self.point_jitter > 0:
                pp = pp + rng.normal(0.0, self.point_jitter, pp.shape)
            out.extend(
                make_training_windows(pp, gg, vv, height, width, self.num_points, self.step, self.d, self.margin)
            )
        if self.max_windows and len(out) > self.max_windows:
            keep = rng.choice(len(out), self.max_windows, replace=False)
            out = [out[i] for i in sorted(keep)]
        return out

    def encode(
        self, vectors: VectorCollection, height: int, width: int, pred_vectors: Optional[VectorCollection] = None
    ) -> Dict[str, Tensor]:
        wins = self.windows(vectors, height, width, pred_vectors)
        k = max(self.max_windows, 1) if self.max_windows else max(len(wins), 1)
        L = self.num_points
        out = {
            "tracer_points": torch.zeros(k, L, 2),
            "tracer_gt": torch.zeros(k, L, 2),
            "tracer_corner": torch.zeros(k, L),
            "tracer_valid": torch.zeros(k, L),
            "tracer_boxes": torch.zeros(k, 4),
            "tracer_window_mask": torch.zeros(k, dtype=torch.bool),
        }
        for i, wd in enumerate(wins[:k]):
            out["tracer_points"][i] = torch.from_numpy(wd["pred"])
            out["tracer_gt"][i] = torch.from_numpy(wd["gt"])
            out["tracer_corner"][i] = torch.from_numpy(wd["corner"])
            out["tracer_valid"][i] = torch.from_numpy(wd["valid"])
            out["tracer_boxes"][i] = torch.from_numpy(wd["box"])
            out["tracer_window_mask"][i] = True
        return out


@ENCODERS.register("holitracer")
class HoliTracerEncoder(TargetEncoder):
    """``holitracer_seg`` + ``holitracer_tracer`` targets (joint training of the pipeline)."""

    def __init__(self, seg: Optional[Dict[str, Any]] = None, tracer: Optional[Dict[str, Any]] = None) -> None:
        self.seg = HoliTracerSegEncoder(**(seg or {}))
        self.tracer = HoliTracerTracerEncoder(**(tracer or {}))

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        sample = self.seg(sample)
        return self.tracer(sample)

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, Tensor]:
        out = self.seg.encode(vectors, height, width)
        out.update(self.tracer.encode(vectors, height, width))
        return out


# ============================================================================ #
# Stage 1: segmentation
# ============================================================================ #
@MODELS.register("holitracer_seg")
class HoliTracerSeg(BasePolygonVectorizer):
    """HoliTracer context-aggregation segmentation network (stage 1).

    ``forward_raw(image[B, S, C, H, W]) -> {"seg_logits": [B, num_classes, H, W]}`` (plain
    ``[B, C, H, W]`` when ``use_context=False``). ``postprocess`` polygonises the predicted mask
    with :func:`earthvec.postprocess.polygonize.instance_polygons_from_mask`.
    """

    default_encoder = "holitracer_seg"
    requires_multiscale_context = True
    multiscale_factors = (1, 3, 6)

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "swin_l",
        num_classes: int = 2,
        pretrained: Union[bool, str] = False,
        in_channels: int = 3,
        use_context: bool = True,
        multiscale_factors: Sequence[int] = (1, 3, 6),
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        fpn_dim: int = 512,
        gcm_heads: int = 2,
        context_grad: bool = False,
        loss: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.5,
        min_area: float = 10.0,
        simplify_tolerance: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.requires_multiscale_context = bool(use_context)
        self.multiscale_factors = tuple(int(f) for f in multiscale_factors) if use_context else (1,)
        self.segmentor = ContextUPerNet(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            in_channels=in_channels,
            use_context=use_context,
            pool_scales=pool_scales,
            fpn_dim=fpn_dim,
            gcm_heads=gcm_heads,
            context_grad=context_grad,
        )
        self.criterion = SegmentationLoss(**(loss or {}))
        self.score_threshold = score_threshold
        self.min_area = min_area
        self.simplify_tolerance = simplify_tolerance

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        return {"seg_logits": self.segmentor(image)}

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        return self.criterion(outputs["seg_logits"], batch["mask"])

    def foreground_masks(self, logits: Tensor) -> List[List[Tuple[int, np.ndarray, np.ndarray]]]:
        """Per image: ``[(category_id, mask bool[H, W], prob float[H, W]), ...]``."""
        prob = logits.detach().float().softmax(1).cpu().numpy()
        out = []
        for p in prob:
            items = []
            if self.num_classes == 2:
                items.append((1, p[1] > self.score_threshold, p[1]))
            else:
                arg = p.argmax(0)
                for c in range(1, self.num_classes):
                    items.append((c, arg == c, p[c]))
            out.append(items)
        return out

    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        from earthvec.postprocess.polygonize import instance_polygons_from_mask

        logits = outputs["seg_logits"]
        metas = batch_metas(batch, logits.shape[0], logits.shape[-2], logits.shape[-1])
        results = []
        for items, meta in zip(self.foreground_masks(logits), metas):
            feats = []
            for cat, mask, prob in items:
                values = np.where(mask, np.maximum(prob, 1e-3), 0.0).astype(np.float32)
                for poly, score in instance_polygons_from_mask(values, 0.0, self.min_area, 0.0):
                    if self.simplify_tolerance > 0:
                        poly = simplify_polygon(poly, self.simplify_tolerance)
                    feats.append(PolygonFeature(poly, int(cat), float(score)))
            results.append(VectorCollection(feats, meta))
        return results

    # ------------------------------------------------------------------ #
    def _uses_resnet_stem(self) -> bool:
        return "backbone.stem.0.weight" in self.segmentor.state_dict()

    def load_legacy_state_dict(self, state: Any, strict: bool = True):
        """Load an original HoliTracer ``UPerNet`` checkpoint (path or state dict)."""
        mapped = convert_legacy_seg_state_dict(state, resnet_stem=self._uses_resnet_stem())
        return self.segmentor.load_state_dict(mapped, strict=strict)

    def legacy_state_dict(self) -> Dict[str, Tensor]:
        """State dict with original ``UPerNet`` key names."""
        return to_legacy_seg_state_dict(self.segmentor.state_dict())


# ============================================================================ #
# Stage 2: tracer
# ============================================================================ #
@MODELS.register("holitracer_tracer")
class HoliTracerTracer(BasePolygonVectorizer):
    """HoliTracer polygon sequence tracer (stage 2, VLRAs).

    Training consumes the windows produced by :class:`HoliTracerTracerEncoder` (or
    :class:`~earthvec.datasets.polygon.holitracer_h5.HoliTracerH5Dataset` in ``"vector"``
    mode): every window is cropped from ``batch["image"]`` (``crop_margin`` px around its points),
    resized to ``crop_size`` and refined; the loss is computed in resized-crop pixels like the
    original. :meth:`refine_polygons` runs the original inference procedure on arbitrary
    polygons; :meth:`postprocess` refines the polygons in ``batch["vectors"]``.
    """

    default_encoder = "holitracer_tracer"
    requires_multiscale_context = False

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any], nn.Module] = "swin_l",
        pretrained: Union[bool, str] = False,
        in_channels: int = 3,
        num_points: int = 32,
        num_evolve: int = 4,
        down_ratio: int = 4,
        crop_size: int = 512,
        crop_margin: int = 50,
        d: float = 25.0,
        simplify_tolerance: float = 5.0,
        corner_threshold: float = 0.1,
        min_area: float = 100.0,
        tracer_batch_size: int = 32,
        freeze_backbone: bool = True,
        state_dim: int = 256,
        offset_layers: int = 7,
        offset_heads: int = 8,
        offset_ff: int = 2048,
        cls_layers: int = 3,
        cls_heads: int = 8,
        cls_ff: int = 512,
        dropout: float = 0.1,
        loss: Optional[Dict[str, Any]] = None,
        coord_offset: float = LEGACY_OFFSET,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        bb = build_seg_backbone(backbone, pretrained, in_channels)
        self.tracer = PolygonSequenceTracer(
            bb,
            num_points=num_points,
            num_evolve=num_evolve,
            down_ratio=down_ratio,
            state_dim=state_dim,
            offset_layers=offset_layers,
            offset_heads=offset_heads,
            offset_ff=offset_ff,
            cls_layers=cls_layers,
            cls_heads=cls_heads,
            cls_ff=cls_ff,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
        )
        self.num_points = num_points
        self.down_ratio = down_ratio
        self.crop_size = crop_size
        self.crop_margin = crop_margin
        self.d = d
        self.simplify_tolerance = simplify_tolerance
        self.corner_threshold = corner_threshold
        self.min_area = min_area
        self.tracer_batch_size = tracer_batch_size
        self.coord_offset = coord_offset
        self.criterion = TracerLoss(**(loss or {}))

    # ------------------------------------------------------------------ #
    def forward(self, batch: Any) -> Dict[str, Tensor]:
        if isinstance(batch, dict) and "tracer_points" in batch:
            return self.forward_windows(batch)
        return super().forward(batch)

    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        """Stride-``down_ratio`` tracer features of the (fine view of the) image."""
        return {"tracer_features": self.tracer.extract_features(_fine_view(image))}

    def _run_windows(self, crops: Tensor, points: Tensor, valid: Tensor) -> Tuple[Tensor, Tensor]:
        feat_pts = points / self.down_ratio * valid.unsqueeze(-1)
        return self.tracer(crops, feat_pts, valid)

    def forward_windows(self, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Crop + refine all valid training windows of a batch."""
        image = _fine_view(batch["image"])
        wmask = batch["tracer_window_mask"].bool()
        b_idx, k_idx = wmask.nonzero(as_tuple=True)
        L = batch["tracer_points"].shape[-2]
        if b_idx.numel() == 0:
            z = image.new_zeros((0, L, 2))
            return {"refined_points": z, "corner_logits": image.new_zeros((0, L)), "target_points": z,
                    "target_corner": image.new_zeros((0, L)), "target_valid": image.new_zeros((0, L))}
        boxes = batch["tracer_boxes"][b_idx, k_idx].to(image.dtype)
        crops = torch.cat(
            [crop_and_resize(image[b], boxes[i : i + 1], self.crop_size) for i, b in enumerate(b_idx.tolist())], 0
        )
        valid = batch["tracer_valid"][b_idx, k_idx].to(image.dtype)
        pts = _to_crop(batch["tracer_points"][b_idx, k_idx].to(image.dtype), boxes, self.crop_size, self.coord_offset)
        gts = _to_crop(batch["tracer_gt"][b_idx, k_idx].to(image.dtype), boxes, self.crop_size, self.coord_offset)
        refined, logits = self._run_windows(crops, pts * valid.unsqueeze(-1), valid)
        return {
            "refined_points": refined,
            "corner_logits": logits,
            "target_points": gts * valid.unsqueeze(-1),
            "target_corner": batch["tracer_corner"][b_idx, k_idx].to(image.dtype),
            "target_valid": valid,
        }

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        if "refined_points" not in outputs:
            outputs = self.forward_windows(batch)
        if outputs["refined_points"].shape[0] == 0:
            z = _zero_loss(self)
            return {"loss": z, "loss_reg": z.detach(), "loss_cls": z.detach(), "loss_angle": z.detach()}
        return self.criterion(
            outputs["refined_points"],
            outputs["target_points"],
            outputs["corner_logits"],
            outputs["target_corner"],
            outputs["target_valid"],
        )

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def refine_polygons(
        self,
        image: Tensor,
        polygons: Sequence[Any],
        scores: Optional[Sequence[float]] = None,
        category_ids: Optional[Sequence[int]] = None,
    ) -> List[PolygonFeature]:
        """Original HoliTracer tracing of ``polygons`` on ``image[C, H, W]`` (pixel coords).

        DP simplify -> resample every ``d`` px -> windows of ``num_points`` (50 % overlap) ->
        crop/resize/refine -> merge windows -> keep points with corner probability >
        ``corner_threshold``. Returns refined :class:`PolygonFeature` s with ``corner_scores``.
        """
        if image.dim() == 4:
            image = image[0]
        _, H, W = image.shape
        L, off = self.num_points, self.coord_offset
        win_pts: List[np.ndarray] = []
        win_cnt: List[int] = []
        win_box: List[Tuple[int, int, int, int]] = []
        entries: List[Tuple[int, List[Optional[List[int]]]]] = []
        for pi, geom in enumerate(polygons):
            if geom is None or geom.is_empty or geom.area < self.min_area:
                continue
            for part in _polygon_parts(geom):
                rings = prepare_tracing_rings(part, self.simplify_tolerance, self.d)
                ring_windows: List[Optional[List[int]]] = []
                for ring in rings:
                    ring = ring - off
                    if len(ring) < 3:
                        ring_windows.append(None)
                        continue
                    groups, counts = group_points(ring, L)
                    ids = []
                    for g, n in zip(groups, counts):
                        win_pts.append(g)
                        win_cnt.append(int(n))
                        win_box.append(window_crop_box(g[:n], H, W, self.crop_margin))
                        ids.append(len(win_pts) - 1)
                    ring_windows.append(ids)
                if ring_windows:
                    entries.append((pi, ring_windows))
        if not win_pts:
            return []

        m = len(win_pts)
        refined = np.zeros((m, L, 2), np.float64)
        probs = np.zeros((m, L), np.float64)
        dev, dt = image.device, image.dtype
        pts_all = torch.from_numpy(np.stack(win_pts)).to(dev, dt)
        cnt_all = torch.tensor(win_cnt, device=dev)
        box_all = torch.tensor(win_box, device=dev, dtype=dt)
        S = self.crop_size
        for s in range(0, m, max(self.tracer_batch_size, 1)):
            e = min(s + self.tracer_batch_size, m)
            boxes = box_all[s:e]
            valid = (torch.arange(L, device=dev)[None] < cnt_all[s:e, None]).to(dt)
            xy0 = boxes[:, None, :2]
            wh = (boxes[:, None, 2:] - xy0).clamp(min=1.0)
            pts = (pts_all[s:e] - xy0) * (S / wh) * valid.unsqueeze(-1)
            crops = crop_and_resize(image, boxes, S)
            out_pts, logits = self._run_windows(crops, pts, valid)
            out_pts = out_pts.clamp(0, S) * (wh / S) + xy0
            refined[s:e] = out_pts.double().cpu().numpy()
            probs[s:e] = torch.sigmoid(logits).double().cpu().numpy()

        feats: List[PolygonFeature] = []
        for pi, ring_windows in entries:
            rings_out: List[Tuple[np.ndarray, np.ndarray]] = []
            ok = True
            for ri, ids in enumerate(ring_windows):
                if ids is None:
                    if ri == 0:
                        ok = False
                        break
                    continue
                pts, cor = restore_group_points(
                    [refined[i, : win_cnt[i]] for i in ids], [probs[i, : win_cnt[i]] for i in ids], L
                )
                if len(pts) < 3:
                    if ri == 0:
                        ok = False
                        break
                    continue
                keep = cor > self.corner_threshold
                if keep.sum() < 3:
                    if ri == 0:
                        ok = False
                        break
                    continue
                rings_out.append((pts[keep] + off, cor[keep]))
            if not ok or not rings_out:
                continue
            ext, ext_scores = rings_out[0]
            holes = [r for r, _ in rings_out[1:]]
            all_v = np.concatenate([r for r, _ in rings_out])
            all_s = np.concatenate([c for _, c in rings_out])
            geom = polygons[pi]
            score = float(scores[pi]) if scores is not None else max(0.9, min(geom.area / (512 * 512), 0.99))
            cat = int(category_ids[pi]) if category_ids is not None else 1
            try:
                cand = make_valid_polygons(Polygon(ext, holes))
            except Exception:  # pragma: no cover - degenerate rings
                continue
            for poly in cand:
                if poly.area <= 0:
                    continue
                verts = np.asarray(poly.exterior.coords)[:-1]
                dist = np.linalg.norm(verts[:, None, :] - all_v[None], axis=2)
                cs = all_s[dist.argmin(1)]
                feats.append(
                    PolygonFeature(poly, cat, score, properties={"traced": True}, corner_scores=cs.astype(np.float64))
                )
        return feats

    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        """Refine the polygons given in ``batch["vectors"]`` (e.g. stage-1 predictions)."""
        if batch is None or "image" not in batch:
            raise ValueError("HoliTracerTracer.postprocess needs batch['image']")
        image = _fine_view(batch["image"])
        metas = batch_metas(batch, image.shape[0], image.shape[-2], image.shape[-1])
        inputs = batch.get("vectors") or [VectorCollection() for _ in range(image.shape[0])]
        results = []
        for b in range(image.shape[0]):
            polys = inputs[b].polygons()
            feats = self.refine_polygons(
                image[b], polys.geometries, [f.score for f in polys], [f.category_id for f in polys]
            )
            results.append(VectorCollection(feats, metas[b]))
        return results

    # ------------------------------------------------------------------ #
    def load_legacy_state_dict(self, state: Any, strict: bool = True):
        """Load an original ``VLRAsModel`` checkpoint (path or state dict)."""
        return self.tracer.load_state_dict(convert_legacy_tracer_state_dict(state), strict=strict)

    def legacy_state_dict(self) -> Dict[str, Tensor]:
        return to_legacy_tracer_state_dict(self.tracer.state_dict())


# ============================================================================ #
# Full pipeline
# ============================================================================ #
@MODELS.register("holitracer")
class HoliTracerVectorizer(BasePolygonVectorizer):
    """Two-stage HoliTracer vectorizer.

    ``forward_raw(image[B, S, C, H, W]) -> {"seg_logits"}``; ``postprocess`` runs mask contour
    reconstruction on the predicted mask and – if ``use_tracer`` – refines every contour with
    the tracer on the fine view ``batch["image"][:, 0]``, returning polygons made of the
    predicted corners (``corner_scores`` attached). With ``use_tracer=False`` the (simplified)
    MCR polygons are returned.

    ``seg`` / ``tracer`` dicts override the stage kwargs; ``tracer_backbone`` defaults to
    ``backbone`` (the original initialises the tracer backbone from the segmentation
    checkpoint). ``share_backbone=True`` reuses the segmentation backbone module for the tracer.
    """

    default_encoder = "holitracer_seg"
    requires_multiscale_context = True
    multiscale_factors = (1, 3, 6)

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "swin_l",
        num_classes: int = 2,
        pretrained: Union[bool, str] = False,
        in_channels: int = 3,
        use_context: bool = True,
        multiscale_factors: Sequence[int] = (1, 3, 6),
        use_tracer: bool = True,
        tracer_backbone: Optional[Union[str, Dict[str, Any]]] = None,
        share_backbone: bool = False,
        train_tracer: bool = False,
        tracer_loss_weight: float = 1.0,
        min_area: float = 10.0,
        simplify_tolerance: float = 1.0,
        seg: Optional[Dict[str, Any]] = None,
        tracer: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.requires_multiscale_context = bool(use_context)
        self.multiscale_factors = tuple(int(f) for f in multiscale_factors) if use_context else (1,)
        seg_kw = dict(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            in_channels=in_channels,
            use_context=use_context,
            multiscale_factors=multiscale_factors,
            min_area=min_area,
        )
        seg_kw.update(seg or {})
        self.seg_model = HoliTracerSeg(**seg_kw)
        self.use_tracer = use_tracer
        self.train_tracer = train_tracer
        self.tracer_loss_weight = tracer_loss_weight
        self.min_area = min_area
        self.simplify_tolerance = simplify_tolerance
        self.tracer_model: Optional[HoliTracerTracer] = None
        if use_tracer:
            tr_kw: Dict[str, Any] = dict(backbone=tracer_backbone or backbone, in_channels=in_channels)
            tr_kw.update(tracer or {})
            if share_backbone:
                tr_kw["backbone"] = self.seg_model.segmentor.backbone
                tr_kw["freeze_backbone"] = False
            self.tracer_model = HoliTracerTracer(**tr_kw)
            if share_backbone:
                # gradients are still blocked for the tracer path; the module stays trainable for stage 1
                self.tracer_model.tracer.freeze_backbone = False
                self.tracer_model.tracer.extract_features = self._shared_features  # type: ignore[assignment]

    def _shared_features(self, image: Tensor) -> Tensor:
        assert self.tracer_model is not None
        bb = self.seg_model.segmentor.backbone
        with torch.no_grad():
            if hasattr(bb, "forward_stage"):
                return bb.forward_stage(image, self.tracer_model.tracer.feature_index)
            return bb(image)[self.tracer_model.tracer.feature_index]

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        return self.seg_model.forward_raw(image)

    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        losses = dict(self.seg_model.compute_loss(outputs, batch))
        if self.train_tracer and self.tracer_model is not None and all(k in batch for k in TRACER_KEYS):
            tl = self.tracer_model.compute_loss({}, batch)
            for k, v in tl.items():
                losses[f"tracer_{k}"] = v
            losses["loss"] = losses["loss"] + self.tracer_loss_weight * tl["loss"]
        return losses

    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        logits = outputs["seg_logits"]
        n, _, h, w = logits.shape
        metas = batch_metas(batch, n, h, w)
        image = None
        if batch is not None and "image" in batch:
            image = _fine_view(batch["image"])
        results = []
        for b, items in enumerate(self.seg_model.foreground_masks(logits)):
            feats: List[PolygonFeature] = []
            for cat, mask, prob in items:
                polys = mask_contour_reconstruction(mask, prob, min_area=self.min_area)
                if not polys:
                    continue
                if self.use_tracer and self.tracer_model is not None and image is not None:
                    feats.extend(
                        self.tracer_model.refine_polygons(
                            image[b], [p for p, _ in polys], [s for _, s in polys], [cat] * len(polys)
                        )
                    )
                else:
                    for p, s in polys:
                        if self.simplify_tolerance > 0:
                            p = simplify_polygon(p, self.simplify_tolerance)
                        feats.append(PolygonFeature(p, int(cat), float(s)))
            results.append(VectorCollection(feats, metas[b]))
        return results

    # ------------------------------------------------------------------ #
    def load_legacy_state_dict(self, state: Any, strict: bool = True) -> Dict[str, Any]:
        """Load original checkpoints.

        ``state`` may be ``{"seg": seg_state, "tracer": tracer_state}`` (either optional) or a
        single legacy state dict / path whose type (UPerNet vs VLRAs) is auto-detected.
        """
        results: Dict[str, Any] = {}
        if isinstance(state, dict) and set(state) <= {"seg", "tracer"} and state:
            items = state
        else:
            sd = _extract_state(state)
            items = {"tracer" if _is_tracer_state(sd) else "seg": sd}
        if items.get("seg") is not None:
            results["seg"] = self.seg_model.load_legacy_state_dict(items["seg"], strict=strict)
        if items.get("tracer") is not None:
            if self.tracer_model is None:
                raise ValueError("Model was built with use_tracer=False")
            results["tracer"] = self.tracer_model.load_legacy_state_dict(items["tracer"], strict=strict)
        return results


def load_legacy_holitracer_checkpoint(
    seg_path: Optional[Union[str, os.PathLike, Dict[str, Tensor]]] = None,
    tracer_path: Optional[Union[str, os.PathLike, Dict[str, Tensor]]] = None,
    strict: bool = True,
    **model_kwargs: Any,
) -> BasePolygonVectorizer:
    """Build a HoliTracer model and load original checkpoints into it.

    * both paths -> :class:`HoliTracerVectorizer` (``use_tracer=True``);
    * only ``seg_path`` -> :class:`HoliTracerVectorizer` with ``use_tracer=False``;
    * only ``tracer_path`` -> :class:`HoliTracerTracer`.

    ``model_kwargs`` are forwarded to the model constructor (e.g. ``backbone="swin_l"``,
    ``use_context=True``, ``tracer={"num_evolve": 4}``). The original seg configs used
    ``backbone="swin_l"`` with ``isContext=True``; the tracer (``VLRAsModel``) used
    ``num_points=32``, ``vlr_num=4``.
    """
    if seg_path is None and tracer_path is None:
        raise ValueError("Provide seg_path and/or tracer_path")
    if seg_path is None:
        model_kwargs.pop("use_tracer", None)
        tracer = HoliTracerTracer(**model_kwargs)
        tracer.load_legacy_state_dict(tracer_path, strict=strict)
        return tracer
    model_kwargs.setdefault("use_tracer", tracer_path is not None)
    model = HoliTracerVectorizer(**model_kwargs)
    model.load_legacy_state_dict({"seg": seg_path, "tracer": tracer_path}, strict=strict)
    return model
