"""Polygon (building footprint) evaluation metrics in pure Python.

Everything here works on *pixel-space* geometries: :class:`~earthvec.core.structures.VectorCollection`
objects, lists of :class:`~earthvec.core.structures.PolygonFeature`, lists of shapely
(multi)polygons, ``(N, 2)`` coordinate arrays or COCO-style annotation dicts. No pycocotools is
required; the COCO evaluation protocol is re-implemented with shapely polygon IoUs.

Implemented metrics
-------------------
* :func:`mask_metrics`, :func:`pixel_metrics`, :func:`boundary_iou`, :class:`ConfusionMatrix` –
  raster IoU / F1 (Dice) / precision / recall / accuracy, boundary IoU, streaming (m)IoU.
* :func:`coco_ap` / :class:`CocoEvaluator` – COCO AP / AR (``segm`` or ``bbox``) with the exact
  ``COCOeval`` matching, 101-point interpolation, area ranges, ``maxDets`` and crowd handling.
* :func:`ciou` / :func:`n_ratio` – C-IoU and N-ratio (PolyWorld / HiSup definition).
* :func:`polis` – PoLiS distance (Avbelj et al.) with bbox-IoU matching (HiSup protocol).
* :func:`max_tangent_angle_error` – MTA (Girard et al., frame-field learning protocol).
* :func:`junction_metrics` – vertex precision / recall / F1 within distance thresholds.
* :class:`PolygonMetrics` – stateful per-image accumulator registered as ``METRICS["polygon"]``.

Image inputs
------------
Multi-image functions accept either a mapping ``{image_id: image}`` or a sequence of images,
where an *image* is any of the single-image inputs above. A single image may also be passed
directly (e.g. a ``VectorCollection`` or a list of shapely polygons). An empty list is treated
as a single empty image (or as "no instances in every image" when the other side has several).
"""

from __future__ import annotations

import math
from multiprocessing import Pool
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from earthvec.core.registry import METRICS
from earthvec.core.structures import VectorCollection, VectorFeature
from earthvec.postprocess.polygonize import make_valid_polygons, rasterize_polygons

ImageLike = Any  # VectorCollection | Sequence[geometry | feature | dict | array] | geometry | None

_EPS_SPACING = float(np.spacing(1))
COCO_AREA_LABELS = ("all", "small", "medium", "large")
COCO_AREA_RANGES = ((0.0, 1e5**2), (0.0, 32.0**2), (32.0**2, 96.0**2), (96.0**2, 1e5**2))


# ============================================================================ #
# Input normalisation
# ============================================================================ #
class Instance(NamedTuple):
    """One polygon instance used internally by the metrics."""

    geometry: BaseGeometry
    score: float = 1.0
    category_id: int = 1
    iscrowd: bool = False


def _coco_segmentation_to_geom(seg: Any) -> BaseGeometry:
    if isinstance(seg, dict):
        raise ValueError("RLE segmentations are not supported; pass polygons instead")
    parts = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in seg if len(s) >= 6]
    polys = [Polygon(p) for p in parts]
    if not polys:
        return Polygon()
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def _is_geom_like(x: Any) -> bool:
    if isinstance(x, (BaseGeometry, VectorFeature)):
        return True
    if isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[-1] == 2:
        return True
    if isinstance(x, dict) and ("segmentation" in x or "geometry" in x):
        return True
    if (
        isinstance(x, tuple)
        and 2 <= len(x) <= 4
        and isinstance(x[0], (BaseGeometry, np.ndarray))
        and all(isinstance(v, (int, float, bool, np.number)) for v in x[1:])
    ):
        return True  # (geometry, score[, category_id[, iscrowd]])
    return False


def _to_instances(item: ImageLike) -> List[Instance]:
    """Convert any single-image input into a list of polygonal :class:`Instance` objects."""
    if item is None:
        return []
    if isinstance(item, VectorCollection):
        item = item.features
    if isinstance(item, (BaseGeometry, VectorFeature, dict, np.ndarray)) or (
        isinstance(item, tuple) and _is_geom_like(item)
    ):
        item = [item]
    out: List[Instance] = []
    for x in item:
        if isinstance(x, Instance):
            inst = x
        elif isinstance(x, VectorFeature):
            props = x.properties or {}
            inst = Instance(x.geometry, float(x.score), int(x.category_id), bool(props.get("iscrowd", False)))
        elif isinstance(x, BaseGeometry):
            inst = Instance(x)
        elif isinstance(x, np.ndarray):
            inst = Instance(Polygon(np.asarray(x, dtype=np.float64).reshape(-1, 2)))
        elif isinstance(x, dict):
            if "segmentation" in x:
                geom = _coco_segmentation_to_geom(x["segmentation"])
            else:
                g = x["geometry"]
                geom = g if isinstance(g, BaseGeometry) else shape(g)
            inst = Instance(
                geom,
                float(x.get("score", 1.0)),
                int(x.get("category_id", 1)),
                bool(x.get("iscrowd", False)),
            )
        elif isinstance(x, tuple):
            geom = x[0] if isinstance(x[0], BaseGeometry) else Polygon(np.asarray(x[0]).reshape(-1, 2))
            score = float(x[1]) if len(x) > 1 else 1.0
            cat = int(x[2]) if len(x) > 2 else 1
            crowd = bool(x[3]) if len(x) > 3 else False
            inst = Instance(geom, score, cat, crowd)
        else:
            raise TypeError(f"Unsupported polygon input of type {type(x)}")
        if isinstance(inst.geometry, (Polygon, MultiPolygon)) and not inst.geometry.is_empty:
            out.append(inst)
    return out


def _single_kind(x: Any) -> Optional[bool]:
    """``True`` if ``x`` is one image, ``False`` if it holds several, ``None`` if ambiguous."""
    if x is None:
        return True
    if isinstance(x, (VectorCollection, BaseGeometry, VectorFeature, np.ndarray)):
        return True
    if isinstance(x, dict) and ("segmentation" in x or "geometry" in x):
        return True
    if isinstance(x, Mapping):
        return False
    if isinstance(x, tuple) and _is_geom_like(x):
        return True
    seq = list(x)
    if not seq:
        return None
    return True if _is_geom_like(seq[0]) or isinstance(seq[0], Instance) else False


def _as_image_dict(x: Any) -> Tuple[Dict[Any, Any], Optional[bool]]:
    kind = _single_kind(x)
    if kind is None:
        return {0: []}, None
    if kind:
        return {0: x}, True
    if isinstance(x, Mapping):
        return dict(x), False
    return {i: v for i, v in enumerate(x)}, False


def _pair_images(preds: Any, gts: Any) -> List[Tuple[Any, Any, Any]]:
    """Pair prediction / ground-truth images. Returns ``[(key, pred_image, gt_image), ...]``."""
    pd, pk = _as_image_dict(preds)
    gd, gk = _as_image_dict(gts)
    if pk is None and gk is False:
        pd = {k: [] for k in gd}
    elif gk is None and pk is False:
        gd = {k: [] for k in pd}
    elif isinstance(preds, Mapping) or isinstance(gts, Mapping):
        pass  # keyed union below
    elif len(pd) != len(gd):
        raise ValueError(f"Number of prediction images ({len(pd)}) != ground-truth images ({len(gd)})")
    keys = list(gd) + [k for k in pd if k not in gd]
    return [(k, pd.get(k), gd.get(k)) for k in keys]


def _per_image(value: Any, key: Any, idx: int) -> Any:
    if value is None or isinstance(value, (int, float, np.integer, np.floating)):
        return value
    if isinstance(value, Mapping):
        return value.get(key)
    return value[idx]


def _resolve_size(
    height: Optional[int], width: Optional[int], items: Sequence[Any], insts: Sequence[Instance]
) -> Tuple[int, int]:
    """Image size from explicit values, attached ``GeoMeta`` or the geometry extent."""
    h, w = height, width
    if h is None or w is None:
        for it in items:
            meta = getattr(it, "meta", None)
            if meta is not None:
                h = meta.height if h is None else h
                w = meta.width if w is None else w
                break
    if h is None or w is None:
        maxx, maxy = 1.0, 1.0
        for inst in insts:
            b = inst.geometry.bounds
            maxx, maxy = max(maxx, b[2]), max(maxy, b[3])
        h = int(math.ceil(maxy)) if h is None else h
        w = int(math.ceil(maxx)) if w is None else w
    return int(h), int(w)


def _repair(geom: BaseGeometry) -> BaseGeometry:
    """Return a valid polygonal geometry (possibly empty)."""
    if geom.is_valid:
        return geom
    parts = make_valid_polygons(geom)
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def _valid_geoms(insts: Sequence[Instance]) -> np.ndarray:
    arr = np.empty(len(insts), dtype=object)
    for i, inst in enumerate(insts):
        arr[i] = _repair(inst.geometry)
    return arr


def _polygon_parts(geom: BaseGeometry) -> List[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def count_vertices(geom: BaseGeometry, include_holes: bool = False) -> int:
    """Number of distinct polygon vertices (closing duplicate excluded) of all parts."""
    n = 0
    for p in _polygon_parts(geom):
        n += max(len(p.exterior.coords) - 1, 0)
        if include_holes:
            n += sum(max(len(r.coords) - 1, 0) for r in p.interiors)
    return n


def polygon_vertices(item: ImageLike, include_holes: bool = False) -> np.ndarray:
    """Stack the exterior vertices (no closing duplicate) of every polygon into ``(N, 2)``."""
    pts = []
    for inst in _to_instances(item):
        for p in _polygon_parts(inst.geometry):
            rings = [p.exterior, *p.interiors] if include_holes else [p.exterior]
            for r in rings:
                c = np.asarray(r.coords, dtype=np.float64)[:-1, :2]
                if len(c):
                    pts.append(c)
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 2), dtype=np.float64)


def _union_mask(insts: Sequence[Instance], height: int, width: int) -> np.ndarray:
    geoms = [g for g in _valid_geoms(insts) if not g.is_empty]
    return rasterize_polygons(geoms, height, width).astype(bool)


def _run(fn: Any, tasks: List[Any], num_workers: int) -> List[Any]:
    if num_workers and num_workers > 1 and len(tasks) > 1:
        with Pool(processes=int(num_workers)) as pool:
            return list(pool.imap(fn, tasks, chunksize=max(1, len(tasks) // (4 * num_workers))))
    return [fn(t) for t in tasks]


# ============================================================================ #
# Pixel metrics
# ============================================================================ #
def _binary_scores(tp: float, fp: float, fn: float, tn: float) -> Dict[str, float]:
    """Binary scores; undefined ratios follow the "void is perfect" convention."""
    union = tp + fp + fn
    total = union + tn
    iou = tp / union if union > 0 else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if union > 0 else 1.0
    precision = tp / (tp + fp) if tp + fp > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn > 0 else (1.0 if fp == 0 else 0.0)
    accuracy = (tp + tn) / total if total > 0 else 1.0
    return {
        "iou": float(iou),
        "f1": float(f1),
        "dice": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
    }


def _binary_counts(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Tuple[int, int, int, int]:
    p = np.asarray(pred_mask) > 0
    g = np.asarray(gt_mask) > 0
    if p.shape != g.shape:
        raise ValueError(f"Mask shapes differ: {p.shape} vs {g.shape}")
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    return tp, fp, fn, int(p.size - tp - fp - fn)


def mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """IoU, F1/Dice, precision, recall and accuracy of two binary masks (``> 0`` is foreground).

    When both masks are empty IoU = F1 = 1 (HiSup / PolyWorld convention).
    """
    return _binary_scores(*_binary_counts(pred_mask, gt_mask))


def pixel_metrics(pred: ImageLike, gt: ImageLike, height: int, width: int) -> Dict[str, float]:
    """Rasterise the union of ``pred`` and ``gt`` polygons (pixel-centre rule) and score them."""
    pm = _union_mask(_to_instances(pred), height, width)
    gm = _union_mask(_to_instances(gt), height, width)
    return mask_metrics(pm, gm)


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = mask.shape
    dilation = max(1, int(round(dilation_ratio * math.sqrt(h**2 + w**2))))
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((3, 3), dtype=np.uint8), iterations=dilation)[1 : h + 1, 1 : w + 1]
    return mask - eroded


def boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Boundary IoU (Cheng et al. 2021); ``1.0`` when both boundaries are empty."""
    pb = _mask_to_boundary(pred_mask, dilation_ratio) > 0
    gb = _mask_to_boundary(gt_mask, dilation_ratio) > 0
    union = np.count_nonzero(pb | gb)
    return float(np.count_nonzero(pb & gb) / union) if union > 0 else 1.0


class ConfusionMatrix:
    """Streaming confusion matrix (rows = ground truth, columns = prediction).

    Example::

        cm = ConfusionMatrix(num_classes=2)
        for pred, gt in loader:
            cm.update(pred, gt)
        cm.compute()["miou"]
    """

    def __init__(self, num_classes: int = 2, ignore_index: Optional[int] = None) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = ignore_index
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.matrix[:] = 0

    def update(self, pred: np.ndarray, gt: np.ndarray) -> "ConfusionMatrix":
        """Accumulate integer label maps (any shape, same for both)."""
        pred = np.asarray(pred).astype(np.int64).ravel()
        gt = np.asarray(gt).astype(np.int64).ravel()
        if pred.shape != gt.shape:
            raise ValueError(f"Shapes differ: {pred.shape} vs {gt.shape}")
        n = self.num_classes
        valid = (gt >= 0) & (gt < n)
        if self.ignore_index is not None:
            valid &= gt != self.ignore_index
        pred, gt = pred[valid], gt[valid]
        if pred.size and (pred.min() < 0 or pred.max() >= n):
            raise ValueError(f"Predicted labels must lie in [0, {n})")
        self.matrix += np.bincount(n * gt + pred, minlength=n * n).reshape(n, n)
        return self

    def merge(self, other: "ConfusionMatrix") -> "ConfusionMatrix":
        self.matrix += other.matrix
        return self

    __iadd__ = merge

    def compute(self) -> Dict[str, Any]:
        """Per-class arrays (``iou``, ``f1``, ``precision``, ``recall``) and their nan-means."""
        cm = self.matrix.astype(np.float64)
        tp = np.diag(cm)
        gt_sum, pred_sum = cm.sum(1), cm.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (gt_sum + pred_sum - tp)
            precision = tp / pred_sum
            recall = tp / gt_sum
            f1 = 2 * tp / (gt_sum + pred_sum)
            total = cm.sum()
            oa = tp.sum() / total if total > 0 else float("nan")
            freq = gt_sum / total if total > 0 else np.zeros_like(gt_sum)
            fwiou = float(np.nansum(freq[freq > 0] * iou[freq > 0]))

        def _nanmean(a: np.ndarray) -> float:
            return float(np.nanmean(a)) if np.any(~np.isnan(a)) else float("nan")

        return {
            "miou": _nanmean(iou),
            "mf1": _nanmean(f1),
            "mprecision": _nanmean(precision),
            "mrecall": _nanmean(recall),
            "oa": float(oa),
            "fwiou": fwiou,
            "iou": iou,
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }


# ============================================================================ #
# IoU matrices
# ============================================================================ #
def polygon_iou_matrix(
    dts: Sequence[BaseGeometry], gts: Sequence[BaseGeometry], iscrowd: Optional[Sequence[bool]] = None
) -> np.ndarray:
    """Exact polygon IoU ``[D, G]`` (crowd GT: intersection / area(dt), as COCO).

    Candidate pairs are found with an STRtree so the cost scales with overlapping pairs only.
    """
    dts = np.asarray([_repair(g) for g in dts], dtype=object).reshape(-1)
    gts = np.asarray([_repair(g) for g in gts], dtype=object).reshape(-1)
    ious = np.zeros((len(dts), len(gts)), dtype=np.float64)
    if len(dts) == 0 or len(gts) == 0:
        return ious
    a_d, a_g = shapely.area(dts), shapely.area(gts)
    di, gi = STRtree(gts).query(dts, predicate="intersects")
    if len(di) == 0:
        return ious
    try:
        inter = shapely.area(shapely.intersection(dts[di], gts[gi]))
    except shapely.errors.GEOSException:  # pragma: no cover - degenerate inputs
        inter = np.array([_safe_inter_area(dts[i], gts[j]) for i, j in zip(di, gi)])
    union = a_d[di] + a_g[gi] - inter
    if iscrowd is not None:
        crowd = np.asarray(iscrowd, dtype=bool)
        union = np.where(crowd[gi], a_d[di], union)
    with np.errstate(divide="ignore", invalid="ignore"):
        ious[di, gi] = np.where(union > 0, inter / union, 0.0)
    return ious


def _safe_inter_area(a: BaseGeometry, b: BaseGeometry) -> float:  # pragma: no cover
    try:
        return float(a.intersection(b).area)
    except Exception:
        return float(a.buffer(0).intersection(b.buffer(0)).area)


def bbox_iou_matrix(
    dt_boxes: np.ndarray, gt_boxes: np.ndarray, iscrowd: Optional[Sequence[bool]] = None
) -> np.ndarray:
    """Box IoU ``[D, G]`` for ``(minx, miny, maxx, maxy)`` boxes (COCO ``bbIou`` semantics)."""
    d = np.asarray(dt_boxes, dtype=np.float64).reshape(-1, 4)
    g = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)), dtype=np.float64)
    iw = np.minimum(d[:, None, 2], g[None, :, 2]) - np.maximum(d[:, None, 0], g[None, :, 0])
    ih = np.minimum(d[:, None, 3], g[None, :, 3]) - np.maximum(d[:, None, 1], g[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    a_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    a_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = a_d[:, None] + a_g[None, :] - inter
    if iscrowd is not None:
        union = np.where(np.asarray(iscrowd, dtype=bool)[None, :], a_d[:, None], union)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


# ============================================================================ #
# COCO AP / AR
# ============================================================================ #
def _coco_evaluate_image(args: Tuple[Any, ...]) -> List[List[Optional[Tuple[np.ndarray, ...]]]]:
    """COCOeval.computeIoU + evaluateImg for one image, all categories and area ranges.

    Returns ``records[k][a]`` = ``(dt_scores, dt_matched[T, D], dt_ignore[T, D], gt_ignore[G])``
    or ``None`` when the image has neither GT nor detections of category ``k``.
    """
    dts_all, gts_all, cat_ids, iou_type, iou_thrs, area_rngs, max_det, use_cats = args
    out: List[List[Optional[Tuple[np.ndarray, ...]]]] = []
    for cat in cat_ids:
        gts = [g for g in gts_all if not use_cats or g.category_id == cat]
        dts = [d for d in dts_all if not use_cats or d.category_id == cat]
        if not gts and not dts:
            out.append([None] * len(area_rngs))
            continue
        scores = np.asarray([d.score for d in dts], dtype=np.float64)
        order = np.argsort(-scores, kind="mergesort")[:max_det]
        dts = [dts[i] for i in order]
        scores = scores[order]
        crowd = np.asarray([bool(g.iscrowd) for g in gts], dtype=bool)
        g_geoms, d_geoms = _valid_geoms(gts), _valid_geoms(dts)
        g_area = shapely.area(g_geoms) if len(gts) else np.zeros(0)
        if iou_type == "segm":
            d_area = shapely.area(d_geoms) if len(dts) else np.zeros(0)
            ious = polygon_iou_matrix(d_geoms, g_geoms, crowd)
        elif iou_type == "bbox":
            d_box = shapely.bounds(d_geoms).reshape(-1, 4) if len(dts) else np.zeros((0, 4))
            g_box = shapely.bounds(g_geoms).reshape(-1, 4) if len(gts) else np.zeros((0, 4))
            d_area = (d_box[:, 2] - d_box[:, 0]) * (d_box[:, 3] - d_box[:, 1])
            ious = bbox_iou_matrix(d_box, g_box, crowd)
        else:
            raise ValueError(f"iou_type must be 'segm' or 'bbox', got {iou_type!r}")

        T, D, G = len(iou_thrs), len(dts), len(gts)
        thr_min = min(min(iou_thrs), 1 - 1e-10)
        recs: List[Optional[Tuple[np.ndarray, ...]]] = []
        for lo, hi in area_rngs:
            gt_ig = crowd | (g_area < lo) | (g_area > hi)
            gtind = np.argsort(gt_ig, kind="mergesort")
            gt_ig_s, crowd_s = gt_ig[gtind], crowd[gtind]
            ious_s = ious[:, gtind] if G else ious
            gtm = np.full((T, G), -1, dtype=np.int64)
            dtm = np.full((T, D), -1, dtype=np.int64)
            dt_ig = np.zeros((T, D), dtype=bool)
            if D and G:
                cands = [np.nonzero(ious_s[d] >= thr_min)[0].tolist() for d in range(D)]
                for tind, t in enumerate(iou_thrs):
                    for d in range(D):
                        best, m = min(t, 1 - 1e-10), -1
                        for g in cands[d]:
                            if gtm[tind, g] >= 0 and not crowd_s[g]:
                                continue  # already matched and not a crowd region
                            if m > -1 and not gt_ig_s[m] and gt_ig_s[g]:
                                break  # matched a regular gt, only ignored ones left
                            if ious_s[d, g] < best:
                                continue
                            best, m = ious_s[d, g], g
                        if m == -1:
                            continue
                        dt_ig[tind, d] = gt_ig_s[m]
                        dtm[tind, d] = gtind[m]
                        gtm[tind, m] = d
            d_out = (d_area < lo) | (d_area > hi)
            dt_ig = dt_ig | ((dtm < 0) & d_out[None, :])
            recs.append((scores, dtm >= 0, dt_ig, gt_ig_s))
        out.append(recs)
    return out


class CocoEvaluator:
    """Pure-Python re-implementation of ``pycocotools.cocoeval.COCOeval``.

    IoUs are computed on exact polygon geometry (``segm``) or axis-aligned boxes (``bbox``)
    instead of RLE rasters, so ``segm`` numbers can differ marginally from pycocotools.
    GT areas are polygon areas in both modes (as COCO's ``area`` field); detection areas are
    polygon areas (``segm``) or box areas (``bbox``).

    Args:
        iou_type: ``"segm"`` or ``"bbox"``.
        iou_thresholds: defaults to ``0.50:0.05:0.95``.
        rec_thresholds: defaults to 101 points ``0:0.01:1``.
        max_dets: increasing detection limits (default ``(1, 10, 100)``); AP uses the last one.
        area_ranges: four ``(lo, hi)`` pairs (all / small / medium / large) or a mapping with
            those keys. Default COCO ranges (``32²``, ``96²``).
        use_cats: evaluate per ``category_id`` (``False`` = class agnostic).
        cat_ids: categories to evaluate (default: all categories present).
        num_workers: processes for the per-image evaluation (``0`` / ``1`` = serial).
    """

    def __init__(
        self,
        iou_type: str = "segm",
        iou_thresholds: Optional[Sequence[float]] = None,
        rec_thresholds: Optional[Sequence[float]] = None,
        max_dets: Sequence[int] = (1, 10, 100),
        area_ranges: Optional[Union[Sequence[Sequence[float]], Mapping[str, Sequence[float]]]] = None,
        use_cats: bool = True,
        cat_ids: Optional[Sequence[int]] = None,
        num_workers: int = 0,
    ) -> None:
        if iou_type not in ("segm", "bbox"):
            raise ValueError(f"iou_type must be 'segm' or 'bbox', got {iou_type!r}")
        self.iou_type = iou_type
        self.iou_thrs = (
            np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True)
            if iou_thresholds is None
            else np.asarray(iou_thresholds, dtype=np.float64)
        )
        self.rec_thrs = (
            np.linspace(0.0, 1.0, int(np.round((1.0 - 0.0) / 0.01)) + 1, endpoint=True)
            if rec_thresholds is None
            else np.asarray(rec_thresholds, dtype=np.float64)
        )
        self.max_dets = [int(m) for m in max_dets]
        if area_ranges is None:
            area_ranges = COCO_AREA_RANGES
        if isinstance(area_ranges, Mapping):
            area_ranges = [area_ranges[k] for k in COCO_AREA_LABELS]
        if len(area_ranges) != 4:
            raise ValueError("area_ranges needs 4 (lo, hi) pairs: all, small, medium, large")
        self.area_rngs = [(float(a), float(b)) for a, b in area_ranges]
        self.use_cats = bool(use_cats)
        self.cat_ids = None if cat_ids is None else [int(c) for c in cat_ids]
        self.num_workers = int(num_workers or 0)
        self.precision: Optional[np.ndarray] = None
        self.recall: Optional[np.ndarray] = None
        self.scores: Optional[np.ndarray] = None
        self.stats: Dict[str, float] = {}

    # ------------------------------------------------------------------ #
    def evaluate(self, preds_by_image: Any, gts_by_image: Any) -> Dict[str, float]:
        """Run evaluate + accumulate + summarize and return the summary dict."""
        pairs = _pair_images(preds_by_image, gts_by_image)
        images = [(_to_instances(p), _to_instances(g)) for _, p, g in pairs]
        if self.cat_ids is not None:
            cats = list(self.cat_ids)
        elif self.use_cats:
            cats = sorted({i.category_id for d, g in images for i in (*d, *g)})
        else:
            cats = [-1]
        if not cats:
            cats = [1]
        self._cats = cats
        tasks = [
            (d, g, cats, self.iou_type, self.iou_thrs.tolist(), self.area_rngs, self.max_dets[-1], self.use_cats)
            for d, g in images
        ]
        self.eval_imgs = _run(_coco_evaluate_image, tasks, self.num_workers)
        self.accumulate()
        return self.summarize()

    def accumulate(self) -> None:
        """COCOeval.accumulate: precision ``[T, R, K, A, M]`` and recall ``[T, K, A, M]``."""
        T, R, K = len(self.iou_thrs), len(self.rec_thrs), len(self._cats)
        A, M = len(self.area_rngs), len(self.max_dets)
        precision = -np.ones((T, R, K, A, M))
        recall = -np.ones((T, K, A, M))
        scores = -np.ones((T, R, K, A, M))
        for k in range(K):
            for a in range(A):
                E = [img[k][a] for img in self.eval_imgs if img[k][a] is not None]
                if not E:
                    continue
                gt_ig = np.concatenate([e[3] for e in E])
                npig = int(np.count_nonzero(gt_ig == 0))
                if npig == 0:
                    continue
                for m, max_det in enumerate(self.max_dets):
                    dt_scores = np.concatenate([e[0][:max_det] for e in E])
                    inds = np.argsort(-dt_scores, kind="mergesort")
                    dt_scores_sorted = dt_scores[inds]
                    dtm = np.concatenate([e[1][:, :max_det] for e in E], axis=1)[:, inds]
                    dt_ig = np.concatenate([e[2][:, :max_det] for e in E], axis=1)[:, inds]
                    tps = np.logical_and(dtm, ~dt_ig)
                    fps = np.logical_and(~dtm, ~dt_ig)
                    tp_sum = np.cumsum(tps, axis=1).astype(np.float64)
                    fp_sum = np.cumsum(fps, axis=1).astype(np.float64)
                    for t in range(T):
                        tp, fp = tp_sum[t], fp_sum[t]
                        nd = len(tp)
                        rc = tp / npig
                        pr = tp / (fp + tp + _EPS_SPACING)
                        q = np.zeros(R)
                        ss = np.zeros(R)
                        recall[t, k, a, m] = rc[-1] if nd else 0.0
                        if nd:
                            pr = np.maximum.accumulate(pr[::-1])[::-1]  # precision envelope
                            idx = np.searchsorted(rc, self.rec_thrs, side="left")
                            ok = idx < nd
                            q[ok] = pr[idx[ok]]
                            ss[ok] = dt_scores_sorted[idx[ok]]
                        precision[t, :, k, a, m] = q
                        scores[t, :, k, a, m] = ss
        self.precision, self.recall, self.scores = precision, recall, scores

    def _summ(self, ap: bool, iou_thr: Optional[float] = None, area: str = "all", max_det: Optional[int] = None) -> float:
        aind = COCO_AREA_LABELS.index(area)
        mind = self.max_dets.index(self.max_dets[-1] if max_det is None else max_det)
        s = self.precision[..., aind, mind] if ap else self.recall[..., aind, mind]
        if iou_thr is not None:
            t = np.nonzero(np.isclose(self.iou_thrs, iou_thr))[0]
            if len(t) == 0:
                return -1.0
            s = s[t]
        valid = s[s > -1]
        return float(np.mean(valid)) if valid.size else -1.0

    def summarize(self) -> Dict[str, float]:
        """COCOeval.summarize; AR keys are ``AR{maxDet}`` for each ``max_dets`` entry."""
        st: Dict[str, float] = {
            "AP": self._summ(True),
            "AP50": self._summ(True, 0.5),
            "AP75": self._summ(True, 0.75),
            "APs": self._summ(True, area="small"),
            "APm": self._summ(True, area="medium"),
            "APl": self._summ(True, area="large"),
        }
        for md in self.max_dets:
            st[f"AR{md}"] = self._summ(False, max_det=md)
        st["ARs"] = self._summ(False, area="small")
        st["ARm"] = self._summ(False, area="medium")
        st["ARl"] = self._summ(False, area="large")
        self.stats = st
        return st


def coco_ap(
    preds_by_image: Any,
    gts_by_image: Any,
    iou_type: str = "segm",
    max_dets: Sequence[int] = (1, 10, 100),
    area_ranges: Optional[Union[Sequence[Sequence[float]], Mapping[str, Sequence[float]]]] = None,
    iou_thresholds: Optional[Sequence[float]] = None,
    use_cats: bool = True,
    num_workers: int = 0,
) -> Dict[str, float]:
    """COCO AP/AR: ``AP, AP50, AP75, APs, APm, APl, AR{1,10,100}, ARs, ARm, ARl``.

    Undefined entries (e.g. no GT in an area range) are ``-1`` as in pycocotools. Detections
    are ranked by ``score``; GT instances with ``iscrowd`` are ignored (matches are free).
    """
    ev = CocoEvaluator(
        iou_type=iou_type,
        iou_thresholds=iou_thresholds,
        max_dets=max_dets,
        area_ranges=area_ranges,
        use_cats=use_cats,
        num_workers=num_workers,
    )
    return ev.evaluate(preds_by_image, gts_by_image)


# ============================================================================ #
# C-IoU / N-ratio
# ============================================================================ #
def _ciou_counts(
    pred: Sequence[Instance], gt: Sequence[Instance], height: int, width: int, include_holes: bool = False
) -> Dict[str, float]:
    pm, gm = _union_mask(pred, height, width), _union_mask(gt, height, width)
    tp, fp, fn, tn = _binary_counts(pm, gm)
    iou = _binary_scores(tp, fp, fn, tn)["iou"]
    n_pred = sum(count_vertices(i.geometry, include_holes) for i in pred)
    n_gt = sum(count_vertices(i.geometry, include_holes) for i in gt)
    ps = 1.0 - abs(n_pred - n_gt) / (n_pred + n_gt + 1e-9)
    return {"iou": iou, "ciou": iou * ps, "ps": ps, "n_pred": n_pred, "n_gt": n_gt}


def ciou(
    preds: Any,
    gts: Any,
    height: Any = None,
    width: Any = None,
    include_holes: bool = False,
) -> Dict[str, float]:
    """C-IoU (PolyWorld / HiSup).

    Per image: ``IoU(union(pred), union(gt)) * (1 - |N_pred - N_gt| / (N_pred + N_gt))`` where
    ``N`` is the number of polygon vertices (closing duplicate excluded, exteriors only unless
    ``include_holes``). Images without any pred / GT pixel get IoU = 1.

    Returns ``{"ciou": mean C-IoU, "iou": mean IoU, "n_ratio": ΣN_pred / ΣN_gt,
    "vertex_similarity": mean per-image vertex-count term}``. ``height`` / ``width`` may be ints,
    per-image sequences / mappings, or ``None`` (taken from ``meta`` or the geometry extent).
    """
    rows = []
    for idx, (key, p, g) in enumerate(_pair_images(preds, gts)):
        pi, gi = _to_instances(p), _to_instances(g)
        h, w = _resolve_size(_per_image(height, key, idx), _per_image(width, key, idx), [g, p], [*pi, *gi])
        rows.append(_ciou_counts(pi, gi, h, w, include_holes))
    return _aggregate_ciou(rows)


def _aggregate_ciou(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    if not rows:
        nan = float("nan")
        return {"ciou": nan, "iou": nan, "n_ratio": nan, "vertex_similarity": nan}
    n_pred = float(sum(r["n_pred"] for r in rows))
    n_gt = float(sum(r["n_gt"] for r in rows))
    return {
        "ciou": float(np.mean([r["ciou"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
        "n_ratio": n_pred / n_gt if n_gt > 0 else float("nan"),
        "vertex_similarity": float(np.mean([r["ps"] for r in rows])),
    }


def n_ratio(preds: Any, gts: Any, include_holes: bool = False) -> float:
    """Ratio of the total number of predicted to ground-truth polygon vertices."""
    n_pred = n_gt = 0
    for _, p, g in _pair_images(preds, gts):
        n_pred += sum(count_vertices(i.geometry, include_holes) for i in _to_instances(p))
        n_gt += sum(count_vertices(i.geometry, include_holes) for i in _to_instances(g))
    return n_pred / n_gt if n_gt > 0 else float("nan")


# ============================================================================ #
# PoLiS
# ============================================================================ #
def _largest_polygon(geom: BaseGeometry) -> Polygon:
    parts = _polygon_parts(geom)
    return max(parts, key=lambda p: p.area) if parts else Polygon()


def _polis_side(coords: np.ndarray, boundary: BaseGeometry) -> float:
    if len(coords) < 2:
        return 0.0
    d = shapely.distance(shapely.points(coords[:-1]), boundary)
    return float(d.sum() / (2.0 * len(coords)))


def polis_distance(poly_a: BaseGeometry, poly_b: BaseGeometry) -> float:
    """Symmetric PoLiS distance between two polygons' exteriors (spgriffin/polis formulation).

    Each side sums vertex-to-boundary distances and divides by ``2 * len(ring.coords)`` (the
    closing coordinate is counted, as in the reference implementation).
    """
    a, b = _largest_polygon(poly_a), _largest_polygon(poly_b)
    if a.is_empty or b.is_empty:
        return float("nan")
    ca, cb = np.asarray(a.exterior.coords)[:, :2], np.asarray(b.exterior.coords)[:, :2]
    return _polis_side(ca, b.exterior) + _polis_side(cb, a.exterior)


def _polis_image(pred: Sequence[Instance], gt: Sequence[Instance], iou_threshold: float) -> Tuple[float, int]:
    """Sum of PoLiS over GT polygons matched (best bbox IoU > threshold) and the match count."""
    if not pred or not gt:
        return 0.0, 0
    d_box = shapely.bounds(np.asarray([i.geometry for i in pred], dtype=object)).reshape(-1, 4)
    g_box = shapely.bounds(np.asarray([i.geometry for i in gt], dtype=object)).reshape(-1, 4)
    ious = bbox_iou_matrix(d_box, g_box)
    total, n = 0.0, 0
    for gi in range(len(gt)):
        di = int(np.argmax(ious[:, gi]))
        if ious[di, gi] > iou_threshold:
            v = polis_distance(gt[gi].geometry, pred[di].geometry)
            if not math.isnan(v):
                total += v
                n += 1
    return total, n


def polis(preds: Any, gts: Any, iou_threshold: float = 0.5) -> float:
    """Mean PoLiS distance (pixels).

    For every GT polygon the prediction with the highest *bounding-box* IoU is taken; pairs with
    IoU > ``iou_threshold`` contribute. The per-image average is averaged over images having at
    least one match (``nan`` if there is none). Unlike the legacy script, images whose PoLiS is
    exactly 0 are kept (perfect predictions are not dropped).
    """
    vals = []
    for _, p, g in _pair_images(preds, gts):
        s, n = _polis_image(_to_instances(p), _to_instances(g), iou_threshold)
        if n:
            vals.append(s / n)
    return float(np.mean(vals)) if vals else float("nan")


# ============================================================================ #
# Max tangent angle error (MTA)
# ============================================================================ #
def _fix_polygons(geoms: Sequence[BaseGeometry], buffer: float = 0.0) -> List[Polygon]:
    """Union overlapping polygons and repair them (frame-field-learning ``fix_polygons``)."""
    if not geoms:
        return []
    geoms = [g if g.is_valid else g.buffer(0) for g in geoms]
    merged = shapely.unary_union(geoms).buffer(buffer)
    return [p for p in make_valid_polygons(merged) if p.area > 0]


def _sample_ring(coords: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a closed ring so each edge gets ``max(1, round(len / spacing))`` sub-edges."""
    coords = np.asarray(coords, dtype=np.float64)[:, :2]
    if len(coords) < 2:
        return coords
    seg = coords[1:] - coords[:-1]
    lengths = np.linalg.norm(seg, axis=1)
    k = np.maximum(1, np.rint(lengths / spacing).astype(np.int64))
    seg_idx = np.repeat(np.arange(len(seg)), k)
    j = np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k) + 1
    t = (j / k[seg_idx])[:, None]
    pts = coords[seg_idx] + t * seg[seg_idx]
    last = j == k[seg_idx]
    pts[last] = coords[seg_idx[last] + 1]
    return np.concatenate([coords[:1], pts], axis=0)


def _contour_max_angle(
    pred_poly: Polygon,
    gt_contours: np.ndarray,
    tree: STRtree,
    sampling_spacing: float,
    max_stretch: float,
) -> Optional[float]:
    """Max tangent angle (radians) between a sampled pred contour and its projection on GT."""
    measures = []
    for ring in [pred_poly.exterior, *pred_poly.interiors]:
        coords = _sample_ring(np.asarray(ring.coords), sampling_spacing)
        pts = shapely.points(coords)
        in_idx, tree_idx = tree.query_nearest(pts, all_matches=False)
        proj = np.empty_like(coords)
        lines = shapely.shortest_line(pts[in_idx], gt_contours[tree_idx])
        proj[in_idx] = shapely.get_coordinates(lines)[1::2]
        edges = coords[1:] - coords[:-1]
        proj_edges = proj[1:] - proj[:-1]
        en = np.linalg.norm(edges, axis=1)
        pn = np.linalg.norm(proj_edges, axis=1)
        ok = en * pn > 0
        edges, proj_edges, en, pn = edges[ok], proj_edges[ok], en[ok], pn[ok]
        stretch = en / pn
        ok = (1.0 / max_stretch < stretch) & (stretch < max_stretch)
        if not np.any(ok):
            continue  # invalid projection for the whole contour
        edges, proj_edges, en, pn = edges[ok], proj_edges[ok], en[ok], pn[ok]
        cos = np.abs(np.sum(edges * proj_edges, axis=1) / (en * pn))
        measures.append(float(cos.min()))
    if not measures:
        return None
    return float(np.arccos(np.clip(min(measures), 0.0, 1.0)))


def _mta_image(
    pred: Sequence[Instance],
    gt: Sequence[Instance],
    sampling_spacing: float = 2.0,
    min_precision: float = 0.5,
    max_stretch: float = 2.0,
    use_cats: bool = True,
) -> List[float]:
    """Max tangent angles (radians) of every eligible prediction of one image."""
    out: List[float] = []
    cats = sorted({i.category_id for i in (*pred, *gt)}) if use_cats else [None]
    for cat in cats:
        dt = [i.geometry for i in pred if cat is None or i.category_id == cat]
        gtg = [i.geometry for i in gt if cat is None or i.category_id == cat]
        if not dt or not gtg:
            continue
        gt_polys = _fix_polygons(gtg, buffer=0.0001)
        dt_polys = _fix_polygons(dt)
        if not gt_polys or not dt_polys:
            continue
        gt_tree = STRtree(gt_polys)
        contours = np.asarray(
            [LineString(r.coords) for p in gt_polys for r in (p.exterior, *p.interiors)], dtype=object
        )
        tree = STRtree(contours)
        for dp in dt_polys:
            # Only intersect local GT polygons, but project onto all contours below.
            hits = gt_tree.query(dp, predicate="intersects")
            if not hits.size or dp.area <= 0:
                continue
            gt_union = shapely.unary_union([gt_polys[i] for i in hits])
            if not (min_precision < dp.intersection(gt_union).area / dp.area):
                continue
            v = _contour_max_angle(dp, contours, tree, sampling_spacing, max_stretch)
            if v is not None:
                out.append(v)
    return out


def max_tangent_angle_error(
    preds: Any,
    gts: Any,
    sampling_spacing: float = 2.0,
    min_precision: float = 0.5,
    max_stretch: float = 2.0,
    use_cats: bool = True,
) -> float:
    """Mean max-tangent-angle error (MTA, degrees), Girard et al. protocol.

    Per image (and category) GT and predicted polygons are unioned / repaired; predictions whose
    precision w.r.t. the GT union exceeds ``min_precision`` have their contours resampled every
    ``sampling_spacing`` px and projected onto the nearest GT contour. Edges stretched by more than
    ``max_stretch`` are discarded and the largest tangent angle per polygon is recorded. Returns
    ``nan`` if no prediction qualifies.
    """
    vals: List[float] = []
    for _, p, g in _pair_images(preds, gts):
        vals.extend(
            _mta_image(_to_instances(p), _to_instances(g), sampling_spacing, min_precision, max_stretch, use_cats)
        )
    return float(np.degrees(np.mean(vals))) if vals else float("nan")


# ============================================================================ #
# Junction (vertex) metrics
# ============================================================================ #
def _junction_counts(dts: np.ndarray, gts: np.ndarray, threshold: float, method: str = "greedy") -> Tuple[int, int, int]:
    """``(tp, fp, n_gt)`` of predicted vertices ``dts`` vs GT vertices ``gts``."""
    from scipy.spatial import cKDTree

    D, G = len(dts), len(gts)
    if D == 0 or G == 0:
        return 0, D, G
    tree = cKDTree(gts)
    if method == "greedy":
        # PolyWorld protocol: each prediction (in order) looks at its *nearest* GT vertex only and
        # is a TP iff that vertex is within the threshold and not already taken.
        dist, idx = tree.query(dts, k=1)
        tp = int(len(np.unique(idx[dist <= threshold])))
    elif method == "hungarian":
        from scipy.optimize import linear_sum_assignment

        pairs = tree.sparse_distance_matrix(cKDTree(dts), threshold, output_type="ndarray")
        if len(pairs) == 0:
            return 0, D, G
        gi, di, dd = pairs["i"], pairs["j"], pairs["v"]
        rows, r_inv = np.unique(di, return_inverse=True)
        cols, c_inv = np.unique(gi, return_inverse=True)
        big = threshold * (min(len(rows), len(cols)) + 1) + 1.0
        cost = np.full((len(rows), len(cols)), big)
        cost[r_inv, c_inv] = dd
        r, c = linear_sum_assignment(cost)
        tp = int(np.count_nonzero(cost[r, c] <= threshold))
    else:
        raise ValueError(f"method must be 'greedy' or 'hungarian', got {method!r}")
    return tp, D - tp, G


def _as_vertex_images(x: Any) -> Tuple[Dict[Any, Any], Optional[bool]]:
    if isinstance(x, np.ndarray) and x.ndim == 2:
        return {0: x}, True
    if isinstance(x, (list, tuple)) and x and all(isinstance(v, np.ndarray) for v in x):
        return {i: v for i, v in enumerate(x)}, False
    return _as_image_dict(x)


def _vertices(item: Any) -> np.ndarray:
    if isinstance(item, np.ndarray) and (item.ndim == 2 or item.size == 0):
        return np.asarray(item, dtype=np.float64).reshape(-1, 2)
    return polygon_vertices(item)


def _junction_scores(tp: float, fp: float, n_gt: float) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp > 0 else (1.0 if n_gt == 0 else 0.0)
    r = tp / n_gt if n_gt > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return float(p), float(r), float(f1)


def junction_metrics(
    pred_vertices: Any,
    gt_vertices: Any,
    thresholds: Union[float, Sequence[float]] = (5.0,),
    method: str = "greedy",
) -> Dict[str, float]:
    """Vertex (junction) precision / recall / F1, accumulated over images.

    Inputs are ``(N, 2)`` vertex arrays, polygons / ``VectorCollection`` (exterior vertices are
    extracted) or per-image sequences / mappings thereof. ``method="greedy"`` reproduces the
    PolyWorld script; ``"hungarian"`` uses an optimal one-to-one assignment within the threshold.
    Keys: ``junction_{precision,recall,f1}`` (suffixed ``@{thr}`` when several thresholds).
    """
    thrs = [float(thresholds)] if np.isscalar(thresholds) else [float(t) for t in thresholds]
    pd, pk = _as_vertex_images(pred_vertices)
    gd, gk = _as_vertex_images(gt_vertices)
    if pk is None and gk is False:
        pd = {k: np.zeros((0, 2)) for k in gd}
    elif gk is None and pk is False:
        gd = {k: np.zeros((0, 2)) for k in pd}
    elif len(pd) != len(gd) and not (isinstance(pred_vertices, Mapping) or isinstance(gt_vertices, Mapping)):
        raise ValueError("Number of prediction and ground-truth images differ")
    keys = list(gd) + [k for k in pd if k not in gd]
    images = [(_vertices(pd.get(k)) if pd.get(k) is not None else np.zeros((0, 2)),
               _vertices(gd.get(k)) if gd.get(k) is not None else np.zeros((0, 2))) for k in keys]
    counts = {t: np.zeros(3) for t in thrs}
    for dv, gv in images:
        for t in thrs:
            counts[t] += _junction_counts(dv, gv, t, method)
    return _junction_output(counts)


def _junction_output(counts: Mapping[float, np.ndarray]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    multi = len(counts) > 1
    for t, (tp, fp, ng) in counts.items():
        p, r, f1 = _junction_scores(tp, fp, ng)
        sfx = f"@{t:g}" if multi else ""
        out[f"junction_precision{sfx}"] = p
        out[f"junction_recall{sfx}"] = r
        out[f"junction_f1{sfx}"] = f1
    return out


# ============================================================================ #
# Stateful accumulator
# ============================================================================ #
_PIXEL_KEYS = {"iou", "f1", "precision", "recall", "accuracy"}
_ALL_METRICS = _PIXEL_KEYS | {"biou", "ap", "ap_bbox", "ciou", "polis", "mta", "junction"}


def _image_task(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """All non-AP per-image statistics for :class:`PolygonMetrics`."""
    pred, gt, h, w, want, cfg = args
    res: Dict[str, Any] = {}
    if want & (_PIXEL_KEYS | {"biou", "ciou"}):
        pm, gm = _union_mask(pred, h, w), _union_mask(gt, h, w)
        counts = _binary_counts(pm, gm)
        res["counts"] = np.asarray(counts, dtype=np.float64)
        res["pixel"] = _binary_scores(*counts)
        if "biou" in want:
            res["biou"] = boundary_iou(pm, gm, cfg["boundary_dilation_ratio"])
        if "ciou" in want:
            n_pred = sum(count_vertices(i.geometry, cfg["include_holes"]) for i in pred)
            n_gt = sum(count_vertices(i.geometry, cfg["include_holes"]) for i in gt)
            ps = 1.0 - abs(n_pred - n_gt) / (n_pred + n_gt + 1e-9)
            iou = res["pixel"]["iou"]
            res["ciou"] = {"iou": iou, "ciou": iou * ps, "ps": ps, "n_pred": n_pred, "n_gt": n_gt}
    if "polis" in want:
        res["polis"] = _polis_image(pred, gt, cfg["polis_iou_threshold"])
    if "mta" in want:
        res["mta"] = _mta_image(
            pred, gt, cfg["mta_sampling_spacing"], cfg["mta_min_precision"], cfg["mta_max_stretch"], cfg["use_cats"]
        )
    if "junction" in want:
        dv = polygon_vertices(list(pred))
        gv = polygon_vertices(list(gt))
        res["junction"] = {t: np.asarray(_junction_counts(dv, gv, t, cfg["junction_method"]), dtype=np.float64)
                           for t in cfg["junction_thresholds"]}
    return res


@METRICS.register("polygon")
class PolygonMetrics:
    """Accumulate per-image polygon predictions and compute the full polygon metric suite.

    Example::

        metric = PolygonMetrics()
        for pred, gt in zip(preds, gts):          # VectorCollections in pixel space
            metric.update(pred, gt, height=512, width=512)
        metric.compute()   # {"iou": ..., "AP": ..., "ciou": ..., "polis": ..., "mta": ...}

    ``compute`` metric names: ``iou`` / ``f1`` / ``precision`` / ``recall`` / ``accuracy`` (raster,
    mean over images plus ``*_global`` from pooled pixels), ``biou`` (boundary IoU), ``ap``
    (COCO ``segm``), ``ap_bbox`` (COCO ``bbox``, keys prefixed ``bbox_``), ``ciou``
    (``ciou``, ``n_ratio``, ``vertex_similarity``), ``polis``, ``mta`` (degrees) and ``junction``.
    Undefined values are ``nan`` (``-1`` for undefined COCO entries).
    """

    DEFAULT_METRICS = ("iou", "f1", "ap", "ciou", "polis", "mta", "junction")

    def __init__(
        self,
        metrics: Sequence[str] = DEFAULT_METRICS,
        max_dets: Sequence[int] = (1, 10, 100),
        area_ranges: Optional[Union[Sequence[Sequence[float]], Mapping[str, Sequence[float]]]] = None,
        iou_thresholds: Optional[Sequence[float]] = None,
        use_cats: bool = True,
        polis_iou_threshold: float = 0.5,
        mta_sampling_spacing: float = 2.0,
        mta_min_precision: float = 0.5,
        mta_max_stretch: float = 2.0,
        junction_thresholds: Union[float, Sequence[float]] = (5.0,),
        junction_method: str = "greedy",
        boundary_dilation_ratio: float = 0.02,
        include_holes: bool = False,
        num_workers: int = 0,
    ) -> None:
        self.metrics = tuple(metrics)
        self.max_dets = tuple(max_dets)
        self.area_ranges = area_ranges
        self.iou_thresholds = iou_thresholds
        self.use_cats = use_cats
        self.num_workers = int(num_workers or 0)
        jt = [float(junction_thresholds)] if np.isscalar(junction_thresholds) else [float(t) for t in junction_thresholds]
        self.cfg = {
            "polis_iou_threshold": float(polis_iou_threshold),
            "mta_sampling_spacing": float(mta_sampling_spacing),
            "mta_min_precision": float(mta_min_precision),
            "mta_max_stretch": float(mta_max_stretch),
            "junction_thresholds": jt,
            "junction_method": junction_method,
            "boundary_dilation_ratio": float(boundary_dilation_ratio),
            "include_holes": bool(include_holes),
            "use_cats": bool(use_cats),
        }
        self.reset()

    def reset(self) -> None:
        self._images: Dict[Any, Tuple[List[Instance], List[Instance], int, int]] = {}

    def __len__(self) -> int:
        return len(self._images)

    def update(
        self,
        pred: Any,
        gt: Any,
        image_id: Any = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> None:
        """Add one image (pixel-space prediction and ground truth).

        Lists of ``VectorCollection`` are accepted as a batch (``image_id`` / ``height`` /
        ``width`` may then be sequences). Image size defaults to ``meta`` or the geometry extent.
        """
        if _single_kind(pred) is False or _single_kind(gt) is False:
            for idx, (key, p, g) in enumerate(_pair_images(pred, gt)):
                iid = _per_image(image_id, key, idx) if isinstance(image_id, (list, tuple, Mapping)) else None
                self.update(p, g, iid, _per_image(height, key, idx), _per_image(width, key, idx))
            return
        pi, gi = _to_instances(pred), _to_instances(gt)
        h, w = _resolve_size(height, width, [gt, pred], [*pi, *gi])
        if image_id is None:
            image_id = len(self._images)
            while image_id in self._images:
                image_id += 1
        if image_id in self._images:
            raise ValueError(f"image_id {image_id!r} was already added")
        self._images[image_id] = (pi, gi, h, w)

    # ------------------------------------------------------------------ #
    def compute(self, metrics: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Compute the requested metrics over all images added so far (flat ``dict`` of floats)."""
        want = set(self.metrics if metrics is None else metrics)
        unknown = want - _ALL_METRICS
        if unknown:
            raise ValueError(f"Unknown polygon metrics {sorted(unknown)}; choose from {sorted(_ALL_METRICS)}")
        out: Dict[str, float] = {}
        images = list(self._images.values())
        nan = float("nan")

        if want & (_ALL_METRICS - {"ap", "ap_bbox"}):
            tasks = [(p, g, h, w, want, self.cfg) for p, g, h, w in images]
            res = _run(_image_task, tasks, self.num_workers)

            if want & _PIXEL_KEYS or "ciou" in want:
                if res:
                    counts = np.sum([r["counts"] for r in res], axis=0)
                    glob = _binary_scores(*counts)
                    means = {k: float(np.mean([r["pixel"][k] for r in res])) for k in res[0]["pixel"]}
                else:
                    glob = {k: nan for k in ("iou", "f1", "precision", "recall", "accuracy")}
                    means = dict(glob)
                if want & {"iou", "ciou"}:
                    out["iou"], out["iou_global"] = means["iou"], glob["iou"]
                if "f1" in want:
                    out["f1"], out["f1_global"] = means["f1"], glob["f1"]
                for k in ("precision", "recall", "accuracy"):
                    if want & _PIXEL_KEYS:
                        out[f"pixel_{k}"] = means[k]
            if "biou" in want:
                out["biou"] = float(np.mean([r["biou"] for r in res])) if res else nan
            if "ciou" in want:
                agg = _aggregate_ciou([r["ciou"] for r in res])
                out["ciou"], out["n_ratio"], out["vertex_similarity"] = agg["ciou"], agg["n_ratio"], agg["vertex_similarity"]
            if "polis" in want:
                vals = [s / n for s, n in (r["polis"] for r in res) if n]
                out["polis"] = float(np.mean(vals)) if vals else nan
            if "mta" in want:
                vals = [v for r in res for v in r["mta"]]
                out["mta"] = float(np.degrees(np.mean(vals))) if vals else nan
            if "junction" in want:
                counts_j = {t: np.zeros(3) for t in self.cfg["junction_thresholds"]}
                for r in res:
                    for t, c in r["junction"].items():
                        counts_j[t] += c
                out.update(_junction_output(counts_j))

        for name, iou_type, prefix in (("ap", "segm", ""), ("ap_bbox", "bbox", "bbox_")):
            if name in want:
                ev = CocoEvaluator(
                    iou_type=iou_type,
                    iou_thresholds=self.iou_thresholds,
                    max_dets=self.max_dets,
                    area_ranges=self.area_ranges,
                    use_cats=self.use_cats,
                    num_workers=self.num_workers,
                )
                keys = list(self._images)
                stats = ev.evaluate(
                    {k: self._images[k][0] for k in keys}, {k: self._images[k][1] for k in keys}
                )
                out.update({f"{prefix}{k}": float(v) for k, v in stats.items()})
        return out


__all__ = [
    "Instance",
    "count_vertices",
    "polygon_vertices",
    "mask_metrics",
    "pixel_metrics",
    "boundary_iou",
    "ConfusionMatrix",
    "polygon_iou_matrix",
    "bbox_iou_matrix",
    "CocoEvaluator",
    "coco_ap",
    "ciou",
    "n_ratio",
    "polis_distance",
    "polis",
    "max_tangent_angle_error",
    "junction_metrics",
    "PolygonMetrics",
]
