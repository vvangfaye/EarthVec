"""HoliTracer geometry utilities.

* **MCR** (mask contour reconstruction): per-component OpenCV contour tracing with holes, as in
  the original ``mask_to_coco`` / ``geo_demo`` scripts.
* Contour resampling (``interpolate_polygon_by_distance``), point-sequence windowing
  (``group_points``) and restoration (``restore_group_points``) used by the tracer at
  inference time (ported from ``earthvec/vector/engine/utils.py``).
* Training-sample construction (``match_polygon_points`` + ``make_training_windows``) ported
  from ``tools/dataset/make_vector_h5.py``.

All coordinates handled here are pixel coordinates in the EarthVec *corner* convention
(pixel centres at ``+0.5``) unless stated otherwise. The original code worked with pixel
*index* coordinates; :data:`LEGACY_OFFSET` converts between the two.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from earthvec.postprocess.polygonize import make_valid_polygons

#: offset between EarthVec corner coordinates and the legacy pixel-index coordinates
LEGACY_OFFSET = 0.5

_APPROX = {
    "none": cv2.CHAIN_APPROX_NONE,
    "simple": cv2.CHAIN_APPROX_SIMPLE,
    "tc89_l1": cv2.CHAIN_APPROX_TC89_L1,
    "tc89_kcos": cv2.CHAIN_APPROX_TC89_KCOS,
}


# ============================================================================ #
# Mask contour reconstruction (MCR)
# ============================================================================ #
def _largest(geom) -> Optional[Polygon]:
    parts = make_valid_polygons(geom)
    return max(parts, key=lambda p: p.area) if parts else None


def _component_polygon(
    comp: np.ndarray, x0: int, y0: int, height: int, width: int, approx: int, offset: float
) -> Optional[Polygon]:
    """Polygon (with holes) of one binary component cropped at ``(x0, y0)``."""
    padded = np.pad(comp.astype(np.uint8), 1)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_TREE, approx)
    if hierarchy is None or not contours:
        return None
    hierarchy = hierarchy[0]
    tops = [i for i in range(len(contours)) if hierarchy[i][3] == -1]
    if not tops:
        return None
    top = max(tops, key=lambda i: abs(cv2.contourArea(contours[i])) + len(contours[i]))

    def ring(idx: int) -> np.ndarray:
        c = contours[idx].reshape(-1, 2).astype(np.float64) - 1.0
        c[:, 0] = np.clip(c[:, 0] + x0, 0, width - 1)
        c[:, 1] = np.clip(c[:, 1] + y0, 0, height - 1)
        return c + offset

    shell = ring(top)
    if len(shell) < 3:
        return None
    holes = []
    child = hierarchy[top][2]
    while child != -1:
        h = ring(child)
        if len(h) >= 3:
            holes.append(h)
        child = hierarchy[child][0]
    try:
        poly = Polygon(shell, holes)
    except Exception:  # pragma: no cover - degenerate rings
        return None
    if not poly.is_valid:
        poly = _largest(poly)
    if poly is None or poly.is_empty:
        return None
    return poly


def mask_contour_reconstruction(
    mask: np.ndarray,
    prob: Optional[np.ndarray] = None,
    min_area: float = 0.0,
    approx: str = "tc89_kcos",
    connectivity: int = 8,
    offset: float = LEGACY_OFFSET,
) -> List[Tuple[Polygon, float]]:
    """Mask -> list of ``(Polygon, score)`` (one polygon per connected component).

    Mirrors the original HoliTracer conversion (``skimage.label`` components, padded
    ``cv2.findContours(RETR_TREE, CHAIN_APPROX_TC89_KCOS)``, holes from child contours, clipping
    to the image). ``offset=0.5`` converts contour pixel indices into EarthVec corner
    coordinates. ``score`` is the mean of ``prob`` inside the component (1.0 if ``prob`` is None).
    """
    m = np.asarray(mask)
    m = (m > 0).astype(np.uint8) if m.dtype != bool else m.astype(np.uint8)
    h, w = m.shape
    if m.sum() == 0:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=connectivity)
    method = _APPROX[approx]
    out: List[Tuple[Polygon, float]] = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area <= 0:
            continue
        comp = labels[y : y + bh, x : x + bw] == k
        poly = _component_polygon(comp, int(x), int(y), h, w, method, offset)
        if poly is None or poly.area < min_area:
            continue
        score = float(prob[y : y + bh, x : x + bw][comp].mean()) if prob is not None else 1.0
        out.append((poly, score))
    return out


# ============================================================================ #
# Contour resampling / windowing / restoration
# ============================================================================ #
def interpolate_ring(coords: np.ndarray, d: float) -> np.ndarray:
    """Insert points so consecutive points of the closed ring are at most ``d`` apart.

    ``coords``: ``(N, 2)`` ring *without* the closing duplicate (a closing duplicate is
    tolerated). Returns ``(M, 2)`` without the closing duplicate. Vectorised version of the
    original per-segment loop (identical output).
    """
    pts = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) == 0:
        return pts
    p1 = pts
    p2 = np.roll(pts, -1, axis=0)
    seg = np.linalg.norm(p2 - p1, axis=1)
    extra = np.where(seg > d, np.ceil(seg / d) - 1, 0).astype(np.int64)
    counts = extra + 1
    idx = np.repeat(np.arange(len(pts)), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    j = np.arange(counts.sum()) - starts
    t = (j / counts[idx])[:, None]
    return p1[idx] + t * (p2 - p1)[idx]


def interpolate_polygon_by_distance(poly: Polygon, d: float) -> Optional[Polygon]:
    """Resample exterior and holes with spacing <= ``d``; returns a clockwise-oriented polygon.

    Equivalent to the original ``interpolate_polygon_by_distance`` (invalid results are repaired
    with ``buffer(0)``; for multipolygon results the largest part is kept).
    """
    ext = interpolate_ring(np.asarray(poly.exterior.coords), d)
    if len(ext) < 3:
        return None
    holes = [interpolate_ring(np.asarray(r.coords), d) for r in poly.interiors]
    holes = [h for h in holes if len(h) >= 3]
    out = Polygon(ext, holes)
    if not out.is_valid:
        out = out.buffer(0)
    if isinstance(out, MultiPolygon):
        out = max(out.geoms, key=lambda p: p.area) if not out.is_empty else None
    if out is None or out.is_empty or not isinstance(out, Polygon):
        return None
    return orient(out, sign=-1.0)


def polygon_rings(poly: Polygon) -> List[np.ndarray]:
    """``[exterior, *holes]`` as ``(N, 2)`` arrays without the closing duplicate."""
    rings = [np.asarray(poly.exterior.coords)[:-1]]
    rings.extend(np.asarray(r.coords)[:-1] for r in poly.interiors)
    return rings


def prepare_tracing_rings(
    poly: Polygon, simplify_tolerance: float = 5.0, d: float = 25.0
) -> List[np.ndarray]:
    """DP simplification + distance resampling of one polygon (original inference pre-processing)."""
    simple = poly.simplify(simplify_tolerance, preserve_topology=True) if simplify_tolerance > 0 else poly
    if simple is None or simple.is_empty:
        return []
    if isinstance(simple, MultiPolygon):
        simple = max(simple.geoms, key=lambda p: p.area)
    resampled = interpolate_polygon_by_distance(simple, d)
    if resampled is None:
        return []
    return polygon_rings(resampled)


def group_points(points: np.ndarray, group_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split a point sequence into windows of ``group_size`` with 50 % overlap.

    Returns ``(groups float32[G, group_size, 2], valid_counts int64[G])``; the last window is
    zero padded. Same semantics as the original ``group_points_func``.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    n = len(pts)
    step = max(group_size // 2, 1)
    groups: List[np.ndarray] = []
    counts: List[int] = []
    for start in range(0, n, step):
        end = start + group_size
        g = pts[start:end]
        if end > n:
            pad = np.zeros((group_size - len(g), 2), dtype=np.float32)
            groups.append(np.vstack([g, pad]))
            counts.append(len(g))
            break
        groups.append(g)
        counts.append(len(g))
    if not groups:
        return np.zeros((0, group_size, 2), np.float32), np.zeros((0,), np.int64)
    return np.stack(groups).astype(np.float32), np.asarray(counts, dtype=np.int64)


def restore_group_points(
    groups: Sequence[np.ndarray], corner_groups: Sequence[np.ndarray], group_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge refined windows (already cut to their valid counts) back into one sequence.

    Overlapping halves are averaged (points and corner probabilities), as in the original.
    """
    step = max(group_size // 2, 1)
    pts: Optional[np.ndarray] = None
    cor: Optional[np.ndarray] = None
    for g, c in zip(groups, corner_groups):
        g = np.asarray(g, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        if pts is None:
            pts, cor = g, c
            continue
        k = min(step, len(g), len(pts))
        pts = np.vstack([pts[: len(pts) - k], (pts[len(pts) - k :] + g[:k]) / 2.0, g[k:]])
        cor = np.concatenate([cor[: len(cor) - k], (cor[len(cor) - k :] + c[:k]) / 2.0, c[k:]])
    if pts is None:
        return np.zeros((0, 2)), np.zeros((0,))
    return pts, cor


def ring_angles(points: np.ndarray) -> np.ndarray:
    """Interior angle (radians, ``[0, pi]``) at every vertex of a closed ring (vectorised)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return np.zeros(len(p))
    v1 = np.roll(p, 1, axis=0) - p
    v2 = np.roll(p, -1, axis=0) - p
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def window_crop_box(
    points: np.ndarray, height: int, width: int, margin: int = 50
) -> Tuple[int, int, int, int]:
    """Integer crop box ``(x0, y0, x1, y1)`` around window points (legacy index coordinates)."""
    x0 = max(int(np.min(points[:, 0])) - margin, 0)
    x1 = min(int(np.max(points[:, 0])) + margin, width)
    y0 = max(int(np.min(points[:, 1])) - margin, 0)
    y1 = min(int(np.max(points[:, 1])) + margin, height)
    x0 = min(x0, max(width - 1, 0))
    y0 = min(y0, max(height - 1, 0))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


# ============================================================================ #
# Training sample construction (port of tools/dataset/make_vector_h5.py)
# ============================================================================ #
def polygon_iou(a: Polygon, b: Polygon) -> float:
    if not a.is_valid or not b.is_valid:
        return 0.0
    union = a.union(b).area
    return float(a.intersection(b).area / union) if union > 0 else 0.0


def match_polygons(pred: Sequence[Polygon], gt: Sequence[Polygon], iou_threshold: float = 0.8) -> Dict[int, int]:
    """Greedy one-to-one IoU matching ``{pred_idx: gt_idx}``."""
    matches: Dict[int, int] = {}
    used = set()
    for i, p in enumerate(pred):
        best, best_j = 0.0, -1
        for j, g in enumerate(gt):
            if j in used or not p.intersects(g):
                continue
            iou = polygon_iou(p, g)
            if iou > best:
                best, best_j = iou, j
        if best_j >= 0 and best >= iou_threshold:
            matches[i] = best_j
            used.add(best_j)
    return matches


def match_polygon_points(
    pred_poly: Polygon, gt_poly: Polygon, d: float
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Order-preserving point matching between a predicted contour and its GT polygon.

    The predicted exterior is resampled with spacing ``d`` and rotated to start at the point
    closest to the first GT vertex; GT vertices are matched greedily along the sequence and GT
    points are interpolated in between so that both sequences have equal length.

    Returns ``(pred_points (N, 2), gt_points (N, 2), is_vertex bool[N])`` or ``None``.
    """
    pred_poly = orient(pred_poly, sign=-1.0)
    gt_poly = orient(gt_poly, sign=-1.0)
    interp = interpolate_polygon_by_distance(Polygon(pred_poly.exterior), d)
    if interp is None:
        return None
    pred = np.asarray(interp.exterior.coords)[:-1]
    gt = np.asarray(gt_poly.exterior.coords)[:-1]
    n, m = len(pred), len(gt)
    if n == 0 or m == 0 or n < m:
        return None

    start = int(np.argmin(np.linalg.norm(pred - gt[0], axis=1)))
    pred = np.roll(pred, -start, axis=0)

    mp = [0]
    mg = [0]
    cur = 0
    for gi in range(1, m):
        if cur + 1 >= n:
            break
        cand = pred[cur + 1 :]
        cur = cur + 1 + int(np.argmin(np.linalg.norm(cand - gt[gi], axis=1)))
        mp.append(cur)
        mg.append(gi)
        if cur == n - 1:
            break
    if len(mp) < 2:
        return None
    mp.append(0)
    mg.append(0)

    gt_list = [tuple(p) for p in gt]
    out_pts: List[Tuple[float, float]] = []
    out_v: List[bool] = []
    for i in range(len(mp) - 1):
        out_pts.append(gt_list[mg[i]])
        out_v.append(True)
        remaining = mp[i + 1] - mp[i] - 1
        if remaining < 0:
            remaining += n
        if remaining <= 0:
            continue
        s, e = mg[i], mg[i + 1]
        segment = gt_list[s : e + 1] if e > s else gt_list[s:] + gt_list[: e + 1]
        line = LineString(segment)
        step = line.length / (remaining + 1)
        for j in range(1, remaining + 1):
            q = line.interpolate(j * step)
            out_pts.append((q.x, q.y))
            out_v.append(False)
    if len(out_pts) != n:
        return None
    return pred, np.asarray(out_pts, dtype=np.float64), np.asarray(out_v, dtype=bool)


def make_training_windows(
    pred: np.ndarray,
    gt: np.ndarray,
    is_vertex: np.ndarray,
    height: int,
    width: int,
    num_points: int = 32,
    step: int = 4,
    d: float = 25.0,
    margin: int = 50,
    offset: float = LEGACY_OFFSET,
) -> List[Dict[str, np.ndarray]]:
    """Slide windows of ``num_points`` (stride ``step``) over a matched sequence.

    Windows whose mean pred-GT distance exceeds ``d`` or whose GT leaves the crop box are
    dropped (as in the original H5 builder). Each window dict holds ``pred``/``gt`` ``(L, 2)``
    (input coordinates, zero padded), ``corner``/``valid`` ``(L,)`` and ``box`` ``(4,)``
    (integer crop box in pixel-index space, i.e. ``image[y0:y1, x0:x1]``).
    """
    n = len(pred)
    L = num_points
    out: List[Dict[str, np.ndarray]] = []
    for start in range(0, n, max(step, 1)):
        end = start + L
        if end > n and n < L:
            if start != 0:
                continue
            s, nv = 0, n
        elif end > n:
            s, nv = n - L, L
        else:
            s, nv = start, L
        p = pred[s : s + nv]
        g = gt[s : s + nv]
        c = is_vertex[s : s + nv]
        # legacy mean distance includes the zero padding entries (distance 0)
        if np.linalg.norm(p - g, axis=1).sum() / L > d:
            continue
        x0, y0, x1, y1 = window_crop_box(p - offset, height, width, margin)
        gi = g - offset
        if gi[:, 0].min() < x0 or gi[:, 0].max() > x1 or gi[:, 1].min() < y0 or gi[:, 1].max() > y1:
            continue
        pp = np.zeros((L, 2), np.float32)
        gg = np.zeros((L, 2), np.float32)
        cc = np.zeros((L,), np.float32)
        vv = np.zeros((L,), np.float32)
        pp[:nv], gg[:nv], cc[:nv], vv[:nv] = p, g, c, 1.0
        out.append({"pred": pp, "gt": gg, "corner": cc, "valid": vv, "box": np.array([x0, y0, x1, y1], np.float32)})
    return out


def perturb_polygon_mask(
    poly: Polygon,
    height: int,
    width: int,
    rng: np.random.Generator,
    max_morph: int = 2,
    max_shift: float = 1.5,
) -> Optional[Polygon]:
    """Simulate a segmentation-derived contour: rasterise ``poly`` locally, apply a random
    shift + dilation/erosion and reconstruct its contour with MCR."""
    from earthvec.postprocess.polygonize import rasterize_polygons

    minx, miny, maxx, maxy = poly.bounds
    pad = max_morph + int(math.ceil(max_shift)) + 2
    x0 = max(int(math.floor(minx)) - pad, 0)
    y0 = max(int(math.floor(miny)) - pad, 0)
    x1 = min(int(math.ceil(maxx)) + pad, width)
    y1 = min(int(math.ceil(maxy)) + pad, height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    dx, dy = rng.uniform(-max_shift, max_shift, 2)
    from shapely import affinity

    local = affinity.translate(poly, -x0 + dx, -y0 + dy)
    m = rasterize_polygons([local], y1 - y0, x1 - x0).astype(np.uint8)
    k = int(rng.integers(-max_morph, max_morph + 1)) if max_morph > 0 else 0
    if k != 0:
        kernel = np.ones((2 * abs(k) + 1, 2 * abs(k) + 1), np.uint8)
        m = cv2.dilate(m, kernel) if k > 0 else cv2.erode(m, kernel)
    polys = mask_contour_reconstruction(m)
    if not polys:
        return None
    best = max((p for p, _ in polys), key=lambda p: p.area)
    return affinity.translate(best, x0, y0)


__all__ = [
    "LEGACY_OFFSET",
    "mask_contour_reconstruction",
    "interpolate_ring",
    "interpolate_polygon_by_distance",
    "polygon_rings",
    "prepare_tracing_rings",
    "group_points",
    "restore_group_points",
    "ring_angles",
    "window_crop_box",
    "polygon_iou",
    "match_polygons",
    "match_polygon_points",
    "make_training_windows",
    "perturb_polygon_mask",
]
