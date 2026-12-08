"""Generic polygon post-processing: mask -> polygons, simplification and regularisation.

Method-specific decoders (HiSup junction-guided, FFL frame-field guided, HoliTracer
contour tracing) live with their models and are re-exported here.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from earthvec.core.registry import POSTPROCESSORS
from earthvec.core.structures import GeoMeta, PolygonFeature, VectorCollection


def _contour_to_xy(contour: np.ndarray) -> np.ndarray:
    """OpenCV contour of pixel indices -> pixel-centre coordinates (corner convention)."""
    return contour.reshape(-1, 2).astype(np.float64) + 0.5


def make_valid_polygons(geom: BaseGeometry) -> List[Polygon]:
    """Repair a geometry and return its polygonal parts."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if isinstance(geom, Polygon):
        return [geom]
    out: List[Polygon] = []
    for g in getattr(geom, "geoms", []):
        out.extend(make_valid_polygons(g))
    return [p for p in out if isinstance(p, Polygon) and not p.is_empty]


def mask_to_polygons(
    mask: np.ndarray,
    threshold: float = 0.5,
    min_area: float = 4.0,
    simplify_tolerance: float = 0.0,
    keep_holes: bool = True,
    pixel_edges: bool = True,
) -> List[Polygon]:
    """Extract polygons (with holes) from a binary / probability mask.

    Returned coordinates are in pixel space with the corner convention (pixel centres at +0.5).
    With ``pixel_edges=True`` the contour (which runs through boundary-pixel centres) is grown
    by half a pixel so polygon area matches the pixel count.
    """
    m = (np.asarray(mask) > threshold).astype(np.uint8) if mask.dtype != bool else mask.astype(np.uint8)
    if m.sum() == 0:
        return []
    m = np.pad(m, 1)
    mode = cv2.RETR_CCOMP if keep_holes else cv2.RETR_EXTERNAL
    contours, hierarchy = cv2.findContours(m, mode, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    polys: List[Polygon] = []
    for i, cnt in enumerate(contours):
        if hierarchy[i][3] != -1 or len(cnt) < 3:
            continue  # holes are attached to their parents below
        shell = _contour_to_xy(cnt) - 1.0
        holes = []
        child = hierarchy[i][2]
        while child != -1 and keep_holes:
            if len(contours[child]) >= 3:
                holes.append(_contour_to_xy(contours[child]) - 1.0)
            child = hierarchy[child][0]
        poly = Polygon(shell, holes)
        if pixel_edges:
            poly = poly.buffer(0.5, join_style=2, mitre_limit=2.0)
        for p in make_valid_polygons(poly):
            if simplify_tolerance > 0:
                p = p.simplify(simplify_tolerance, preserve_topology=True)
            for q in make_valid_polygons(p):
                if q.area >= min_area:
                    polys.append(q)
    return polys


def instance_polygons_from_mask(
    prob: np.ndarray,
    threshold: float = 0.5,
    min_area: float = 4.0,
    simplify_tolerance: float = 0.0,
) -> List[Tuple[Polygon, float]]:
    """Connected-component polygons with a confidence score (mean probability inside)."""
    binary = (prob > threshold).astype(np.uint8)
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    out: List[Tuple[Polygon, float]] = []
    for k in range(1, n):
        comp = labels == k
        if comp.sum() < min_area:
            continue
        score = float(prob[comp].mean()) if prob.dtype != np.uint8 else 1.0
        for p in mask_to_polygons(comp, 0.5, min_area, simplify_tolerance):
            out.append((p, score))
    return out


def simplify_polygon(poly: Polygon, tolerance: float = 1.0) -> Polygon:
    """Douglas-Peucker simplification that keeps a valid polygon."""
    s = poly.simplify(tolerance, preserve_topology=True)
    parts = make_valid_polygons(s)
    return max(parts, key=lambda p: p.area) if parts else poly


def remove_collinear(coords: np.ndarray, angle_tol_deg: float = 10.0, closed: bool = True) -> np.ndarray:
    """Remove vertices whose turning angle is below ``angle_tol_deg``."""
    pts = np.asarray(coords, dtype=np.float64)
    if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) <= 3:
        return pts
    changed = True
    while changed and len(pts) > 3:
        changed = False
        keep = np.ones(len(pts), bool)
        n = len(pts)
        rng = range(n) if closed else range(1, n - 1)
        for i in rng:
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            v1, v2 = b - a, c - b
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 < 1e-9 or n2 < 1e-9:
                keep[i] = False
                changed = True
                break
            cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
            if math.degrees(math.acos(cosang)) < angle_tol_deg:
                keep[i] = False
                changed = True
                break
        pts = pts[keep]
    return pts


def dominant_orientation(poly: Polygon) -> float:
    """Length-weighted dominant edge orientation in radians, modulo pi/2."""
    pts = np.asarray(poly.exterior.coords)
    d = np.diff(pts, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    if lengths.sum() == 0:
        return 0.0
    ang = np.arctan2(d[:, 1], d[:, 0])
    # 4-fold symmetric averaging
    c = (lengths * np.cos(4 * ang)).sum()
    s = (lengths * np.sin(4 * ang)).sum()
    return float(math.atan2(s, c) / 4.0)


def regularize_polygon(
    poly: Polygon, simplify_tolerance: float = 1.5, angle_tol_deg: float = 15.0, max_shift: float = 3.0
) -> Polygon:
    """Lightweight right-angle regularisation for building footprints.

    Edges whose direction is within ``angle_tol_deg`` of the dominant orientation (or its
    perpendicular) are snapped to it, and the polygon is rebuilt by intersecting consecutive
    snapped edge lines. Falls back to the simplified polygon when the result is degenerate.
    """
    base = simplify_polygon(poly, simplify_tolerance)
    pts = remove_collinear(np.asarray(base.exterior.coords), 5.0)
    if len(pts) < 4:
        return base
    theta = dominant_orientation(base)
    dirs = [theta + k * math.pi / 2 for k in range(4)]
    n = len(pts)
    lines = []  # (point_on_line, unit_direction)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        ang = math.atan2(d[1], d[0])
        best = min(dirs, key=lambda t: abs(math.remainder(ang - t, 2 * math.pi)))
        if abs(math.degrees(math.remainder(ang - best, 2 * math.pi))) < angle_tol_deg:
            u = np.array([math.cos(best), math.sin(best)])
        else:
            u = d / L
        lines.append(((a + b) / 2.0, u))
    m = len(lines)
    if m < 3:
        return base
    new_pts = []
    for i in range(m):
        p1, u1 = lines[i - 1]
        p2, u2 = lines[i]
        A = np.array([u1, -u2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            # parallel consecutive edges: keep midpoint between them
            new_pts.append((p1 + p2) / 2.0)
            continue
        t = np.linalg.solve(A, p2 - p1)
        new_pts.append(p1 + t[0] * u1)
    new_pts = np.asarray(new_pts)
    # reject large displacements
    orig = np.asarray(base.exterior.coords)[:-1]
    if len(orig):
        dists = np.min(np.linalg.norm(new_pts[:, None] - orig[None], axis=2), axis=1)
        if np.any(dists > max_shift * max(1.0, simplify_tolerance)):
            return base
    holes = [simplify_polygon(Polygon(h), simplify_tolerance).exterior for h in base.interiors]
    cand = make_valid_polygons(Polygon(new_pts, holes))
    if not cand:
        return base
    best = max(cand, key=lambda p: p.area)
    if best.area < 0.5 * base.area or best.area > 1.5 * base.area:
        return base
    return best


@POSTPROCESSORS.register("mask_polygonizer")
class MaskPolygonizer:
    """Configurable mask -> polygon decoder used by segmentation-style models."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_area: float = 10.0,
        simplify_tolerance: float = 1.0,
        regularize: bool = False,
        category_id: int = 1,
    ) -> None:
        self.threshold = threshold
        self.min_area = min_area
        self.simplify_tolerance = simplify_tolerance
        self.regularize = regularize
        self.category_id = category_id

    def __call__(self, prob: np.ndarray, meta: Optional[GeoMeta] = None) -> VectorCollection:
        feats = []
        for poly, score in instance_polygons_from_mask(prob, self.threshold, self.min_area, 0.0):
            if self.regularize:
                poly = regularize_polygon(poly, max(self.simplify_tolerance, 1.0))
            elif self.simplify_tolerance > 0:
                poly = simplify_polygon(poly, self.simplify_tolerance)
            feats.append(PolygonFeature(poly, self.category_id, score))
        return VectorCollection(feats, meta)


def rasterize_polygons(
    polygons: Sequence[BaseGeometry], height: int, width: int, values: Optional[Sequence[int]] = None
) -> np.ndarray:
    """Rasterise pixel-space polygons into an ``(H, W)`` uint8/int32 label map.

    A pixel is filled iff its centre lies inside the polygon (holes respected), which makes
    :func:`mask_to_polygons` and this function exact inverses for axis-aligned masks.
    """
    out = np.zeros((height, width), dtype=np.int32 if values is not None else np.uint8)
    for k, geom in enumerate(polygons):
        val = int(values[k]) if values is not None else 1
        parts = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
        for p in parts:
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            minx, miny, maxx, maxy = p.bounds
            c0, r0 = max(int(math.floor(minx)), 0), max(int(math.floor(miny)), 0)
            c1, r1 = min(int(math.ceil(maxx)), width), min(int(math.ceil(maxy)), height)
            if c1 <= c0 or r1 <= r0:
                continue
            ys, xs = np.mgrid[r0:r1, c0:c1]
            shapely.prepare(p)
            inside = shapely.contains_xy(p, xs.ravel() + 0.5, ys.ravel() + 0.5).reshape(ys.shape)
            out[r0:r1, c0:c1][inside] = val
    return out


def rasterize_boundaries(
    polygons: Sequence[BaseGeometry], height: int, width: int, thickness: int = 1
) -> np.ndarray:
    """Draw polygon boundaries (exteriors + holes) into an ``(H, W)`` uint8 map."""
    out = np.zeros((height, width), dtype=np.uint8)
    shift = 3
    for geom in polygons:
        parts = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
        for p in parts:
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            for ring in [p.exterior, *p.interiors]:
                pts = np.round((np.asarray(ring.coords) - 0.5) * (1 << shift)).astype(np.int32)
                cv2.polylines(out, [pts], True, 1, thickness=thickness, lineType=cv2.LINE_8, shift=shift)
    return out


__all__ = [
    "make_valid_polygons",
    "mask_to_polygons",
    "instance_polygons_from_mask",
    "simplify_polygon",
    "remove_collinear",
    "dominant_orientation",
    "regularize_polygon",
    "MaskPolygonizer",
    "rasterize_polygons",
    "rasterize_boundaries",
]
