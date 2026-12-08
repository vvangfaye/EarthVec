"""Lightweight OpenCV / NumPy visualization overlays for raster + vector outputs.

All drawing functions take an ``(H, W, 3)`` RGB image (or 2D grayscale) and a pixel-space
:class:`~earthvec.core.structures.VectorCollection` (geo-space collections are converted
automatically when ``meta`` is attached or provided) and return a fresh RGB ``uint8`` array.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon

from earthvec.core.structures import GEO, GeoMeta, GraphFeature, VectorCollection

# Distinct RGB palette per category id (1-based)
PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (46, 204, 113),   # emerald
    (52, 152, 219),   # sky blue
    (231, 76, 60),    # coral red
    (241, 196, 15),   # sunflower
    (155, 89, 182),   # amethyst
    (26, 188, 156),   # turquoise
    (230, 126, 34),   # carrot
    (236, 112, 99),   # salmon
)


def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= 1.0 and lo >= 0.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        elif hi > lo:
            arr = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = np.zeros_like(arr, dtype=np.uint8)
    return np.ascontiguousarray(arr.copy())


def _color_for(category_id: int, override: Optional[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if override is not None:
        return tuple(int(c) for c in override)
    return PALETTE[(max(int(category_id), 1) - 1) % len(PALETTE)]


def _to_pixel_collection(vectors: VectorCollection, meta: Optional[GeoMeta]) -> VectorCollection:
    if vectors.coord_space == GEO:
        m = meta or vectors.meta
        if m is not None and m.transform is not None:
            return vectors.to_pixel(m)
    return vectors


def draw_polygons(
    image: np.ndarray,
    vectors: VectorCollection,
    meta: Optional[GeoMeta] = None,
    fill_alpha: float = 0.25,
    outline_thickness: int = 2,
    draw_vertices: bool = True,
    vertex_radius: int = 2,
    color: Optional[Tuple[int, int, int]] = None,
    vertex_color: Tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """Overlay polygons (exteriors, holes and optional vertices) on an RGB image."""
    canvas = _to_rgb_uint8(image)
    vc = _to_pixel_collection(vectors, meta).polygons()
    if not len(vc):
        return canvas

    fill_layer = canvas.copy()
    for feat in vc:
        col = _color_for(feat.category_id, color)
        parts = list(feat.geometry.geoms) if isinstance(feat.geometry, MultiPolygon) else [feat.geometry]
        for poly in parts:
            if not isinstance(poly, Polygon) or poly.is_empty:
                continue
            rings = [np.round(np.asarray(poly.exterior.coords) - 0.5).astype(np.int32)]
            for hole in poly.interiors:
                rings.append(np.round(np.asarray(hole.coords) - 0.5).astype(np.int32))
            if fill_alpha > 0:
                cv2.fillPoly(fill_layer, rings, col)

    if fill_alpha > 0:
        canvas = cv2.addWeighted(fill_layer, fill_alpha, canvas, 1.0 - fill_alpha, 0.0)

    for feat in vc:
        col = _color_for(feat.category_id, color)
        parts = list(feat.geometry.geoms) if isinstance(feat.geometry, MultiPolygon) else [feat.geometry]
        for poly in parts:
            if not isinstance(poly, Polygon) or poly.is_empty:
                continue
            for ring in [poly.exterior, *poly.interiors]:
                pts = np.round(np.asarray(ring.coords) - 0.5).astype(np.int32)
                if outline_thickness > 0:
                    cv2.polylines(canvas, [pts], True, col, thickness=outline_thickness, lineType=cv2.LINE_AA)
                if draw_vertices and vertex_radius > 0:
                    for x, y in pts[:-1]:
                        cv2.circle(canvas, (int(x), int(y)), vertex_radius, vertex_color, -1, lineType=cv2.LINE_AA)
    return canvas


def draw_lines(
    image: np.ndarray,
    vectors: VectorCollection,
    meta: Optional[GeoMeta] = None,
    thickness: int = 2,
    draw_nodes: bool = True,
    node_radius: int = 3,
    color: Optional[Tuple[int, int, int]] = None,
    endpoint_color: Tuple[int, int, int] = (255, 220, 0),
    junction_color: Tuple[int, int, int] = (255, 64, 64),
) -> np.ndarray:
    """Overlay line strings and road graphs (with degree-colored junctions/endpoints)."""
    canvas = _to_rgb_uint8(image)
    vc = _to_pixel_collection(vectors, meta)
    for feat in vc:
        if feat.kind not in ("line", "graph"):
            continue
        col = _color_for(feat.category_id, color)
        if isinstance(feat, GraphFeature):
            nodes = feat.nodes
            for a, b in feat.edges:
                p0 = tuple(np.round(nodes[a] - 0.5).astype(int).tolist())
                p1 = tuple(np.round(nodes[b] - 0.5).astype(int).tolist())
                cv2.line(canvas, p0, p1, col, thickness=thickness, lineType=cv2.LINE_AA)
            if draw_nodes and len(nodes):
                deg = feat.degrees()
                for p, d in zip(nodes, deg):
                    if d == 2 or d == 0:
                        continue
                    nc = endpoint_color if d == 1 else junction_color
                    cv2.circle(
                        canvas,
                        (int(round(p[0] - 0.5)), int(round(p[1] - 0.5))),
                        node_radius,
                        nc,
                        -1,
                        lineType=cv2.LINE_AA,
                    )
        else:
            parts = list(feat.geometry.geoms) if isinstance(feat.geometry, MultiLineString) else [feat.geometry]
            for line in parts:
                if not isinstance(line, LineString) or line.is_empty:
                    continue
                pts = np.round(np.asarray(line.coords) - 0.5).astype(np.int32)
                cv2.polylines(canvas, [pts], False, col, thickness=thickness, lineType=cv2.LINE_AA)
                if draw_nodes and len(pts) >= 2:
                    cv2.circle(canvas, tuple(pts[0].tolist()), node_radius, endpoint_color, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, tuple(pts[-1].tolist()), node_radius, endpoint_color, -1, lineType=cv2.LINE_AA)
    return canvas


def draw_vectors(
    image: np.ndarray,
    vectors: VectorCollection,
    meta: Optional[GeoMeta] = None,
    **kwargs,
) -> np.ndarray:
    """Overlay all polygon, line and graph features in ``vectors`` onto ``image``."""
    canvas = draw_polygons(image, vectors, meta=meta, **kwargs)
    return draw_lines(canvas, vectors, meta=meta)


def draw_frame_field(
    image: np.ndarray,
    crossfield: np.ndarray,
    mask: Optional[np.ndarray] = None,
    step: int = 12,
    scale: float = 5.0,
    color_u: Tuple[int, int, int] = (0, 255, 255),
    color_v: Tuple[int, int, int] = (255, 0, 255),
) -> np.ndarray:
    """Overlay a ``(4, H, W)`` FFL ``(c0, c2)`` frame field as crossed line glyphs."""
    import torch

    from earthvec.models.polygon.ffl.frame_field import c0c2_to_uv

    canvas = _to_rgb_uint8(image)
    cf = torch.as_tensor(crossfield, dtype=torch.float32)
    if cf.ndim == 3:
        cf = cf.unsqueeze(0)
    uv = c0c2_to_uv(cf)[0].cpu().numpy()  # (2, 2, H, W): (u|v, (d_row, d_col), H, W)
    u_np, v_np = uv[0], uv[1]
    H, W = canvas.shape[:2]
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            if mask is not None and not mask[y, x]:
                continue
            for vec, col in ((u_np[:, y, x], color_u), (v_np[:, y, x], color_v)):
                dy, dx = float(vec[0] * scale), float(vec[1] * scale)
                p0 = (int(round(x - dx)), int(round(y - dy)))
                p1 = (int(round(x + dx)), int(round(y + dy)))
                cv2.line(canvas, p0, p1, col, 1, lineType=cv2.LINE_AA)
    return canvas


def save_overlay(path: str, image: np.ndarray) -> str:
    """Save an RGB ``uint8`` visualization image to disk."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    rgb = _to_rgb_uint8(image)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return path


__all__ = ["PALETTE", "draw_polygons", "draw_lines", "draw_vectors", "draw_frame_field", "save_overlay"]
