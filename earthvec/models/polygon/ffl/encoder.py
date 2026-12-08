"""Target encoder of Frame Field Learning (port of the official rasterisation transforms).

Produces, from pixel-space polygons (EarthVec corner convention, pixel centres at ``+0.5``):

* ``gt_seg`` ``float[3, H, W]`` – interior / edge / vertex maps in ``[0, 1]``. As in the
  official ``Rasterize(fill, edges, vertices, line_width=4, antialiasing=True)`` the maps are
  rendered on a 2x super-sampled canvas and box-filtered. The interior is rasterised exactly
  (pixel-centre-in-polygon on the super-sampled grid). Edges touching the tile border are
  removed (they belong to buildings cut by the crop).
* ``gt_crossfield_angle`` ``float[H, W]`` – tangent angle in ``[0, pi)`` of the closest
  polygon edge, drawn with ``angle_line_width`` (official ``AngleFieldInit(line_width=6)``),
  using the "ij" convention ``theta = arg(d_row + i * d_col)`` of :mod:`.frame_field`.
* ``gt_edge_mask`` ``float[H, W]`` – ``1`` where ``gt_crossfield_angle`` is defined.
* ``gt_distances`` / ``gt_sizes`` ``float[H, W]`` (optional) – sum of the distances to the two
  closest buildings normalised by ``H + W`` and relative building area, used for the U-Net
  style BCE weights (official ``compute_raster_distances_sizes``).
"""

from __future__ import annotations

import math
from typing import Dict, List

import cv2
import numpy as np
import torch
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.datasets.encoders import TargetEncoder
from earthvec.postprocess.polygonize import rasterize_polygons

_SHIFT = 4  # cv2 fixed-point sub-pixel bits
_ONE = 1 << _SHIFT


def _explode_polygons(vectors: VectorCollection) -> List[Polygon]:
    out: List[Polygon] = []
    for g in vectors.polygons().geometries:
        parts = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
        out.extend(p for p in parts if isinstance(p, Polygon) and not p.is_empty and p.area > 0)
    return out


def _to_canvas(coords: np.ndarray, scale: float) -> np.ndarray:
    """EarthVec pixel coords -> cv2 fixed-point coords of a canvas super-sampled by ``scale``."""
    q = np.asarray(coords, dtype=np.float64)[:, :2] * scale - 0.5
    return np.round(q * _ONE).astype(np.int32)


def _rings(poly: Polygon) -> List[np.ndarray]:
    return [np.asarray(poly.exterior.coords)] + [np.asarray(r.coords) for r in poly.interiors]


def _block_mean(img: np.ndarray, s: int) -> np.ndarray:
    if s == 1:
        return img.astype(np.float32)
    h, w = img.shape[0] // s, img.shape[1] // s
    return img.reshape(h, s, w, s).astype(np.float32).mean(axis=(1, 3))


def tangent_angles(ring: np.ndarray) -> np.ndarray:
    """Tangent angle in ``[0, pi)`` of every edge of a ring (``ij`` convention)."""
    d = np.diff(np.asarray(ring, dtype=np.float64)[:, :2], axis=0)
    ang = np.angle(d[:, 1] + 1j * d[:, 0])  # d_row + i * d_col
    ang = np.where(ang < 0, ang + np.pi, ang)
    return np.where(ang >= np.pi - 1e-12, 0.0, ang)


def draw_angle_field(polygons: List[Polygon], height: int, width: int, line_width: int = 6):
    """Rasterise the tangent angle field (official ``init_angle_field``)."""
    angles = np.zeros((height, width), np.float32)
    mask = np.zeros((height, width), np.uint8)
    radius = int(round(line_width / 2 * _ONE))
    for poly in polygons:
        for ring in _rings(poly):
            pts = _to_canvas(ring, 1.0)
            ang = tangent_angles(ring)
            seg_len = np.linalg.norm(np.diff(ring[:, :2], axis=0), axis=1)
            first = None
            for i in range(len(pts) - 1):
                if seg_len[i] < 1e-9:
                    continue
                a = float(ang[i])
                if first is None:
                    first = a
                p0, p1 = tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1])
                for img, val in ((angles, a), (mask, 1)):
                    cv2.line(img, p0, p1, val, thickness=line_width, lineType=cv2.LINE_8, shift=_SHIFT)
                    cv2.circle(img, p0, radius, val, thickness=-1, lineType=cv2.LINE_8, shift=_SHIFT)
            if first is not None:  # put the first vertex back on top (official behaviour)
                p = tuple(int(v) for v in pts[0])
                cv2.circle(angles, p, radius, first, thickness=-1, lineType=cv2.LINE_8, shift=_SHIFT)
                cv2.circle(mask, p, radius, 1, thickness=-1, lineType=cv2.LINE_8, shift=_SHIFT)
    return angles, mask


@ENCODERS.register("ffl")
class FFLEncoder(TargetEncoder):
    """Encode polygons into FFL training targets (see module docstring).

    Args:
        line_width: edge / vertex width in pixels (official: 4).
        angle_line_width: width of the angle field strokes (official: 6).
        antialiasing: render ``gt_seg`` on a 2x canvas and box-filter it (official: True).
        remove_border_edges: zero edges within ``line_width`` of the tile border.
        return_distances / return_sizes: also produce ``gt_distances`` / ``gt_sizes``.
        dist_margin: distances are computed in a window of ``bbox ± dist_margin`` pixels
            around each building (exact for the weight function, much faster).
    """

    def __init__(
        self,
        line_width: int = 4,
        angle_line_width: int = 6,
        antialiasing: bool = True,
        remove_border_edges: bool = True,
        return_distances: bool = True,
        return_sizes: bool = True,
        dist_margin: int = 64,
    ) -> None:
        self.line_width = int(line_width)
        self.angle_line_width = int(angle_line_width)
        self.antialiasing = antialiasing
        self.remove_border_edges = remove_border_edges
        self.return_distances = return_distances
        self.return_sizes = return_sizes
        self.dist_margin = int(dist_margin)

    # ------------------------------------------------------------------ #
    def draw_seg(self, polygons: List[Polygon], height: int, width: int) -> np.ndarray:
        s = 2 if self.antialiasing else 1
        hs, ws = height * s, width * s
        if polygons:
            scaled = [affinity.scale(p, s, s, origin=(0, 0)) for p in polygons]
            interior = rasterize_polygons(scaled, hs, ws).astype(np.float32)
        else:
            interior = np.zeros((hs, ws), np.float32)
        edges = np.zeros((hs, ws), np.uint8)
        verts = np.zeros((hs, ws), np.uint8)
        lw = self.line_width * s
        radius = int(round(lw / 2 * _ONE))
        for poly in polygons:
            for ring in _rings(poly):
                pts = _to_canvas(ring, s)
                cv2.polylines(edges, [pts.reshape(-1, 1, 2)], False, 1, thickness=lw, lineType=cv2.LINE_8, shift=_SHIFT)
                for p in pts:
                    cv2.circle(verts, (int(p[0]), int(p[1])), radius, 1, thickness=-1, lineType=cv2.LINE_8, shift=_SHIFT)
        seg = np.stack([_block_mean(interior, s), _block_mean(edges, s), _block_mean(verts, s)])
        if self.remove_border_edges and self.line_width > 0:
            k = min(self.line_width, height, width)
            seg[1, :k, :] = 0
            seg[1, -k:, :] = 0
            seg[1, :, :k] = 0
            seg[1, :, -k:] = 0
        return seg

    def distances_sizes(self, polygons: List[Polygon], height: int, width: int):
        norm = float(height + width)
        d1 = np.ones((height, width), np.float32)
        d2 = np.ones((height, width), np.float32)
        sizes = np.ones((height, width), np.float32)
        lw = max(self.line_width, 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lw + 1, 2 * lw + 1))
        m = self.dist_margin + 2 * lw
        for poly in polygons:
            minx, miny, maxx, maxy = poly.bounds
            c0, r0 = max(int(math.floor(minx)) - m, 0), max(int(math.floor(miny)) - m, 0)
            c1, r1 = min(int(math.ceil(maxx)) + m, width), min(int(math.ceil(maxy)) + m, height)
            if c1 <= c0 or r1 <= r0:
                continue
            local = affinity.translate(poly, -c0, -r0)
            hh, ww = r1 - r0, c1 - c0
            mask = rasterize_polygons([local], hh, ww)
            for ring in _rings(local):
                cv2.polylines(mask, [_to_canvas(ring, 1.0).reshape(-1, 1, 2)], False, 1, thickness=lw, lineType=cv2.LINE_8, shift=_SHIFT)
            if mask.max() == 0:
                continue
            dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5).astype(np.float32) / norm
            a1, a2 = d1[r0:r1, c0:c1], d2[r0:r1, c0:c1]
            a2[...] = np.minimum(a2, np.maximum(a1, dist))
            a1[...] = np.minimum(a1, dist)
            dil = cv2.dilate(mask, kernel) > 0
            sizes[r0:r1, c0:c1][dil] = poly.area / float(height * width)
        return d1 + d2, sizes

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:
        polygons = _explode_polygons(vectors)
        seg = self.draw_seg(polygons, height, width)
        angles, amask = draw_angle_field(polygons, height, width, self.angle_line_width)
        out = {
            "gt_seg": torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)),
            "gt_crossfield_angle": torch.from_numpy(angles),
            "gt_edge_mask": torch.from_numpy(amask.astype(np.float32)),
        }
        if self.return_distances or self.return_sizes:
            dist, sizes = self.distances_sizes(polygons, height, width)
            if self.return_distances:
                out["gt_distances"] = torch.from_numpy(dist)
            if self.return_sizes:
                out["gt_sizes"] = torch.from_numpy(sizes)
        return out


__all__ = ["FFLEncoder", "draw_angle_field", "tangent_angles"]
