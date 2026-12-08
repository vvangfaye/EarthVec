"""HiSup polygonization: junction NMS + mask-contour / junction matching (port of
``hisup/utils/polygon.py``).

Coordinate conventions: junctions decoded by :func:`get_pred_junctions` are in the target grid
with EarthVec's corner convention (pixel ``(r, c)`` spans ``[c, c+1) x [r, r+1)``), which is
also HiSup's convention (``x = col + joff_x + 0.5``). Polygons from :func:`ext_c_to_poly_coco`
trace the outer *pixel edges* of a component (corner coordinates), so CrowdAI-mode output is
already in EarthVec pixel coordinates. Inria mode uses raw OpenCV contours (pixel indices) to
which ``+0.5`` is added to obtain pixel-centre coordinates.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon
from shapely.ops import unary_union
from torch import Tensor

from earthvec.postprocess.polygonize import make_valid_polygons

# ---------------------------------------------------------------------------- #
# junction decoding
# ---------------------------------------------------------------------------- #


def non_maximum_suppression(a: Tensor) -> Tensor:
    """3x3 max-pool NMS on ``[C, H, W]`` (or ``[B, C, H, W]``) heat maps."""
    ap = F.max_pool2d(a, 3, stride=1, padding=1)
    return a * (a == ap).float()


def get_junctions(jloc: Tensor, joff: Tensor, topk: int = 300, th: float = 0.0) -> Tuple[Tensor, Tensor]:
    """Top-k peaks of ``jloc`` ``[1, H, W]`` refined by ``joff`` ``[2, H, W]`` (in ``[-0.5, 0.5]``)."""
    width = jloc.size(-1)
    jloc = jloc.reshape(-1)
    joff = joff.reshape(2, -1)
    topk = int(min(topk, jloc.numel()))
    scores, index = torch.topk(jloc, k=topk)
    y = torch.div(index, width, rounding_mode="floor").float() + torch.gather(joff[1], 0, index) + 0.5
    x = (index % width).float() + torch.gather(joff[0], 0, index) + 0.5
    junctions = torch.stack((x, y)).t()
    keep = scores > th
    return junctions[keep], scores[keep]


def get_pred_junctions(
    concave_map: Tensor,
    convex_map: Tensor,
    joff_map: Tensor,
    threshold: float = 0.008,
    max_junctions: int = 300,
    return_scores: bool = False,
):
    """Decode junctions (``(N, 2)`` numpy, target-grid corner coordinates).

    ``concave_map`` / ``convex_map``: ``[1, H, W]`` probabilities; ``joff_map``: ``[2, H, W]``
    offsets in ``[-0.5, 0.5]``. Up to ``max_junctions`` NMS peaks above ``threshold`` per type.
    """
    juncs, scores = [], []
    for heat in (concave_map, convex_map):
        nms = non_maximum_suppression(heat)
        k = min(max_junctions, int((nms > threshold).float().sum().item()))
        j, s = get_junctions(nms, joff_map, topk=k)
        juncs.append(j)
        scores.append(s)
    out = torch.cat(juncs, 0).detach().cpu().numpy()
    if return_scores:
        return out, torch.cat(scores, 0).detach().cpu().numpy()
    return out


# ---------------------------------------------------------------------------- #
# contour helpers (official semantics, computed in a cropped window)
# ---------------------------------------------------------------------------- #


def diagonal_to_square(poly: np.ndarray) -> np.ndarray:
    """Replace diagonal steps of a closed 8-connected contour by two axis-aligned steps."""
    p = poly[:-1]
    d = poly[1:] - p
    dx, dy = d[:, 0], d[:, 1]
    extra = np.zeros_like(p)
    has = np.zeros(len(p), dtype=bool)
    axis = (np.abs(dx) + np.abs(dy)) == 1
    c1 = (dx == 1) & (dy == 1)
    c2 = (dx == -1) & (dy == -1)
    c3 = (dx == 1) & (dy == -1)
    other = ~(axis | c1 | c2 | c3)
    extra[c1] = p[c1] + [1, 0]
    extra[c2] = p[c2] + [-1, 0]
    extra[c3] = p[c3] + [0, -1]
    extra[other] = p[other] + [0, 1]
    has[c1 | c2 | c3 | other] = True
    out = np.empty((len(p) + int(has.sum()), 2), dtype=poly.dtype)
    pos = np.arange(len(p)) + np.concatenate([[0], np.cumsum(has)[:-1]])
    out[pos] = p
    out[pos[has] + 1] = extra[has]
    return np.concatenate([out, out[:1]])


def _window(contour: np.ndarray, pad: int = 2) -> Tuple[np.ndarray, int, int, int, int]:
    pts = contour.reshape(-1, 2)
    x0, y0 = pts.min(0) - pad
    x1, y1 = pts.max(0) + pad
    return pts, int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)


def ext_c_to_poly_coco(ext_c: np.ndarray) -> Optional[np.ndarray]:
    """Outer contour (pixel indices) -> closed pixel-edge polygon in corner coordinates."""
    pts, x0, y0, w, h = _window(ext_c)
    mask = np.zeros((h + 1, w + 1), np.uint8)
    cv2.drawContours(mask, [(pts - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], -1, color=1, thickness=-1)
    trans = mask.copy()
    fy, fx = np.where(mask == 1)
    trans[fy + 1, fx] = 1
    trans[fy, fx + 1] = 1
    trans[fy + 1, fx + 1] = 1
    contours, _ = cv2.findContours(trans, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = contours[0].reshape(-1, 2)
    poly = np.concatenate((contour, contour[:1]))
    return diagonal_to_square(poly) + [x0, y0]


def inn_c_to_poly_coco(inn_c: np.ndarray) -> Optional[np.ndarray]:
    """Hole contour (foreground pixel indices) -> closed hole polygon in corner coordinates."""
    pts, x0, y0, w, h = _window(inn_c)
    mask = np.zeros((h + 1, w + 1), np.uint8)
    cv2.drawContours(mask, [(pts - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], -1, color=1, thickness=-1)
    trans = mask.copy()
    fy, fx = np.where(mask == 1)
    if len(fy) == 0:
        return None
    top = fy == fy.min()
    trans[fy[top], fx[top]] = 0
    left = fx == fx.min()
    trans[fy[left], fx[left]] = 0
    contours, _ = cv2.findContours(trans, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = contours[0].reshape(-1, 2)[::-1]
    poly = np.concatenate((contour, contour[:1]))
    return diagonal_to_square(poly) + [x0, y0]


def simple_polygon(poly: np.ndarray, thres: float = 10.0) -> np.ndarray:
    """Drop vertices whose turning angle is below ``thres`` degrees (returns a closed ring)."""
    if len(poly) > 1 and (poly[0] == poly[-1]).all():
        poly = poly[:-1]
    if len(poly) == 0:
        return poly.reshape(0, 2)
    lines = np.concatenate((poly, np.roll(poly, -1, axis=0)), axis=1)
    vec0 = lines[:, 2:] - lines[:, :2]
    vec1 = np.roll(vec0, -1, axis=0)
    ang0 = np.arctan2(vec0[:, 1], vec0[:, 0]) * 180 / np.pi
    ang1 = np.arctan2(vec1[:, 1], vec1[:, 0]) * 180 / np.pi
    lines_ang = np.abs(ang0 - ang1)
    flag1 = np.roll(lines_ang > thres, 1, axis=0)
    flag2 = np.roll(lines_ang < 360 - thres, 1, axis=0)
    out = poly[flag1 & flag2]
    if len(out) == 0:
        return out.reshape(0, 2)
    return np.concatenate((out, out[:1]))


def match_junctions(contour: np.ndarray, junctions: np.ndarray, max_dist: float = 5.0) -> Optional[np.ndarray]:
    """Junctions nearest to contour points (``< max_dist``), ordered along the contour.

    Returns ``None`` when fewer than three distinct junctions match (official rule).
    """
    if len(junctions) == 0:
        return None
    lo = contour.min(0) - max_dist
    hi = contour.max(0) + max_dist
    sel = np.all((junctions >= lo) & (junctions <= hi), axis=1)
    if sel.sum() < 3:
        return None
    jj = junctions[sel]
    d = cdist(contour, jj)
    match = np.argmin(d, axis=1)
    dist = d[np.arange(len(match)), match]
    u, ind = np.unique(match[dist < max_dist], return_index=True)
    if len(u) <= 2:
        return None
    ppoly = jj[u[np.argsort(ind)]]
    return np.concatenate((ppoly, ppoly[:1]))


# ---------------------------------------------------------------------------- #
# per-instance polygon generation
# ---------------------------------------------------------------------------- #


def generate_polygon(
    comp_mask: np.ndarray,
    junctions: np.ndarray,
    mode: str = "crowdai",
    match_distance: float = 5.0,
    min_hole_area: float = 50.0,
    simplify_angle: Optional[float] = None,
    offset: Tuple[int, int] = (0, 0),
) -> List[np.ndarray]:
    """Rings (exterior first) of one connected component in pixel coordinates.

    ``comp_mask`` is a binary ``uint8`` window; ``offset = (x0, y0)`` its position in the
    image; ``junctions`` are in image pixel coordinates.
    """
    thres = simplify_angle if simplify_angle is not None else (10.0 if mode == "crowdai" else 20.0)
    contours, hierarchy = cv2.findContours(comp_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    off = np.asarray(offset, dtype=np.float64)
    exterior: Optional[np.ndarray] = None
    holes: List[np.ndarray] = []
    for contour, h in zip(contours, hierarchy[0]):
        is_hole = h[3] != -1
        c: Optional[np.ndarray] = None
        if mode == "crowdai":
            if not is_hole:
                c = ext_c_to_poly_coco(contour)
            elif cv2.contourArea(contour) >= min_hole_area:
                c = inn_c_to_poly_coco(contour)
            if c is None or len(c) <= 3:
                continue
            c = c.astype(np.float64) + off
        else:  # inria: raw contour, pixel centres
            c = contour.reshape(-1, 2).astype(np.float64) + off + 0.5
            if len(c) <= 2:
                continue
        init_poly = c
        ppoly = match_junctions(c, junctions, match_distance)
        if ppoly is not None:
            init_poly = ppoly
        init_poly = simple_polygon(init_poly, thres=thres)
        if len(init_poly) < 4:  # closed ring with >= 3 distinct vertices
            continue
        if is_hole:
            holes.append(init_poly)
        elif exterior is None:
            exterior = init_poly
    if exterior is None:
        return []
    return [exterior] + holes


def hisup_polygonize(
    mask_prob: np.ndarray,
    junctions: np.ndarray,
    mask_threshold: float = 0.5,
    min_area: float = 0.0,
    mode: str = "crowdai",
    match_distance: float = 5.0,
    min_hole_area: float = 50.0,
    simplify_angle: Optional[float] = None,
) -> List[Tuple[Polygon, float]]:
    """Polygonize a building probability map guided by predicted junctions.

    Args:
        mask_prob: ``float[H, W]`` probabilities at input resolution.
        junctions: ``(N, 2)`` predicted junctions in input pixel coordinates (corner convention).
        mask_threshold: binarisation threshold.
        min_area: drop polygons smaller than this (pixels^2).
        mode: ``"crowdai"`` (pixel-edge contours, hole filter, 10 deg simplification) or
            ``"inria"`` (raw contours, 20 deg simplification).

    Returns:
        ``[(polygon, score)]`` with ``score`` = mean probability over the component.
    """
    binary = (mask_prob > mask_threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    junctions = np.asarray(junctions, dtype=np.float64).reshape(-1, 2)
    H, W = binary.shape
    out: List[Tuple[Polygon, float]] = []
    for k in range(1, n):
        x, y, w, h, _area = stats[k]
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + w + 1, W), min(y + h + 1, H)
        comp = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
        score = float(mask_prob[y0:y1, x0:x1][comp > 0].mean())
        rings = generate_polygon(comp, junctions, mode, match_distance, min_hole_area, simplify_angle, (x0, y0))
        if not rings:
            continue
        shell = Polygon(rings[0])
        geoms = make_valid_polygons(shell)
        if not geoms:
            continue
        geom = geoms[0] if len(geoms) == 1 else unary_union(geoms)
        for hole in rings[1:]:
            for hp in make_valid_polygons(Polygon(hole)):
                geom = geom.difference(hp)
        for p in make_valid_polygons(geom):
            if p.area >= max(min_area, 1e-9):
                out.append((p, score))
    return out


__all__ = [
    "non_maximum_suppression",
    "get_junctions",
    "get_pred_junctions",
    "diagonal_to_square",
    "ext_c_to_poly_coco",
    "inn_c_to_poly_coco",
    "simple_polygon",
    "match_junctions",
    "generate_polygon",
    "hisup_polygonize",
]
