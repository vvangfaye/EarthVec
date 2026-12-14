"""Frame-field guided polygonization of Frame Field Learning (pure NumPy / PyTorch / shapely).

Three methods are provided (official ``polygonize_simple.py``, ``polygonize_acm.py`` and
``polygonize_asm.py``):

``simple``
    Marching squares on the interior probability, then (if a frame field is given)
    frame-field corner detection, splitting of the contours at corners, per-piece
    Douglas-Peucker simplification and polygon re-assembly. Without a frame field this is the
    official ``simple`` method (plain contour simplification).
``acm``
    Active Contour Model: the marching-squares contours are optimised with autograd (SGD +
    warm-up) so that vertices lie on the ``data_level`` iso-line of the interior map, edges
    align with the frame field and edge lengths stay even; then corner-aware simplification.
``asm``
    Active Skeleton Model: the skeleton graph of the edge map (``edge prob ∪ |∇ interior|``)
    is optimised (RMSprop with scheduled coefficients) with the same data / frame-field /
    length energies; junction vertices are shared by all incident paths so that walls shared
    by adjacent buildings stay common; then corner-aware simplification and polygonisation of
    the planar graph. Differences w.r.t. the official code: the skeleton graph is built
    natively (no ``skan``), short spurs are pruned (official keeps them), polylines are lightly
    pre-simplified before corner detection, and the curvature/corner/junction energies are not
    implemented (they are disabled in the official total loss as well).

Coordinates: internally ``(row, col)`` array-index coordinates of a zero-padded indicator
(pixel centres at integers, as in the official code). Returned polygons are in EarthVec pixel
coordinates (``x = col + 0.5``, ``y = row + 0.5``; ``(0, 0)`` is the top-left image corner).
Padding the indicator closes polygons that touch the tile border exactly on the border, which
replaces the official image-boundary ring.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
import shapely.affinity
import skimage.measure
import skimage.morphology
import torch
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize as shapely_polygonize
from shapely.ops import unary_union

from earthvec.core.registry import POSTPROCESSORS
from earthvec.postprocess.polygonize import make_valid_polygons, rasterize_polygons

from .frame_field import c0c2_to_uv_numpy, detect_corners, framefield_align_error, spatial_gradient

PolyScore = Tuple[Polygon, float]

DEFAULT_ACM_PARAMS: Dict[str, Any] = {
    "steps": 500,
    "data_coef": 0.1,
    "length_coef": 0.4,
    "crossfield_coef": 0.5,
    "poly_lr": 0.01,
    "warmup_iters": 100,
    "warmup_factor": 0.1,
}

DEFAULT_ASM_PARAMS: Dict[str, Any] = {
    "init_method": "skeleton",  # or "marching_squares"
    "lr": 0.1,
    "gamma": 0.995,
    "step_thresholds": [0, 100, 200, 300],
    "data": [1.0, 0.1, 0.0, 0.0],
    "crossfield_coefs": [0.0, 0.05, 0.0, 0.0],
    "length": [0.1, 0.01, 0.0, 0.0],
    "spur_length": 4.0,
    "pre_simplify": True,
}


# ----------------------------------------------------------------------------- #
# Shared helpers
# ----------------------------------------------------------------------------- #
def _pad(arr: np.ndarray, pad: int, mode: str = "constant") -> np.ndarray:
    widths = [(0, 0)] * (arr.ndim - 2) + [(pad, pad), (pad, pad)]
    return np.pad(arr, widths, mode=mode)


def compute_init_contours(indicator: np.ndarray, level: float = 0.5) -> List[np.ndarray]:
    """Marching-squares iso-contours ``[N, 2]`` (row, col) of a (padded) indicator."""
    return skimage.measure.find_contours(indicator, level, fully_connected="low", positive_orientation="high")


def split_polylines_corner(polylines: Sequence[np.ndarray], corner_masks: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Split polylines at corner vertices (official ``split_polylines_corner``)."""
    out: List[np.ndarray] = []
    for pl, cm in zip(polylines, corner_masks):
        splits = np.flatnonzero(cm)
        if len(splits) == 0:
            out.append(pl)
            continue
        for a, b in zip(splits[:-1], splits[1:]):
            out.append(pl[a : b + 1])
        if not cm[0] and not cm[-1]:  # closed polyline whose start is not a corner: wrap-around piece
            out.append(np.concatenate([pl[splits[-1] :], pl[1 : splits[0] + 1]], axis=0))
    return out


def compute_geom_prob(poly: Polygon, prob: np.ndarray) -> float:
    """Mean probability of the pixels whose centre lies inside ``poly`` (EarthVec coords)."""
    h, w = prob.shape
    minx, miny, maxx, maxy = poly.bounds
    c0, r0 = max(int(np.floor(minx)), 0), max(int(np.floor(miny)), 0)
    c1, r1 = min(int(np.ceil(maxx)), w), min(int(np.ceil(maxy)), h)
    if c1 <= c0 or r1 <= r0:
        return 0.0
    local = shapely.affinity.translate(poly, -c0, -r0)
    m = rasterize_polygons([local], r1 - r0, c1 - c0).astype(bool)
    if m.any():
        return float(prob[r0:r1, c0:c1][m].mean())
    p = poly.representative_point()
    r, c = int(np.clip(p.y - 0.5, 0, h - 1)), int(np.clip(p.x - 0.5, 0, w - 1))
    return float(prob[r, c])


def bilinear_interpolate(im: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of ``im [H, W]`` at ``pos [N, 2]`` (row, col), differentiable in ``pos``."""
    y, x = pos[:, 0], pos[:, 1]
    x0f, y0f = torch.floor(x), torch.floor(y)
    x0 = x0f.long().clamp(0, im.shape[1] - 1)
    x1 = (x0f.long() + 1).clamp(0, im.shape[1] - 1)
    y0 = y0f.long().clamp(0, im.shape[0] - 1)
    y1 = (y0f.long() + 1).clamp(0, im.shape[0] - 1)
    wa = (x0f + 1 - x) * (y0f + 1 - y)
    wb = (x0f + 1 - x) * (y - y0f)
    wc = (x - x0f) * (y0f + 1 - y)
    wd = (x - x0f) * (y - y0f)
    return wa * im[y0, x0] + wb * im[y1, x0] + wc * im[y0, x1] + wd * im[y1, x1]


def _sample_crossfield(cf: torch.Tensor, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest-pixel ``c0, c2`` ``[N, 2]`` at ``pts [N, 2]`` (row, col)."""
    ij = pts.detach().round().long()
    r = ij[:, 0].clamp(0, cf.shape[1] - 1)
    c = ij[:, 1].clamp(0, cf.shape[2] - 1)
    v = cf[:, r, c].t()  # (N, 4)
    return v[:, :2], v[:, 2:]


def _is_closed(pl: np.ndarray) -> bool:
    return len(pl) > 2 and bool(np.max(np.abs(pl[0] - pl[-1])) < 1e-6)


def rdp_indices(pts: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker; returns the indices of the kept vertices (endpoints always kept).

    Same behaviour as ``skimage.measure.approximate_polygon`` but index based, so that the
    dense vertices between two kept vertices remain accessible.
    """
    n = len(pts)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = pts[a + 1 : b] - pts[a]
        d = pts[b] - pts[a]
        length = float(np.hypot(d[0], d[1]))
        if length < 1e-12:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dist = np.abs(d[0] * seg[:, 1] - d[1] * seg[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.flatnonzero(keep)


def _fit_line(pts: np.ndarray, trim: float = 1.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Total-least-squares line ``(point, unit direction)`` ignoring points near both ends."""
    if len(pts) < 2:
        return None
    d0 = np.hypot(*(pts - pts[0]).T)
    d1 = np.hypot(*(pts - pts[-1]).T)
    inner = pts[(d0 > trim) & (d1 > trim)]
    sel = inner if len(inner) >= 2 else pts
    c = sel.mean(axis=0)
    _, s, vt = np.linalg.svd(sel - c, full_matrices=False)
    if s[0] < 1e-9:
        return None
    return c, vt[0]


def snap_corners(
    dense: np.ndarray,
    keep: np.ndarray,
    corner_mask: np.ndarray,
    closed: bool,
    max_shift: float = 2.5,
    min_angle_deg: float = 20.0,
) -> np.ndarray:
    """Move corner vertices to the intersection of the lines fitted to their two sides.

    ``dense`` is the full-resolution polyline, ``keep`` the indices of its simplified vertices
    and ``corner_mask`` the corner flags of the simplified vertices. Endpoints of open
    polylines (junctions / tips shared with other paths) are never moved. Returns the updated
    simplified polyline. This EarthVec addition compensates the corner rounding of marching
    squares and of the contour energies.
    """
    simp = dense[keep].copy()
    corners = np.flatnonzero(corner_mask[:-1] if closed else corner_mask)
    if (closed and len(corners) < 3) or (not closed and len(corners) < 3):
        return simp
    def piece(s0: int, s1: int) -> np.ndarray:
        a, b = keep[s0], keep[s1]
        if b > a:
            return dense[a : b + 1]
        return np.concatenate([dense[a:], dense[1 : b + 1]])  # wrap (dense[-1] == dense[0])

    cyc = list(corners) + ([corners[0]] if closed else [])
    lines = [_fit_line(piece(s0, s1)) for s0, s1 in zip(cyc[:-1], cyc[1:])]
    sin_min = np.sin(np.radians(min_angle_deg))
    targets = range(len(corners)) if closed else range(1, len(corners) - 1)
    for k in targets:
        prev_line = lines[k - 1] if k > 0 else lines[-1]
        next_line = lines[k] if k < len(lines) else None
        if prev_line is None or next_line is None:
            continue
        (p1, d1), (p2, d2) = prev_line, next_line
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < sin_min:
            continue
        t = ((p2 - p1)[0] * d2[1] - (p2 - p1)[1] * d2[0]) / cross
        new = p1 + t * d1
        c = corners[k]
        if np.hypot(*(new - simp[c])) <= max_shift:
            simp[c] = new
            if closed and c == 0:
                simp[-1] = new
    return simp


def assemble_polygons(
    polylines: Sequence[np.ndarray],
    indicator: np.ndarray,
    pad: int,
    crossfield: Optional[np.ndarray] = None,
    tolerance: float = 1.0,
    min_area: float = 10.0,
    seg_threshold: float = 0.5,
    pre_simplify: bool = True,
    snap_corner_max_shift: float = 2.5,
) -> List[PolyScore]:
    """Corner-aware simplification + planar polygonisation + filtering.

    Args:
        polylines: ``(row, col)`` polylines in the padded frame (closed ones repeat vertex 0).
        indicator: *unpadded* interior probability ``[H, W]`` used for the polygon score.
        pad: padding of the frame of ``polylines`` (and of ``crossfield``).
        crossfield: padded ``[4, H + 2 pad, W + 2 pad]`` coefficients, or ``None`` (no corner
            detection).
        pre_simplify: light RDP (``min(1, tolerance)``) before corner detection (official ACM).
        snap_corner_max_shift: if ``> 0``, corners are moved (by at most this many pixels) to
            the intersection of the lines fitted to their adjacent sides (EarthVec addition,
            set to ``0`` for the official behaviour).
    """
    dense_pls = [np.asarray(p, dtype=np.float64) for p in polylines if len(p) >= 2]
    u = v = None
    if crossfield is not None:
        u, v = c0c2_to_uv_numpy(crossfield)
    pls: List[np.ndarray] = []
    for dense in dense_pls:
        if pre_simplify and tolerance > 0:
            keep = rdp_indices(dense, min(1.0, tolerance))
        else:
            keep = np.arange(len(dense))
        simp = dense[keep]
        if u is None:
            pls.append(simp)
            continue
        cm = detect_corners([simp], u, v)[0]
        if snap_corner_max_shift > 0:
            simp = snap_corners(dense, keep, cm, _is_closed(dense), snap_corner_max_shift)
        pls.extend(split_polylines_corner([simp], [cm]))
    lines = []
    for p in pls:
        if len(p) < 2:
            continue
        xy = p[:, ::-1] - pad + 0.5
        ls = LineString(xy)
        if ls.length <= 0:
            continue
        if tolerance > 0:
            ls = ls.simplify(tolerance, preserve_topology=True)
        lines.append(ls)
    if not lines:
        return []
    merged = unary_union(lines)
    parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    out: List[PolyScore] = []
    for poly in shapely_polygonize(parts):
        for q in make_valid_polygons(poly):
            if q.area <= min_area:
                continue
            prob = compute_geom_prob(q, indicator)
            if prob > seg_threshold:
                out.append((q, prob))
    return out


# ----------------------------------------------------------------------------- #
# simple
# ----------------------------------------------------------------------------- #
def polygonize_simple(
    seg: np.ndarray,
    crossfield: Optional[np.ndarray] = None,
    data_level: float = 0.5,
    tolerance: float = 1.0,
    min_area: float = 10.0,
    seg_threshold: float = 0.5,
    corner_aware: bool = True,
    snap_corner_max_shift: float = 2.5,
    **_: Any,
) -> List[PolyScore]:
    """Marching squares + (frame-field corner-aware) simplification."""
    seg = np.asarray(seg, dtype=np.float64)
    indicator = seg if seg.ndim == 2 else seg[0]
    pad = 1
    contours = compute_init_contours(_pad(indicator, pad), data_level)
    cf = _pad(np.asarray(crossfield, np.float64), pad, "edge") if (crossfield is not None and corner_aware) else None
    return assemble_polygons(
        contours, indicator, pad, cf, tolerance, min_area, seg_threshold, cf is not None, snap_corner_max_shift
    )


# ----------------------------------------------------------------------------- #
# acm
# ----------------------------------------------------------------------------- #
def acm_optimize(
    contours: Sequence[np.ndarray],
    indicator: torch.Tensor,
    crossfield: torch.Tensor,
    data_level: float = 0.5,
    steps: int = 500,
    data_coef: float = 0.1,
    length_coef: float = 0.4,
    crossfield_coef: float = 0.5,
    poly_lr: float = 0.01,
    warmup_iters: int = 100,
    warmup_factor: float = 0.1,
    **_: Any,
) -> List[np.ndarray]:
    """Optimise closed contours (official ``TensorPolyOptimizer`` / ``PolygonAlignLoss``)."""
    rings = []
    for c in contours:
        c = np.asarray(c, np.float64)
        if _is_closed(c):
            c = c[:-1]
        if len(c) >= 3:
            rings.append(c)
    if not rings:
        return []
    sizes = [len(r) for r in rings]
    offsets = np.cumsum([0] + sizes[:-1])
    nxt = np.concatenate([o + (np.arange(n) + 1) % n for o, n in zip(offsets, sizes)])
    dev, dtype = indicator.device, indicator.dtype
    pos = torch.tensor(np.concatenate(rings), dtype=dtype, device=dev, requires_grad=True)
    nxt_t = torch.as_tensor(nxt, device=dev)
    opt = torch.optim.SGD([pos], lr=poly_lr)

    def warmup(it: int) -> float:
        if it < warmup_iters:
            return 1 + (warmup_factor - 1) * (warmup_iters - it) / warmup_iters
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup)
    coef_sum = data_coef + length_coef + crossfield_coef
    for _it in range(int(steps)):
        opt.zero_grad()
        edges = pos[nxt_t] - pos
        norms = torch.linalg.norm(edges, dim=1)
        mask = (norms >= 0.1).to(dtype)
        c0, c2 = _sample_crossfield(crossfield, (pos + pos[nxt_t]) / 2)
        z = edges / (norms[:, None] + 1e-3)
        align = torch.sum(framefield_align_error(c0, c2, z, complex_dim=1) * mask)
        level = torch.sum((bilinear_interpolate(indicator, pos) - data_level) ** 2)
        length = torch.sum((norms * mask) ** 2)
        loss = (data_coef * level + length_coef * length + crossfield_coef * align) / coef_sum
        loss.backward()
        opt.step()
        sched.step()
    out_pos = pos.detach().cpu().numpy()
    return [np.concatenate([out_pos[o : o + n], out_pos[o : o + 1]]) for o, n in zip(offsets, sizes)]


def polygonize_acm(
    seg: np.ndarray,
    crossfield: Optional[np.ndarray],
    data_level: float = 0.5,
    tolerance: float = 1.0,
    min_area: float = 10.0,
    seg_threshold: float = 0.5,
    device: str = "cpu",
    snap_corner_max_shift: float = 2.5,
    **params: Any,
) -> List[PolyScore]:
    """Active Contour Model polygonization."""
    if crossfield is None:
        warnings.warn("ACM polygonization needs a frame field; falling back to 'simple'.")
        return polygonize_simple(seg, None, data_level, tolerance, min_area, seg_threshold)
    p = dict(DEFAULT_ACM_PARAMS)
    p.update({k: v for k, v in params.items() if k in DEFAULT_ACM_PARAMS})
    seg = np.asarray(seg, dtype=np.float64)
    indicator = seg if seg.ndim == 2 else seg[0]
    pad = 1
    ind_pad = _pad(indicator, pad)
    cf_pad = _pad(np.asarray(crossfield, np.float64), pad, "edge")
    contours = compute_init_contours(ind_pad, data_level)
    if not contours:
        return []
    ind_t = torch.as_tensor(ind_pad, dtype=torch.float32, device=device)
    cf_t = torch.as_tensor(cf_pad, dtype=torch.float32, device=device)
    with torch.enable_grad():
        contours = acm_optimize(contours, ind_t, cf_t, data_level, **p)
    return assemble_polygons(
        contours, indicator, pad, cf_pad, tolerance, min_area, seg_threshold, True, snap_corner_max_shift
    )


# ----------------------------------------------------------------------------- #
# asm: skeleton graph
# ----------------------------------------------------------------------------- #
class SkeletonGraph:
    """Planar graph of polylines: ``pos [N, 2]`` vertices, ``paths`` (index arrays), ``degrees``.

    Junction / tip vertices are shared by the paths ending there; a closed cycle is a path
    whose first and last index are equal.
    """

    def __init__(self, pos: np.ndarray, paths: List[np.ndarray]) -> None:
        self.pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
        self.paths = [np.asarray(p, dtype=np.int64) for p in paths]
        self.degrees = np.zeros(len(self.pos), dtype=np.int64)
        for p in self.paths:
            if len(p) < 2:
                continue
            self.degrees[p[1:-1]] += 2
            self.degrees[p[0]] += 1
            self.degrees[p[-1]] += 1

    def polylines(self, pos: Optional[np.ndarray] = None) -> List[np.ndarray]:
        pos = self.pos if pos is None else pos
        return [pos[p] for p in self.paths if len(p) >= 2]


_OFFSETS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def skeleton_to_graph(skeleton: np.ndarray, spur_length: float = 0.0) -> SkeletonGraph:
    """Convert a binary skeleton image to a :class:`SkeletonGraph` (replaces ``skan``).

    Pixels are 4-connected, plus diagonal links when no 4-path exists (avoids the triangles of
    plain 8-connectivity). Adjacent junction pixels are merged into one node at their centroid.
    Spurs (tip paths) shorter than ``spur_length`` pixels are pruned.
    """
    sk = np.asarray(skeleton, dtype=bool)
    h, w = sk.shape
    rr, cc = np.nonzero(sk)
    if len(rr) == 0:
        return SkeletonGraph(np.zeros((0, 2)), [])
    idx = -np.ones((h, w), dtype=np.int64)
    idx[rr, cc] = np.arange(len(rr))
    adj: List[List[int]] = [[] for _ in range(len(rr))]
    padded = np.pad(sk, 1)
    for dr, dc in _OFFSETS:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        ok[ok] &= sk[r2[ok], c2[ok]]
        if dr != 0 and dc != 0:  # diagonal: only if both corner pixels are background
            ok &= ~padded[rr + dr + 1, cc + 1] & ~padded[rr + 1, cc + dc + 1]
        for a, b in zip(np.flatnonzero(ok), idx[r2[ok], c2[ok]]):
            adj[a].append(int(b))
            adj[int(b)].append(int(a))
    deg = np.array([len(a) for a in adj])
    coords = np.stack([rr, cc], axis=1).astype(np.float64)

    # --- nodes: tips, junction clusters (centroid)
    parent = np.arange(len(rr))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    junction = deg >= 3
    for a in np.flatnonzero(junction):
        for b in adj[a]:
            if junction[b]:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    is_node = deg != 2
    pos: List[np.ndarray] = []
    node_of: Dict[int, int] = {}
    clusters: Dict[int, List[int]] = defaultdict(list)
    for a in np.flatnonzero(is_node & (deg > 0)):
        clusters[find(a) if junction[a] else a].append(int(a))
    for members in clusters.values():
        nid = len(pos)
        pos.append(coords[members].mean(axis=0))
        for m in members:
            node_of[m] = nid

    visited = set()
    paths: List[List[int]] = []

    def walk(start_pixel: int, first: int, start_node: int) -> List[int]:
        path = [start_node]
        prev, cur = start_pixel, first
        visited.add((min(prev, cur), max(prev, cur)))
        while cur not in node_of:
            nid = len(pos)
            pos.append(coords[cur])
            node_of_tmp = nid
            path.append(node_of_tmp)
            nxts = [n for n in adj[cur] if n != prev and (min(cur, n), max(cur, n)) not in visited]
            if not nxts:
                return path
            prev, cur = cur, nxts[0]
            visited.add((min(prev, cur), max(prev, cur)))
        path.append(node_of[cur])
        return path

    for a, nid in list(node_of.items()):
        for b in adj[a]:
            if (min(a, b), max(a, b)) in visited:
                continue
            if b in node_of and node_of[b] == nid:
                visited.add((min(a, b), max(a, b)))
                continue  # inside a junction cluster
            paths.append(walk(a, b, nid))
    # --- isolated cycles (no node): open them at an arbitrary pixel
    for a in range(len(rr)):
        if deg[a] != 2 or a in node_of:
            continue
        free = [b for b in adj[a] if (min(a, b), max(a, b)) not in visited]
        if len(free) < 2:
            continue
        nid = len(pos)
        pos.append(coords[a])
        node_of[a] = nid
        paths.append(walk(a, free[0], nid))
    graph_paths = [np.array(p) for p in paths if len(p) >= 2]
    graph = SkeletonGraph(np.array(pos), graph_paths)
    if spur_length > 0:
        graph = prune_spurs(graph, spur_length)
    return graph


def _path_length(pos: np.ndarray, p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pos[p], axis=0), axis=1).sum())


def prune_spurs(graph: SkeletonGraph, spur_length: float) -> SkeletonGraph:
    """Iteratively remove short tip paths and merge the resulting degree-2 nodes."""
    pos = graph.pos
    paths = [list(p) for p in graph.paths]
    changed = True
    while changed:
        changed = False
        deg = SkeletonGraph(pos, [np.array(p) for p in paths]).degrees
        keep = []
        for p in paths:
            tip_a, tip_b = deg[p[0]] == 1, deg[p[-1]] == 1
            spur = (tip_a or tip_b) and not (tip_a and tip_b)
            if spur and _path_length(pos, np.array(p)) < spur_length:
                changed = True
                continue
            keep.append(p)
        paths = keep
        # merge paths through nodes that became degree 2
        deg = SkeletonGraph(pos, [np.array(p) for p in paths]).degrees
        merged = True
        while merged:
            merged = False
            ends: Dict[int, List[int]] = defaultdict(list)
            for k, p in enumerate(paths):
                if p[0] != p[-1]:
                    ends[p[0]].append(k)
                    ends[p[-1]].append(k)
            for node, ks in ends.items():
                if deg[node] == 2 and len(ks) == 2 and ks[0] != ks[1]:
                    a, b = paths[ks[0]], paths[ks[1]]
                    a = a if a[-1] == node else a[::-1]
                    b = b if b[0] == node else b[::-1]
                    new = a + b[1:]
                    paths = [p for k, p in enumerate(paths) if k not in ks] + [new]
                    merged = changed = True
                    break
    return SkeletonGraph(pos, [np.array(p) for p in paths if len(p) >= 2])


def contours_to_graph(contours: Sequence[np.ndarray]) -> SkeletonGraph:
    """Marching-squares contours → graph of independent closed / open paths."""
    pos, paths, off = [], [], 0
    for c in contours:
        c = np.asarray(c, np.float64)
        closed = _is_closed(c)
        pts = c[:-1] if closed else c
        if len(pts) < 2:
            continue
        idx = list(range(off, off + len(pts)))
        if closed:
            idx.append(off)
        pos.append(pts)
        paths.append(np.array(idx))
        off += len(pts)
    if not pos:
        return SkeletonGraph(np.zeros((0, 2)), [])
    return SkeletonGraph(np.concatenate(pos), paths)


def compute_skeleton_graph(seg_pad: np.ndarray, data_level: float = 0.5, spur_length: float = 4.0) -> SkeletonGraph:
    """Skeleton graph of the corrected edge map (official ``compute_skeletons``, skeleton init)."""
    interior = torch.as_tensor(seg_pad[0] > data_level, dtype=torch.float32)[None, None]
    edge = spatial_gradient(interior)[0, 0].norm(dim=0).numpy()
    if seg_pad.shape[0] >= 2:
        edge = np.clip(seg_pad[1] + edge, 0, 1)
    mask = edge > data_level
    mask = skimage.morphology.binary_closing(mask)
    skel = skimage.morphology.skeletonize(mask)
    return skeleton_to_graph(skel, spur_length)


def asm_optimize(
    graph: SkeletonGraph,
    indicator: torch.Tensor,
    crossfield: torch.Tensor,
    data_level: float = 0.5,
    lr: float = 0.1,
    gamma: float = 0.995,
    step_thresholds: Sequence[float] = (0, 100, 200, 300),
    data: Sequence[float] = (1.0, 0.1, 0.0, 0.0),
    crossfield_coefs: Sequence[float] = (0.0, 0.05, 0.0, 0.0),
    length: Sequence[float] = (0.1, 0.01, 0.0, 0.0),
) -> np.ndarray:
    """Optimise skeleton vertex positions (official ``TensorSkeletonOptimizer`` / ``AlignLoss``)."""
    ea, eb = [], []
    for p in graph.paths:
        ea.append(p[:-1])
        eb.append(p[1:])
    if not ea or len(graph.pos) == 0:
        return graph.pos.copy()
    dev, dtype = indicator.device, indicator.dtype
    ea_t = torch.as_tensor(np.concatenate(ea), device=dev)
    eb_t = torch.as_tensor(np.concatenate(eb), device=dev)
    pos = torch.tensor(graph.pos, dtype=dtype, device=dev, requires_grad=True)
    is_tip = torch.as_tensor(graph.degrees == 1, device=dev)
    tip_pos = pos.detach()[is_tip].clone()
    opt = torch.optim.RMSprop([pos], lr=lr, alpha=0.9)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    th = list(step_thresholds)
    for it in range(int(th[-1])):
        dc = float(np.interp(it, th, data))
        cc = float(np.interp(it, th, crossfield_coefs))
        lc = float(np.interp(it, th, length))
        if dc == 0 and cc == 0 and lc == 0:
            continue  # zero-weight step: skip update
        opt.zero_grad()
        edges = pos[eb_t] - pos[ea_t]
        norms = torch.linalg.norm(edges, dim=1)
        mask = (norms >= 0.1).to(dtype)
        c0, c2 = _sample_crossfield(crossfield, (pos[ea_t] + pos[eb_t]) / 2)
        z = edges / (norms[:, None] + 1e-6)
        align = torch.sum(framefield_align_error(c0, c2, z, complex_dim=1) * mask)
        level = torch.sum((bilinear_interpolate(indicator, pos) - data_level) ** 2)
        length_loss = torch.sum(norms**2)
        loss = dc * level + lc * length_loss + cc * align
        loss.backward()
        opt.step()
        with torch.no_grad():
            pos[is_tip] = tip_pos
        sched.step()
    return pos.detach().cpu().numpy().astype(np.float64)


def polygonize_asm(
    seg: np.ndarray,
    crossfield: Optional[np.ndarray],
    data_level: float = 0.5,
    tolerance: float = 1.0,
    min_area: float = 10.0,
    seg_threshold: float = 0.5,
    device: str = "cpu",
    snap_corner_max_shift: float = 2.5,
    **params: Any,
) -> List[PolyScore]:
    """Active Skeleton Model polygonization."""
    if crossfield is None:
        warnings.warn("ASM polygonization needs a frame field; falling back to 'simple'.")
        return polygonize_simple(seg, None, data_level, tolerance, min_area, seg_threshold)
    p = dict(DEFAULT_ASM_PARAMS)
    p.update({k: v for k, v in params.items() if k in DEFAULT_ASM_PARAMS})
    seg = np.asarray(seg, dtype=np.float64)
    if seg.ndim == 2:
        seg = seg[None]
    indicator = seg[0]
    pad = 2
    seg_pad = _pad(seg, pad)
    cf_pad = _pad(np.asarray(crossfield, np.float64), pad, "edge")
    if p["init_method"] == "marching_squares":
        graph = contours_to_graph(compute_init_contours(seg_pad[0], data_level))
    elif p["init_method"] == "skeleton":
        graph = compute_skeleton_graph(seg_pad, data_level, float(p["spur_length"]))
    else:
        raise ValueError(f"Unknown ASM init_method {p['init_method']!r}")
    if not graph.paths:
        return []
    ind_t = torch.as_tensor(seg_pad[0], dtype=torch.float32, device=device)
    cf_t = torch.as_tensor(cf_pad, dtype=torch.float32, device=device)
    with torch.enable_grad():
        new_pos = asm_optimize(
            graph,
            ind_t,
            cf_t,
            data_level,
            p["lr"],
            p["gamma"],
            p["step_thresholds"],
            p["data"],
            p["crossfield_coefs"],
            p["length"],
        )
    return assemble_polygons(
        graph.polylines(new_pos), indicator, pad, cf_pad, tolerance, min_area, seg_threshold,
        bool(p["pre_simplify"]), snap_corner_max_shift,
    )


# ----------------------------------------------------------------------------- #
_METHODS = {"simple": polygonize_simple, "acm": polygonize_acm, "asm": polygonize_asm}


@POSTPROCESSORS.register("ffl_polygonizer")
class FFLPolygonizer:
    """Polygonize an interior map [H, W] or segmentation channels [C, H, W].

    Channel zero is the interior probability. ASM derives edges from the interior
    gradient when no predicted edge channel is available.

    Args:
        method: ``"simple"``, ``"acm"`` or ``"asm"``.
        data_level: iso-level of the interior map (official ``data_level``).
        tolerance: Douglas-Peucker tolerance in pixels.
        min_area: polygons with area ``<= min_area`` are dropped.
        seg_threshold: polygons whose mean interior probability is ``<= seg_threshold`` are dropped.
        **params: method-specific parameters (see :data:`DEFAULT_ACM_PARAMS`,
            :data:`DEFAULT_ASM_PARAMS`).
    """

    def __init__(
        self,
        method: str = "simple",
        data_level: float = 0.5,
        tolerance: float = 1.0,
        min_area: float = 10.0,
        seg_threshold: float = 0.5,
        device: str = "cpu",
        **params: Any,
    ) -> None:
        if method not in _METHODS:
            raise ValueError(f"Unknown FFL polygonize method {method!r}; choose from {sorted(_METHODS)}")
        self.method = method
        self.kwargs = dict(
            data_level=data_level, tolerance=tolerance, min_area=min_area, seg_threshold=seg_threshold, **params
        )
        if method != "simple":
            self.kwargs["device"] = device

    def __call__(self, seg: np.ndarray, crossfield: Optional[np.ndarray] = None) -> List[PolyScore]:
        seg = np.asarray(seg, dtype=np.float64)
        if seg.ndim not in (2, 3) or (seg.ndim == 3 and not seg.shape[0]):
            raise ValueError("Expected interior [H, W] or segmentation [C, H, W] with C >= 1")
        cf = None if crossfield is None else np.asarray(crossfield, dtype=np.float64)
        return _METHODS[self.method](seg, cf, **self.kwargs)


def polygonize(seg: np.ndarray, crossfield: Optional[np.ndarray] = None, method: str = "simple", **kwargs: Any) -> List[PolyScore]:
    """Functional shortcut for :class:`FFLPolygonizer`."""
    return FFLPolygonizer(method, **kwargs)(seg, crossfield)


__all__ = [
    "DEFAULT_ACM_PARAMS",
    "DEFAULT_ASM_PARAMS",
    "compute_init_contours",
    "split_polylines_corner",
    "compute_geom_prob",
    "bilinear_interpolate",
    "assemble_polygons",
    "polygonize_simple",
    "acm_optimize",
    "polygonize_acm",
    "SkeletonGraph",
    "skeleton_to_graph",
    "prune_spurs",
    "contours_to_graph",
    "compute_skeleton_graph",
    "asm_optimize",
    "polygonize_asm",
    "FFLPolygonizer",
    "polygonize",
]
