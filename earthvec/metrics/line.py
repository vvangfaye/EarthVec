"""Line / road-network metrics.

All functions accept a :class:`VectorCollection` (``LineFeature`` / ``GraphFeature``), a single
feature, a list of shapely lines or a ``(nodes, edges)`` tuple, in *pixel* (or any metric)
units.

* :func:`buffer_f1` – length-based precision / recall / F1 and buffer IoU with a tolerance.
* :func:`topo_metric` – TOPO precision / recall / F1 (Biagioni & Eriksson 2012; as used by
  Sat2Graph / RNGDet): marbles (GT) and holes (prediction) sampled on local sub-graphs
  reached from matched seed points, matched one-to-one within a radius.
* :func:`apls` – Average Path Length Similarity (SpaceNet): control points are inserted on
  both graphs, snapped onto the other graph, and shortest-path lengths between all control
  pairs are compared symmetrically.
* :func:`chamfer_distance`, :func:`hausdorff_distance` – point-set distances of the densified
  geometry.
* :class:`LineMetrics` (registered as ``"line"``) – all of the above with accumulation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from earthvec.core.registry import METRICS
from earthvec.postprocess.line_extract import (
    compact_graph,
    densify_graph,
    graph_to_polylines,
    resample_polyline,
    vectors_to_graph,
    vectors_to_lines,
)

Graph = Tuple[np.ndarray, np.ndarray]


# ============================================================================ #
# input conversion
# ============================================================================ #
def _graph(x: Any, endpoint_tol: float = 0.05) -> Graph:
    if isinstance(x, tuple) and len(x) == 2:
        return compact_graph(np.asarray(x[0], dtype=np.float64), np.asarray(x[1], dtype=np.int64))
    return vectors_to_graph(x, endpoint_tol=endpoint_tol)


def _lines(x: Any) -> List[np.ndarray]:
    if isinstance(x, tuple) and len(x) == 2:
        return graph_to_polylines(*x)
    return vectors_to_lines(x)


def _multiline(x: Any):
    from shapely.geometry import MultiLineString

    lines = _lines(x)
    return MultiLineString([l for l in lines if len(l) >= 2]) if lines else MultiLineString()


def _points(x: Any, spacing: float) -> np.ndarray:
    pts = [resample_polyline(l, spacing) for l in _lines(x)]
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 2))


# ============================================================================ #
# geometric metrics
# ============================================================================ #
def buffer_f1(pred: Any, gt: Any, tolerance: float = 3.0) -> Dict[str, float]:
    """Length-based precision / recall / F1 and buffer IoU at ``tolerance``.

    precision = |pred ∩ buffer(gt)| / |pred|, recall = |gt ∩ buffer(pred)| / |gt|,
    iou = area(buffer(pred) ∩ buffer(gt)) / area(buffer(pred) ∪ buffer(gt)).
    Raw lengths/areas are returned too (``*_len`` / ``*_area``) for micro-averaging.
    """
    P, G = _multiline(pred), _multiline(gt)
    lp, lg = float(P.length), float(G.length)
    if lp == 0 and lg == 0:
        return dict(precision=1.0, recall=1.0, f1=1.0, iou=1.0, tp_pred_len=0.0, pred_len=0.0, tp_gt_len=0.0, gt_len=0.0, inter_area=0.0, union_area=0.0)
    bp = P.buffer(tolerance) if lp > 0 else None
    bg = G.buffer(tolerance) if lg > 0 else None
    tp_p = float(P.intersection(bg).length) if (bg is not None and lp > 0) else 0.0
    tp_g = float(G.intersection(bp).length) if (bp is not None and lg > 0) else 0.0
    precision = tp_p / lp if lp > 0 else 0.0
    recall = tp_g / lg if lg > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    if bp is not None and bg is not None:
        inter, union = float(bp.intersection(bg).area), float(bp.union(bg).area)
    else:
        inter, union = 0.0, float((bp or bg).area)
    iou = inter / union if union > 0 else 0.0
    return dict(
        precision=precision, recall=recall, f1=f1, iou=iou,
        tp_pred_len=tp_p, pred_len=lp, tp_gt_len=tp_g, gt_len=lg, inter_area=inter, union_area=union,
    )


def _nn_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return cKDTree(b).query(a)[0]


def chamfer_distance(pred: Any, gt: Any, spacing: float = 1.0) -> float:
    """Symmetric mean nearest-neighbour distance of the geometries densified every ``spacing``."""
    p, g = _points(pred, spacing), _points(gt, spacing)
    if len(p) == 0 and len(g) == 0:
        return 0.0
    if len(p) == 0 or len(g) == 0:
        return math.inf
    return float(0.5 * (_nn_dists(p, g).mean() + _nn_dists(g, p).mean()))


def hausdorff_distance(pred: Any, gt: Any, spacing: float = 1.0) -> float:
    """Symmetric Hausdorff distance of the geometries densified every ``spacing``."""
    p, g = _points(pred, spacing), _points(gt, spacing)
    if len(p) == 0 and len(g) == 0:
        return 0.0
    if len(p) == 0 or len(g) == 0:
        return math.inf
    return float(max(_nn_dists(p, g).max(), _nn_dists(g, p).max()))


# ============================================================================ #
# graph helpers
# ============================================================================ #
def _csr(nodes: np.ndarray, edges: np.ndarray):
    from scipy.sparse import csr_matrix

    n = len(nodes)
    if len(edges) == 0:
        return csr_matrix((n, n))
    w = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
    w = np.maximum(w, 1e-9)  # zero weights would be treated as missing edges
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    return csr_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n))


def _dijkstra(csr, sources: Sequence[int], limit: float = np.inf) -> np.ndarray:
    from scipy.sparse.csgraph import dijkstra

    if len(sources) == 0:
        return np.zeros((0, csr.shape[0]))
    return dijkstra(csr, directed=False, indices=np.asarray(sources, dtype=np.int64), limit=limit)


# ============================================================================ #
# TOPO
# ============================================================================ #
def topo_metric(
    pred_graph: Any,
    gt_graph: Any,
    interval: float = 5.0,
    match_radius: float = 10.0,
    propagation_distance: float = 300.0,
    seed_radius: Optional[float] = None,
    n_seeds: int = 100,
    seed: int = 0,
) -> Dict[str, float]:
    """TOPO precision / recall / F1.

    Both graphs are densified every ``interval``. From ``n_seeds`` random GT seed vertices the
    nearest prediction vertex within ``seed_radius`` (default ``match_radius``) is found; GT
    *marbles* and predicted *holes* are the vertices reachable within
    ``propagation_distance`` along each graph. Marbles and holes are matched one-to-one
    (Hungarian) within ``match_radius``. Unmatched seeds count all their marbles as missed.
    precision = Σmatched / Σholes, recall = Σmatched / Σmarbles.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree

    gn, ge = densify_graph(*_graph(gt_graph), interval)
    pn, pe = densify_graph(*_graph(pred_graph), interval)
    zero = dict(precision=0.0, recall=0.0, f1=0.0, matched=0.0, holes=0.0, marbles=0.0)
    if len(ge) == 0 and len(pe) == 0:
        return dict(zero, precision=1.0, recall=1.0, f1=1.0)
    if len(ge) == 0 or len(pe) == 0:
        return zero
    seed_radius = match_radius if seed_radius is None else seed_radius
    rng = np.random.default_rng(seed)
    seeds = rng.choice(len(gn), size=min(n_seeds, len(gn)), replace=False)
    g_csr, p_csr = _csr(gn, ge), _csr(pn, pe)
    ptree = cKDTree(pn)
    dist_s, near = ptree.query(gn[seeds])
    g_d = _dijkstra(g_csr, seeds, propagation_distance)
    ok = dist_s <= seed_radius
    p_d = _dijkstra(p_csr, near[ok], propagation_distance)
    matched = holes = marbles = 0.0
    k = 0
    for i in range(len(seeds)):
        marb = np.flatnonzero(np.isfinite(g_d[i]))
        marbles += len(marb)
        if not ok[i]:
            continue
        hole = np.flatnonzero(np.isfinite(p_d[k]))
        k += 1
        holes += len(hole)
        if len(marb) == 0 or len(hole) == 0:
            continue
        d = np.linalg.norm(gn[marb][:, None] - pn[hole][None], axis=2)
        big = 1e6
        r, c = linear_sum_assignment(np.where(d <= match_radius, d, big))
        matched += float((d[r, c] <= match_radius).sum())
    precision = matched / holes if holes > 0 else 0.0
    recall = matched / marbles if marbles > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return dict(precision=precision, recall=recall, f1=f1, matched=matched, holes=holes, marbles=marbles)


# ============================================================================ #
# APLS
# ============================================================================ #
def _project_onto_graph(
    points: np.ndarray,
    nodes: np.ndarray,
    edges: np.ndarray,
    max_dist: float,
    tangents: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest edge / parameter / distance of every point (chunked, vectorised)."""
    a, b = nodes[edges[:, 0]], nodes[edges[:, 1]]
    ab = b - a
    den = np.maximum((ab**2).sum(1), 1e-18)
    u_ab = ab / np.sqrt(den)[:, None]
    best_e = np.full(len(points), -1, dtype=np.int64)
    best_t = np.zeros(len(points))
    best_d = np.full(len(points), np.inf)
    chunk = max(1, 2_000_000 // max(len(edges), 1))
    for s in range(0, len(points), chunk):
        p = points[s : s + chunk]
        t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(2) / den[None], 0, 1)
        proj = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(p[:, None] - proj, axis=2)
        if tangents is not None:
            # Tiny tangent-alignment tie-breaker keeps overpass decks separated when distances tie.
            tc = tangents[s : s + chunk]
            align = np.abs((tc[:, None] * u_ab[None]).sum(2))
            k = (d - 1e-4 * align).argmin(1)
        else:
            k = d.argmin(1)
        idx = np.arange(len(p))
        best_e[s : s + chunk], best_t[s : s + chunk], best_d[s : s + chunk] = k, t[idx, k], d[idx, k]
    best_e[best_d > max_dist] = -1
    return best_e, best_t, best_d


def _node_tangents(nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Unit tangent vector for degree-2 vertices (zeros elsewhere) for overpass tie-breaking."""
    tangents = np.zeros((len(nodes), 2), dtype=np.float64)
    if len(edges) == 0:
        return tangents
    adj: List[List[int]] = [[] for _ in range(len(nodes))]
    for i, j in edges.tolist():
        adj[i].append(j)
        adj[j].append(i)
    for u, nbs in enumerate(adj):
        if len(nbs) == 2:
            v = nodes[nbs[1]] - nodes[nbs[0]]
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                tangents[u] = v / n
    return tangents


def _insert_points(
    nodes: np.ndarray,
    edges: np.ndarray,
    pts: np.ndarray,
    max_dist: float,
    tangents: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snap ``pts`` onto the graph (within ``max_dist``) inserting new nodes.

    Returns ``(nodes, edges, mapping)`` where ``mapping[i]`` is the node index of point ``i``
    (``-1`` when farther than ``max_dist``).
    """
    mapping = -np.ones(len(pts), dtype=np.int64)
    if len(edges) == 0 or len(pts) == 0:
        return nodes, edges, mapping
    e_idx, t, _ = _project_onto_graph(pts, nodes, edges, max_dist, tangents=tangents)
    new_nodes = [nodes]
    n_next = len(nodes)
    keep_edge = np.ones(len(edges), dtype=bool)
    extra_edges: List[Tuple[int, int]] = []
    for k in np.unique(e_idx[e_idx >= 0]).tolist():
        i, j = int(edges[k, 0]), int(edges[k, 1])
        sel = np.flatnonzero(e_idx == k)
        L = float(np.linalg.norm(nodes[j] - nodes[i]))
        order = sel[np.argsort(t[sel])]
        chain = [i]
        last_t = 0.0
        for q in order.tolist():
            tq = float(t[q])
            if tq * L < 1e-6:
                mapping[q] = i
                continue
            if (1 - tq) * L < 1e-6:
                mapping[q] = j
                continue
            if chain[-1] >= len(nodes) and (tq - last_t) * L < 1e-6:
                mapping[q] = chain[-1]
                continue
            new_nodes.append((nodes[i] + tq * (nodes[j] - nodes[i]))[None])
            chain.append(n_next)
            mapping[q] = n_next
            n_next += 1
            last_t = tq
        chain.append(j)
        if len(chain) > 2:
            keep_edge[k] = False
            extra_edges.extend(zip(chain[:-1], chain[1:]))
    all_nodes = np.concatenate(new_nodes, axis=0)
    all_edges = np.concatenate([edges[keep_edge], np.asarray(extra_edges, dtype=np.int64).reshape(-1, 2)], axis=0)
    return all_nodes, all_edges, mapping


def _apls_one_way(
    src: Graph, dst: Graph, control_spacing: float, snap_radius: float, max_control_nodes: int, rng: np.random.Generator
) -> float:
    sn, se = densify_graph(*src, control_spacing)
    if len(se) == 0:
        return 1.0
    dn, de = dst
    ctrl = np.arange(len(sn))
    if len(ctrl) > max_control_nodes:
        ctrl = np.sort(rng.choice(ctrl, size=max_control_nodes, replace=False))
    tangents = _node_tangents(sn, se)[ctrl]
    dn2, de2, mapping = _insert_points(dn, de, sn[ctrl], snap_radius, tangents=tangents)
    s_d = _dijkstra(_csr(sn, se), ctrl)[:, ctrl]  # [C, C]
    valid_src = mapping >= 0
    d_d = np.full_like(s_d, np.inf)
    if valid_src.any():
        uniq, inv = np.unique(mapping[valid_src], return_inverse=True)
        dd = _dijkstra(_csr(dn2, de2), uniq)  # [U, N2]
        rows = np.flatnonzero(valid_src)
        sub = dd[inv]  # rows for valid sources
        cols_valid = mapping >= 0
        d_tmp = np.full((len(rows), len(ctrl)), np.inf)
        d_tmp[:, cols_valid] = sub[:, mapping[cols_valid]]
        d_d[rows] = d_tmp
    C = len(ctrl)
    iu = np.triu_indices(C, k=1)
    ls, ld = s_d[iu], d_d[iu]
    pair_ok = np.isfinite(ls) & (ls > 1e-9)
    if not pair_ok.any():
        return 1.0
    ls, ld = ls[pair_ok], ld[pair_ok]
    score = np.where(np.isfinite(ld), 1.0 - np.minimum(1.0, np.abs(ls - ld) / ls), 0.0)
    return float(score.mean())


def apls(
    pred_graph: Any,
    gt_graph: Any,
    control_spacing: float = 50.0,
    snap_radius: float = 8.0,
    max_control_nodes: int = 500,
    seed: int = 0,
) -> Dict[str, float]:
    """Average Path Length Similarity (SpaceNet).

    For each direction (GT onto prediction and prediction onto GT), control points are placed
    at junctions / end points and every ``control_spacing`` along the source graph, snapped
    onto the target graph within ``snap_radius`` (inserted as new nodes), and for every pair
    of control points the shortest-path lengths are compared:
    ``1 - min(1, |L_src - L_dst| / L_src)`` (0 if the snapped path does not exist). Only
    pairs connected in the source graph are scored. ``apls`` is the harmonic mean of both
    directions.
    """
    g, p = _graph(gt_graph), _graph(pred_graph)
    if len(g[1]) == 0 and len(p[1]) == 0:
        return dict(apls=1.0, apls_gt_onto_pred=1.0, apls_pred_onto_gt=1.0)
    if len(g[1]) == 0 or len(p[1]) == 0:
        return dict(apls=0.0, apls_gt_onto_pred=0.0, apls_pred_onto_gt=0.0)
    rng = np.random.default_rng(seed)
    a = _apls_one_way(g, p, control_spacing, snap_radius, max_control_nodes, rng)
    b = _apls_one_way(p, g, control_spacing, snap_radius, max_control_nodes, rng)
    h = 2 * a * b / (a + b) if a + b > 0 else 0.0
    return dict(apls=h, apls_gt_onto_pred=a, apls_pred_onto_gt=b)


# ============================================================================ #
# evaluator
# ============================================================================ #
@METRICS.register("line")
class LineMetrics:
    """Compute buffer P/R/F1/IoU, TOPO, APLS, Chamfer and Hausdorff for line predictions.

    Call it on a single ``(pred, gt)`` pair to get a dict, or accumulate with
    :meth:`update` and read :meth:`compute` (buffer / TOPO are micro-averaged over lengths /
    counts; APLS, Chamfer and Hausdorff are averaged per sample).
    """

    def __init__(
        self,
        buffer_tolerance: float = 3.0,
        compute_topo: bool = True,
        compute_apls: bool = True,
        compute_distances: bool = True,
        distance_spacing: float = 1.0,
        topo_kwargs: Optional[Dict[str, Any]] = None,
        apls_kwargs: Optional[Dict[str, Any]] = None,
        endpoint_tol: float = 0.05,
        metrics: Optional[Sequence[str]] = None,
    ) -> None:
        self.buffer_tolerance = buffer_tolerance
        if metrics is not None:  # e.g. ["buffer", "topo", "apls", "chamfer", "hausdorff"]
            names = {m.lower() for m in metrics}
            compute_topo = any(n.startswith("topo") for n in names)
            compute_apls = any(n.startswith("apls") for n in names)
            compute_distances = bool(names & {"chamfer", "hausdorff", "distances"})
        self.compute_topo = compute_topo
        self.compute_apls = compute_apls
        self.compute_distances = compute_distances
        self.distance_spacing = distance_spacing
        self.topo_kwargs = dict(topo_kwargs or {})
        self.apls_kwargs = dict(apls_kwargs or {})
        self.endpoint_tol = endpoint_tol
        self.reset()

    def reset(self) -> None:
        self._sums: Dict[str, float] = {}
        self._per_sample: Dict[str, List[float]] = {}
        self.num_samples = 0

    def __call__(self, pred: Any, gt: Any) -> Dict[str, float]:
        pg, gg = _graph(pred, self.endpoint_tol), _graph(gt, self.endpoint_tol)
        out: Dict[str, float] = {}
        bf = buffer_f1(pg, gg, self.buffer_tolerance)
        out.update({f"buffer_{k}": v for k, v in bf.items()})
        if self.compute_topo:
            tp = topo_metric(pg, gg, **self.topo_kwargs)
            out.update({f"topo_{k}": v for k, v in tp.items()})
        if self.compute_apls:
            out.update(apls(pg, gg, **self.apls_kwargs))
        if self.compute_distances:
            out["chamfer"] = chamfer_distance(pg, gg, self.distance_spacing)
            out["hausdorff"] = hausdorff_distance(pg, gg, self.distance_spacing)
        return out

    def update(self, pred: Any, gt: Any, image_id: Any = None, **kwargs: Any) -> Dict[str, float]:
        """Accumulate one sample (or lists of samples). Returns the last sample's metrics."""
        if isinstance(pred, (list, tuple)) and isinstance(gt, (list, tuple)) and len(pred) == len(gt) and not (
            isinstance(pred, tuple) and len(pred) == 2 and isinstance(pred[0], np.ndarray)
        ):
            res: Dict[str, float] = {}
            for p, g in zip(pred, gt):
                res = self.update(p, g)
            return res
        res = self(pred, gt)
        self.num_samples += 1
        for k, v in res.items():
            self._sums[k] = self._sums.get(k, 0.0) + float(v)
            self._per_sample.setdefault(k, []).append(float(v))
        return res

    def compute(self, metrics: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Aggregated metrics; ``metrics`` optionally filters keys by prefix (e.g. ``["apls"]``)."""
        out = self._compute_all()
        if metrics:
            pre = tuple(m.lower() for m in metrics)
            out = {k: v for k, v in out.items() if k.startswith(pre)}
        return out

    def _compute_all(self) -> Dict[str, float]:
        s = self._sums
        out: Dict[str, float] = {}
        if not self.num_samples:
            return out
        pred_len = s.get("buffer_pred_len", 0.0)
        gt_len = s.get("buffer_gt_len", 0.0)
        if pred_len == 0 and gt_len == 0:
            out["buffer_precision"] = out["buffer_recall"] = out["buffer_f1"] = out["buffer_iou"] = 1.0
        else:
            p = s["buffer_tp_pred_len"] / pred_len if pred_len > 0 else 0.0
            r = s["buffer_tp_gt_len"] / gt_len if gt_len > 0 else 0.0
            out["buffer_precision"], out["buffer_recall"] = p, r
            out["buffer_f1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
            out["buffer_iou"] = (
                s["buffer_inter_area"] / s["buffer_union_area"] if s.get("buffer_union_area", 0) > 0 else 0.0
            )
        if self.compute_topo:
            holes, marbles = s.get("topo_holes", 0.0), s.get("topo_marbles", 0.0)
            if holes == 0 and marbles == 0 and pred_len == 0 and gt_len == 0:
                out["topo_precision"] = out["topo_recall"] = out["topo_f1"] = 1.0
            else:
                tp = s["topo_matched"] / holes if holes > 0 else 0.0
                tr = s["topo_matched"] / marbles if marbles > 0 else 0.0
                out["topo_precision"], out["topo_recall"] = tp, tr
                out["topo_f1"] = 2 * tp * tr / (tp + tr) if tp + tr > 0 else 0.0
        for k in ("apls", "apls_gt_onto_pred", "apls_pred_onto_gt", "chamfer", "hausdorff"):
            vals = [v for v in self._per_sample.get(k, []) if math.isfinite(v)]
            if k in self._per_sample:
                out[k] = float(np.mean(vals)) if vals else math.inf
        return out


__all__ = [
    "buffer_f1",
    "topo_metric",
    "apls",
    "chamfer_distance",
    "hausdorff_distance",
    "LineMetrics",
]
