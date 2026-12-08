"""Line / road-network graph extraction and topology-aware graph post-processing.

All coordinates follow the EarthVec pixel convention: ``(x, y) = (col, row)`` with pixel
centres at ``+0.5``. A graph is represented by ``nodes: float[N, 2]`` and
``edges: int[E, 2]`` (undirected, node indices).

Main entry points
-----------------
* :func:`graph_to_polylines` / :func:`graph_to_paths` – split a graph into polylines between
  nodes of degree != 2 (pure cycles are returned as closed polylines).
* :func:`skeleton_to_graph` – one-pixel-wide skeleton -> dense graph (8-connectivity).
* :func:`prune_spurs`, :func:`remove_small_components`, :func:`merge_degree2`,
  :func:`snap_endpoints`, :func:`bridge_gaps`, :func:`simplify_graph` – graph clean-up.
* :class:`CenterlineExtractor` – probability map (+ direction field, junction heatmap)
  -> :class:`~earthvec.core.structures.VectorCollection` of a road graph.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from earthvec.core.registry import POSTPROCESSORS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection

Graph = Tuple[np.ndarray, np.ndarray]


# ============================================================================ #
# basic graph helpers
# ============================================================================ #
def _as_graph(nodes: Any, edges: Any) -> Graph:
    n = np.asarray(nodes, dtype=np.float64).reshape(-1, 2)
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return n, e


def clean_edges(edges: np.ndarray) -> np.ndarray:
    """Remove self loops and duplicate undirected edges (returns sorted ``(i<j)`` pairs)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(e) == 0:
        return e
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0).reshape(-1, 2)


def compact_graph(nodes: np.ndarray, edges: np.ndarray, keep_isolated: bool = False) -> Graph:
    """Clean edges and drop nodes that are not referenced by any edge."""
    nodes, edges = _as_graph(nodes, edges)
    edges = clean_edges(edges)
    if keep_isolated:
        return nodes, edges
    used = np.zeros(len(nodes), dtype=bool)
    if len(edges):
        used[edges.ravel()] = True
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    return nodes[used].copy(), remap[edges].reshape(-1, 2)


def node_degrees(num_nodes: int, edges: np.ndarray) -> np.ndarray:
    """Degree of every node (edges are assumed clean)."""
    deg = np.zeros(num_nodes, dtype=np.int64)
    if len(edges):
        np.add.at(deg, np.asarray(edges).ravel(), 1)
    return deg


def _adjacency(num_nodes: int, edges: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Adjacency lists of ``(neighbour, edge_id)``."""
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(num_nodes)]
    for k, (i, j) in enumerate(np.asarray(edges).tolist()):
        adj[i].append((j, k))
        adj[j].append((i, k))
    return adj


def graph_length(nodes: np.ndarray, edges: np.ndarray) -> float:
    """Total edge length."""
    nodes, edges = _as_graph(nodes, edges)
    if len(edges) == 0:
        return 0.0
    return float(np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1).sum())


def polyline_length(pts: np.ndarray) -> float:
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def graph_to_paths(num_nodes: int, edges: np.ndarray) -> List[List[int]]:
    """Decompose a graph into node-index paths between nodes of degree != 2.

    Every (clean) edge belongs to exactly one path. Pure cycles made only of degree-2 nodes
    are returned as closed paths (``path[0] == path[-1]``). Edges must be clean (see
    :func:`clean_edges`).
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    adj = _adjacency(num_nodes, edges)
    deg = np.array([len(a) for a in adj], dtype=np.int64)
    visited = np.zeros(len(edges), dtype=bool)
    paths: List[List[int]] = []

    def walk(start: int, nb: int, eid: int) -> List[int]:
        visited[eid] = True
        path = [start, nb]
        cur = nb
        while deg[cur] == 2 and cur != start:
            nxt = None
            for n2, e2 in adj[cur]:
                if not visited[e2]:
                    nxt = (n2, e2)
                    break
            if nxt is None:
                break
            visited[nxt[1]] = True
            cur = nxt[0]
            path.append(cur)
        return path

    for s in range(num_nodes):
        if deg[s] == 2 or deg[s] == 0:
            continue
        for nb, eid in adj[s]:
            if not visited[eid]:
                paths.append(walk(s, nb, eid))
    # remaining edges form isolated cycles of degree-2 nodes
    for eid in range(len(edges)):
        if not visited[eid]:
            a, b = int(edges[eid, 0]), int(edges[eid, 1])
            paths.append(walk(a, b, eid))
    return paths


def graph_to_polylines(nodes: np.ndarray, edges: np.ndarray) -> List[np.ndarray]:
    """Split a graph into polylines (``(K, 2)`` arrays) between nodes of degree != 2.

    Cycles composed only of degree-2 nodes are returned as closed polylines (first point ==
    last point). Self loops and duplicate edges are ignored.
    """
    nodes, edges = _as_graph(nodes, edges)
    edges = clean_edges(edges)
    if len(edges) == 0:
        return []
    return [nodes[p].copy() for p in graph_to_paths(len(nodes), edges)]


def _rebuild_from_paths(nodes: np.ndarray, paths: Sequence[Sequence[int]]) -> Graph:
    edges = []
    for p in paths:
        edges.extend(zip(p[:-1], p[1:]))
    return compact_graph(nodes, np.asarray(edges, dtype=np.int64).reshape(-1, 2))


def connected_components(num_nodes: int, edges: np.ndarray) -> Tuple[int, np.ndarray]:
    """Connected component labels (``(n_components, labels[N])``)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as _cc

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if num_nodes == 0:
        return 0, np.zeros(0, dtype=np.int64)
    m = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(num_nodes, num_nodes)
    )
    n, labels = _cc(m, directed=False)
    return int(n), labels.astype(np.int64)


def _dijkstra(adj_w: List[List[Tuple[int, float]]], source: int, cutoff: float = math.inf) -> Dict[int, float]:
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        for v, w in adj_w[u]:
            nd = d + w
            if nd <= cutoff and nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def _weighted_adjacency(nodes: np.ndarray, edges: np.ndarray) -> List[List[Tuple[int, float]]]:
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(len(nodes))]
    if len(edges):
        lens = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
        for (i, j), w in zip(edges.tolist(), lens.tolist()):
            adj[i].append((j, w))
            adj[j].append((i, w))
    return adj


# ============================================================================ #
# conversions
# ============================================================================ #
def resample_polyline(pts: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a polyline with (approximately) uniform ``spacing`` keeping both end points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return pts[[0, -1]].copy()
    n = max(1, int(math.ceil(total / max(spacing, 1e-9) - 1e-9)))
    t = np.linspace(0.0, total, n + 1)
    x = np.interp(t, cum, pts[:, 0])
    y = np.interp(t, cum, pts[:, 1])
    out = np.stack([x, y], axis=1)
    out[0], out[-1] = pts[0], pts[-1]
    return out


def densify_graph(nodes: np.ndarray, edges: np.ndarray, spacing: float) -> Graph:
    """Resample every path of the graph every ``spacing`` pixels.

    Junctions and end points (degree != 2) are kept exactly; degree-2 nodes are replaced
    by uniformly spaced points.
    """
    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0:
        return nodes, edges
    paths = graph_to_paths(len(nodes), edges)
    out_nodes: List[np.ndarray] = [nodes]
    out_edges: List[Tuple[int, int]] = []
    nxt = len(nodes)
    for p in paths:
        pts = resample_polyline(nodes[p], spacing)
        closed = p[0] == p[-1]
        if closed and len(pts) < 4:
            pts = resample_polyline(nodes[p], polyline_length(nodes[p]) / 3.0)
        mids = pts[1:-1]
        ids = [p[0]] + list(range(nxt, nxt + len(mids))) + [p[-1]]
        nxt += len(mids)
        if len(mids):
            out_nodes.append(mids)
        out_edges.extend(zip(ids[:-1], ids[1:]))
    allnodes = np.concatenate(out_nodes, axis=0)
    return compact_graph(allnodes, np.asarray(out_edges, dtype=np.int64))


def vectors_to_lines(vectors: Any) -> List[np.ndarray]:
    """Collect polylines (``(K, 2)`` arrays) from features, collections or geometries."""
    out: List[np.ndarray] = []
    for item in _iter_items(vectors):
        if isinstance(item, GraphFeature):
            out.extend(graph_to_polylines(item.nodes, item.edges))
        else:
            geom = getattr(item, "geometry", item)
            parts = getattr(geom, "geoms", [geom])
            for g in parts:
                if g.is_empty:
                    continue
                if g.geom_type == "LineString":
                    out.append(np.asarray(g.coords, dtype=np.float64)[:, :2])
                elif g.geom_type in ("Polygon", "LinearRing"):
                    continue
    return [o for o in out if len(o) >= 2]


def _iter_items(vectors: Any) -> Iterable[Any]:
    if vectors is None:
        return []
    if isinstance(vectors, VectorCollection):
        return list(vectors.features)
    if isinstance(vectors, (GraphFeature, LineFeature)) or hasattr(vectors, "geom_type"):
        return [vectors]
    return list(vectors)


def _node_endpoints(polylines: List[np.ndarray], tol: float) -> List[np.ndarray]:
    """Insert line end points lying (within ``tol``) on another line as vertices of that line.

    This connects un-noded T-junctions without connecting crossings (bridges / overpasses).
    """
    import shapely
    from shapely.geometry import LineString, Point

    lines = [LineString(p) for p in polylines]
    tree = shapely.STRtree(lines)
    inserts: Dict[int, List[Tuple[float, np.ndarray]]] = {}
    for i, p in enumerate(polylines):
        for pt in (p[0], p[-1]):
            P = Point(pt)
            for j in tree.query(P.buffer(tol)).tolist():
                if j == i or lines[j].distance(P) > tol:
                    continue
                if np.min(np.linalg.norm(polylines[j] - pt, axis=1)) <= tol:
                    continue  # already a vertex
                inserts.setdefault(j, []).append((float(lines[j].project(P)), np.asarray(pt, dtype=np.float64)))
    if not inserts:
        return polylines
    out = list(polylines)
    for j, items in inserts.items():
        p = polylines[j]
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        keys = [(float(c), 0, k) for k, c in enumerate(cum)] + [(s, 1, k) for k, (s, _) in enumerate(items)]
        keys.sort()
        out[j] = np.asarray([p[k] if kind == 0 else items[k][1] for _, kind, k in keys], dtype=np.float64)
    return out


def vectors_to_graph(
    vectors: Any, snap_tol: float = 1e-3, planarize: bool = False, endpoint_tol: float = 0.0
) -> Graph:
    """Merge all line / graph features into a single graph ``(nodes, edges)``.

    Vertices closer than ``snap_tol`` (grid rounding) are merged so that lines sharing a
    junction vertex become connected. ``endpoint_tol > 0`` also connects line end points that
    lie on the interior of another line (un-noded T-junctions) while leaving crossings
    untouched; ``planarize=True`` splits lines at *every* mutual intersection (use only when
    crossings are true junctions). ``vectors`` may also be a ``(nodes, edges)`` tuple.
    """
    if isinstance(vectors, tuple) and len(vectors) == 2 and isinstance(vectors[0], np.ndarray):
        return compact_graph(*vectors)
    polylines = vectors_to_lines(vectors)
    if planarize and polylines:
        import shapely
        from shapely.geometry import MultiLineString

        merged = shapely.unary_union(MultiLineString([p for p in polylines]))
        polylines = [np.asarray(g.coords)[:, :2] for g in getattr(merged, "geoms", [merged]) if not g.is_empty]
    elif endpoint_tol > 0 and len(polylines) > 1:
        polylines = _node_endpoints(polylines, endpoint_tol)
    scale = 1.0 / max(snap_tol, 1e-12)
    lookup: Dict[Tuple[int, int], int] = {}
    coords: List[Tuple[float, float]] = []
    edges: List[Tuple[int, int]] = []
    for pl in polylines:
        prev = -1
        for x, y in pl.tolist():
            key = (int(round(x * scale)), int(round(y * scale)))
            idx = lookup.get(key)
            if idx is None:
                idx = len(coords)
                lookup[key] = idx
                coords.append((x, y))
            if prev >= 0 and prev != idx:
                edges.append((prev, idx))
            prev = idx
    return compact_graph(np.asarray(coords, dtype=np.float64).reshape(-1, 2), np.asarray(edges, dtype=np.int64).reshape(-1, 2))


# ============================================================================ #
# skeleton -> graph
# ============================================================================ #
def skeleton_to_graph(skeleton: np.ndarray) -> Graph:
    """Convert a one-pixel-wide skeleton into a dense graph (8-connectivity).

    * pixels with != 2 skeleton neighbours (end points, junctions) are *node pixels*;
      8-connected clusters of node pixels are merged into one node at their centroid;
    * chains of 2-neighbour pixels become sequences of degree-2 nodes (one per pixel);
    * isolated cycles are handled.

    Node coordinates are pixel centres (``col + 0.5, row + 0.5``).
    """
    from scipy import ndimage

    sk = np.pad(np.asarray(skeleton).astype(bool), 1)
    H, W = sk.shape
    k = np.ones((3, 3), dtype=np.int32)
    k[1, 1] = 0
    nb = ndimage.convolve(sk.astype(np.int32), k, mode="constant") * sk
    node_px = sk & (nb != 2)
    labels, n_lab = ndimage.label(node_px, structure=np.ones((3, 3), dtype=np.int32))

    coords: List[Tuple[float, float]] = []
    if n_lab:
        rr, cc = np.nonzero(labels)
        lab = labels[rr, cc] - 1
        cnt = np.bincount(lab, minlength=n_lab).astype(np.float64)
        cy = np.bincount(lab, weights=rr, minlength=n_lab) / cnt
        cx = np.bincount(lab, weights=cc, minlength=n_lab) / cnt
        coords = list(zip((cx - 1 + 0.5).tolist(), (cy - 1 + 0.5).tolist()))

    skf = sk.ravel()
    nodef = node_px.ravel()
    labf = labels.ravel()
    visited = np.zeros(H * W, dtype=bool)
    offs = [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1]
    edges: List[Tuple[int, int]] = []

    def px_node(q: int) -> int:
        r, c = divmod(q, W)
        coords.append((c - 1 + 0.5, r - 1 + 0.5))
        return len(coords) - 1

    def trace(start_node: int, prev: int, cur: int, stop_px: int = -1, stop_node: int = -1) -> None:
        chain: List[int] = []
        end_node = -1
        while True:
            visited[cur] = True
            chain.append(cur)
            nxt = -1
            for o in offs:
                r = cur + o
                if r != prev and skf[r]:
                    nxt = r
                    break
            if nxt < 0:  # dangling (should not happen for 2-neighbour pixels)
                break
            if nxt == stop_px:
                end_node = stop_node
                break
            if nodef[nxt]:
                end_node = int(labf[nxt]) - 1
                break
            if visited[nxt]:
                break
            prev, cur = cur, nxt
        if len(chain) == 1 and end_node == start_node:
            # Single 2-neighbour nook pixel whose two neighbours belong to the same
            # node cluster (e.g. a 4-connected 90-degree corner); do not emit a spur.
            return
        prev_node = start_node
        for q in chain:
            nid = px_node(q)
            edges.append((prev_node, nid))
            prev_node = nid
        if end_node >= 0:
            edges.append((prev_node, end_node))

    for p in np.flatnonzero(nodef).tolist():
        a = int(labf[p]) - 1
        for o in offs:
            q = p + o
            if skf[q] and not nodef[q] and not visited[q]:
                trace(a, p, q)
    # isolated cycles (only 2-neighbour pixels)
    rest = np.flatnonzero(skf & ~nodef & ~visited)
    for s in rest.tolist():
        if visited[s]:
            continue
        visited[s] = True
        sid = px_node(s)
        first = -1
        for o in offs:
            if skf[s + o]:
                first = s + o
                break
        if first < 0 or visited[first]:
            continue
        trace(sid, s, first, stop_px=s, stop_node=sid)

    nodes = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    return compact_graph(nodes, np.asarray(edges, dtype=np.int64).reshape(-1, 2))


# ============================================================================ #
# graph clean-up
# ============================================================================ #
def _edge_index(edges: np.ndarray) -> Dict[Tuple[int, int], int]:
    return {(min(i, j), max(i, j)): k for k, (i, j) in enumerate(edges.tolist())}


def prune_spurs(nodes: np.ndarray, edges: np.ndarray, min_length: float, max_iter: int = 10) -> Graph:
    """Iteratively remove short dangling branches (end point -> junction) shorter than ``min_length``.

    Spurs are removed shortest-first and a junction never loses so many branches that it
    would drop below degree 2 within one pass, so the main road is preserved.
    """
    nodes, edges = compact_graph(nodes, edges)
    if min_length <= 0:
        return nodes, edges
    for _ in range(max_iter):
        if len(edges) == 0:
            break
        deg = node_degrees(len(nodes), edges)
        paths = graph_to_paths(len(nodes), edges)
        spurs = []
        for p in paths:
            a, b = p[0], p[-1]
            if a == b:
                continue
            if deg[a] == 1 and deg[b] >= 3:
                junction = b
            elif deg[b] == 1 and deg[a] >= 3:
                junction = a
            else:
                continue
            length = polyline_length(nodes[p])
            if length < min_length:
                spurs.append((length, junction, p))
        if not spurs:
            break
        spurs.sort(key=lambda s: s[0])
        cur_deg = deg.copy()
        eidx = _edge_index(edges)
        remove = np.zeros(len(edges), dtype=bool)
        n_removed = 0
        for _, j, p in spurs:
            if cur_deg[j] < 3:
                continue
            for u, v in zip(p[:-1], p[1:]):
                remove[eidx[(min(u, v), max(u, v))]] = True
            cur_deg[j] -= 1
            n_removed += 1
        if n_removed == 0:
            break
        nodes, edges = compact_graph(nodes, edges[~remove])
    return nodes, edges


def remove_small_components(nodes: np.ndarray, edges: np.ndarray, min_length: float) -> Graph:
    """Drop connected components whose total length is below ``min_length``."""
    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0 or min_length <= 0:
        return nodes, edges
    n, lab = connected_components(len(nodes), edges)
    lens = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
    comp_len = np.bincount(lab[edges[:, 0]], weights=lens, minlength=n)
    keep = comp_len[lab[edges[:, 0]]] >= min_length
    return compact_graph(nodes, edges[keep])


def _turn_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Direction change (degrees) at ``b`` along ``a -> b -> c``."""
    v1, v2 = b - a, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def _finalise_paths(nodes: np.ndarray, paths: List[List[int]], kept: List[List[int]]) -> Graph:
    """Rebuild a graph from simplified paths, avoiding duplicate edges / degenerate cycles."""
    used: set = set()
    final: List[List[int]] = []
    for p, k in zip(paths, kept):
        k = list(k)
        closed = p[0] == p[-1]
        if closed and len(k) < 4:
            k = _closed_min_nodes(nodes, p, k)
        if len(k) == 2:
            key = (min(k[0], k[1]), max(k[0], k[1]))
            if key in used and len(p) > 2:
                # keep the interior node farthest from the chord to avoid a multi-edge
                inner = p[1:-1]
                d = _point_segment_dist(nodes[inner], nodes[k[0]], nodes[k[1]])
                k = [k[0], inner[int(np.argmax(d))], k[1]]
            used.add(key)
        for u, v in zip(k[:-1], k[1:]):
            used.add((min(u, v), max(u, v)))
        final.append(k)
    return _rebuild_from_paths(nodes, final)


def _closed_min_nodes(nodes: np.ndarray, p: List[int], k: List[int]) -> List[int]:
    """Ensure a closed path keeps at least two interior nodes (a valid triangle)."""
    inner = p[1:-1]
    if len(inner) < 2:
        return list(p)
    d0 = np.linalg.norm(nodes[inner] - nodes[p[0]], axis=1)
    i1 = int(np.argmax(d0))
    d1 = _point_segment_dist(nodes[inner], nodes[p[0]], nodes[inner[i1]])
    d1 = np.minimum(d1, _point_segment_dist(nodes[inner], nodes[inner[i1]], nodes[p[-1]]))
    d1[i1] = -1
    i2 = int(np.argmax(d1))
    a, b = sorted([i1, i2])
    return [p[0], inner[a], inner[b], p[-1]]


def merge_degree2(nodes: np.ndarray, edges: np.ndarray, max_angle_deg: Optional[float] = None) -> Graph:
    """Remove degree-2 nodes, replacing chains by direct edges.

    With ``max_angle_deg`` only nodes whose direction change is at most ``max_angle_deg``
    (i.e. nearly collinear pseudo-nodes, e.g. tile seams) are merged. Junctions and end
    points are never touched; cycles keep at least three nodes and no multi-edges are
    created.
    """
    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0:
        return nodes, edges
    paths = graph_to_paths(len(nodes), edges)
    kept: List[List[int]] = []
    for p in paths:
        if max_angle_deg is None:
            kept.append([p[0], p[-1]])
            continue
        k = [p[0]]
        for idx in range(1, len(p) - 1):
            if _turn_angle(nodes[k[-1]], nodes[p[idx]], nodes[p[idx + 1]]) > max_angle_deg:
                k.append(p[idx])
        k.append(p[-1])
        kept.append(k)
    return _finalise_paths(nodes, paths, kept)


def _point_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def douglas_peucker_indices(pts: np.ndarray, tolerance: float) -> np.ndarray:
    """Indices kept by Douglas-Peucker on an open polyline (both ends always kept)."""
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = _point_segment_dist(pts[i + 1 : j], pts[i], pts[j])
        k = int(np.argmax(d))
        if d[k] > tolerance:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return np.flatnonzero(keep)


def simplify_graph(
    nodes: np.ndarray, edges: np.ndarray, tolerance: float, preserve_topology: bool = True
) -> Graph:
    """Topology-preserving Douglas-Peucker simplification of a graph.

    Each path between nodes of degree != 2 is simplified independently, so junctions and
    end points never move. Multi-edges and degenerate cycles are avoided, and with
    ``preserve_topology`` paths whose simplification introduces new crossings are
    re-simplified with a smaller tolerance (finally kept unsimplified).
    """
    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0 or tolerance <= 0:
        return nodes, edges
    paths = graph_to_paths(len(nodes), edges)
    tols = [float(tolerance)] * len(paths)

    def simplify_one(p: List[int], tol: float) -> List[int]:
        if tol <= 0:
            return list(p)
        idx = douglas_peucker_indices(nodes[p], tol)
        return [p[i] for i in idx]

    kept = [simplify_one(p, t) for p, t in zip(paths, tols)]
    if preserve_topology and len(paths) > 1:
        for attempt in range(4):
            bad = _crossing_paths(nodes, kept)
            if not bad:
                break
            for i in bad:
                tols[i] = tols[i] / 2.0 if attempt < 2 else 0.0
                kept[i] = simplify_one(paths[i], tols[i])
    return _finalise_paths(nodes, paths, kept)


def _crossing_paths(nodes: np.ndarray, kept: List[List[int]]) -> List[int]:
    """Indices of polylines that improperly intersect another one or themselves."""
    import shapely
    from shapely.geometry import LineString, MultiPoint

    lines = [LineString(nodes[k]) for k in kept]
    tree = shapely.STRtree(lines)
    left, right = tree.query(lines, predicate="intersects")
    bad = set()
    for i, j in zip(left.tolist(), right.tolist()):
        if i >= j:
            continue
        shared = set(kept[i]) & set(kept[j])
        inter = lines[i].intersection(lines[j])
        if inter.is_empty:
            continue
        allowed = MultiPoint(nodes[sorted(shared)]) if shared else None
        rest = inter if allowed is None else inter.difference(allowed.buffer(1e-9))
        if not rest.is_empty:
            bad.add(i)
            bad.add(j)
    for i, ln in enumerate(lines):
        if not ln.is_simple:
            bad.add(i)
    return sorted(bad)


def snap_endpoints(
    nodes: np.ndarray, edges: np.ndarray, tolerance: float = 2.0, snap_to_nodes: bool = True
) -> Graph:
    """Merge end points (degree 1) closer than ``tolerance``.

    End point clusters are merged at their centroid; with ``snap_to_nodes`` an end point
    near any other (non-adjacent) node is merged into that node.
    """
    from scipy.spatial import cKDTree

    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0 or tolerance <= 0:
        return nodes, edges
    deg = node_degrees(len(nodes), edges)
    ends = np.flatnonzero(deg == 1)
    if len(ends) == 0:
        return nodes, edges
    adj = _adjacency(len(nodes), edges)
    neigh = [set(n for n, _ in a) for a in adj]
    parent = np.arange(len(nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    tree = cKDTree(nodes)
    new_nodes = nodes.copy()
    targets: Dict[int, int] = {}
    for e in ends.tolist():
        cands = [c for c in tree.query_ball_point(nodes[e], tolerance) if c != e and c not in neigh[e]]
        if not cands:
            continue
        d = np.linalg.norm(nodes[cands] - nodes[e], axis=1)
        order = np.argsort(d)
        end_c = [cands[i] for i in order if deg[cands[i]] == 1]
        if end_c:
            parent[find(e)] = find(end_c[0])
        elif snap_to_nodes:
            targets[e] = cands[int(order[0])]
    # end-point clusters -> centroid
    roots: Dict[int, List[int]] = {}
    for e in ends.tolist():
        roots.setdefault(find(e), []).append(e)
    for r, members in roots.items():
        allm = set(members) | {r}
        if len(allm) > 1:
            new_nodes[r] = nodes[sorted(allm)].mean(axis=0)
    remap = np.array([find(i) for i in range(len(nodes))], dtype=np.int64)
    for e, t in targets.items():
        if remap[e] == e:
            remap[e] = remap[t]
    return compact_graph(new_nodes, remap[edges])


def _endpoint_direction(nodes: np.ndarray, adj: List[List[Tuple[int, int]]], e: int, lookback: float) -> Optional[np.ndarray]:
    """Unit outgoing direction at end point ``e`` estimated over ``lookback`` pixels."""
    prev, cur = e, adj[e][0][0]
    acc = float(np.linalg.norm(nodes[cur] - nodes[prev]))
    while acc < lookback and len(adj[cur]) == 2:
        nxt = adj[cur][0][0] if adj[cur][0][0] != prev else adj[cur][1][0]
        acc += float(np.linalg.norm(nodes[nxt] - nodes[cur]))
        prev, cur = cur, nxt
        if cur == e:
            break
    v = nodes[e] - nodes[cur]
    n = float(np.linalg.norm(v))
    return None if n < 1e-9 else v / n


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def direction_consistency(direction_field: np.ndarray, p: np.ndarray, q: np.ndarray, n_samples: int = 8) -> float:
    """Magnitude-weighted mean ``cos(2 * dtheta)`` between segment ``p->q`` and a field.

    ``direction_field`` is ``(2, H, W)`` holding ``(cos 2θ, sin 2θ)``. Returns 1 when the
    segment follows the predicted orientation, -1 when perpendicular and 0 when the field
    is (near) zero along the segment.
    """
    f = np.asarray(direction_field, dtype=np.float64)
    H, W = f.shape[-2:]
    t = (np.arange(n_samples) + 0.5) / n_samples
    pts = p[None] + t[:, None] * (q - p)[None]
    cols = np.clip(np.floor(pts[:, 0]).astype(int), 0, W - 1)
    rows = np.clip(np.floor(pts[:, 1]).astype(int), 0, H - 1)
    c2, s2 = f[0, rows, cols], f[1, rows, cols]
    phi = math.atan2(q[1] - p[1], q[0] - p[0])
    dot = c2 * math.cos(2 * phi) + s2 * math.sin(2 * phi)
    mag = np.sqrt(c2**2 + s2**2)
    if mag.sum() < 1e-6 * n_samples:
        return 0.0
    return float(dot.sum() / mag.sum())


def _segments_cross(p: np.ndarray, q: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Proper intersection test of segment ``p-q`` against segments ``A[i]-B[i]``."""

    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    o1 = orient(p, q, A)
    o2 = orient(p, q, B)
    o3 = orient(A, B, p)
    o4 = orient(A, B, q)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def bridge_gaps(
    nodes: np.ndarray,
    edges: np.ndarray,
    direction_field: Optional[np.ndarray] = None,
    max_gap: float = 20.0,
    max_angle_deg: float = 30.0,
    lookback: float = 8.0,
    connect_to_edges: bool = True,
    min_consistency: Optional[float] = None,
) -> Graph:
    """Connect dangling end points to nearby end points, nodes or edges.

    For every end point the outgoing direction is estimated over ``lookback`` pixels.
    Candidates within ``max_gap`` must lie within ``max_angle_deg`` of that direction
    (end-point targets must also point back), must not already be close along the graph,
    and the bridge must not cross existing edges. With ``connect_to_edges`` the ray from
    the end point is also intersected with edges (T-junction completion, the hit edge is
    split). If ``direction_field`` (``(2, H, W)``, ``(cos 2θ, sin 2θ)``) is given the bridge
    must agree with the predicted orientation (consistency >= ``min_consistency``, default
    ``cos(2 * max_angle_deg)``). Candidates are accepted greedily by cost.
    """
    nodes, edges = compact_graph(nodes, edges)
    if len(edges) == 0 or max_gap <= 0:
        return nodes, edges
    from scipy.spatial import cKDTree

    if min_consistency is None:
        min_consistency = math.cos(math.radians(min(2 * max_angle_deg, 180.0)))
    deg = node_degrees(len(nodes), edges)
    ends = np.flatnonzero(deg == 1)
    if len(ends) == 0:
        return nodes, edges
    adj = _adjacency(len(nodes), edges)
    adj_w = _weighted_adjacency(nodes, edges)
    tree = cKDTree(nodes)
    dirs: Dict[int, Optional[np.ndarray]] = {e: _endpoint_direction(nodes, adj, e, lookback) for e in ends.tolist()}
    A, B = nodes[edges[:, 0]], nodes[edges[:, 1]]

    cands: List[Tuple[float, int, str, Any]] = []
    for e in ends.tolist():
        d = dirs[e]
        if d is None:
            continue
        p = nodes[e]
        gdist = _dijkstra(adj_w, e, cutoff=3.0 * max_gap)

        def close_in_graph(c: int, eu: float) -> bool:
            return c in gdist and gdist[c] <= 3.0 * eu + 1e-6

        # (a) node candidates
        for c in tree.query_ball_point(p, max_gap):
            if c == e:
                continue
            v = nodes[c] - p
            eu = float(np.linalg.norm(v))
            if eu < 1e-9 or close_in_graph(c, eu):
                continue
            ang = _angle_between(v, d)
            if ang > max_angle_deg:
                continue
            is_end = deg[c] == 1
            if is_end and dirs.get(c) is not None and _angle_between(-v, dirs[c]) > max_angle_deg:
                continue
            if direction_field is not None and direction_consistency(direction_field, p, nodes[c]) < min_consistency:
                continue
            cost = eu * (1.0 + ang / max(max_angle_deg, 1e-6)) * (0.8 if is_end else 1.0)
            cands.append((cost, e, "node", c))
        # (b) ray / edge intersection candidates
        if connect_to_edges:
            r = d * max_gap
            ab = B - A
            den = r[0] * ab[:, 1] - r[1] * ab[:, 0]
            ok = np.abs(den) > 1e-12
            ap = A - p
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (ap[:, 0] * ab[:, 1] - ap[:, 1] * ab[:, 0]) / den
                s = (ap[:, 0] * r[1] - ap[:, 1] * r[0]) / den
            hit = ok & (t > 1e-6) & (t <= 1.0) & (s >= 0.0) & (s <= 1.0)
            for k in np.flatnonzero(hit)[np.argsort(t[hit])].tolist():
                i, j = int(edges[k, 0]), int(edges[k, 1])
                if e in (i, j):
                    continue
                q = p + t[k] * r
                eu = float(t[k] * max_gap)
                gi = min(gdist.get(i, math.inf), gdist.get(j, math.inf))
                if gi <= 3.0 * eu + 1e-6:
                    break  # first hit is our own nearby geometry
                if direction_field is not None and direction_consistency(direction_field, p, q) < min_consistency:
                    break
                cands.append((eu, e, "edge", (i, j, float(s[k]))))
                break

    cands.sort(key=lambda c: c[0])
    node_list = [tuple(x) for x in nodes.tolist()]
    edge_set = set((int(a), int(b)) for a, b in edges.tolist())
    cur_deg = deg.copy().tolist()

    def edges_arr():
        return np.asarray(sorted(edge_set), dtype=np.int64).reshape(-1, 2)

    for cost, e, kind, tgt in cands:
        if cur_deg[e] != 1:
            continue
        p = np.asarray(node_list[e])
        if kind == "node":
            c = int(tgt)
            q = np.asarray(node_list[c])
            if (min(e, c), max(e, c)) in edge_set:
                continue
            new_edge = (e, c)
        else:
            i, j, s = tgt
            key = (min(i, j), max(i, j))
            if key not in edge_set:
                continue
            pi, pj = np.asarray(node_list[i]), np.asarray(node_list[j])
            q = pi + s * (pj - pi)
            if np.linalg.norm(q - pi) < 0.5:
                c = i
            elif np.linalg.norm(q - pj) < 0.5:
                c = j
            else:
                c = -1
            new_edge = (e, c)
        # reject bridges crossing existing edges
        ea = edges_arr()
        P, Q = np.asarray(node_list)[ea[:, 0]], np.asarray(node_list)[ea[:, 1]]
        mask = ~np.isin(ea, [e, new_edge[1]]).any(axis=1)
        if kind == "edge" and new_edge[1] < 0:
            mask &= ~((ea[:, 0] == key[0]) & (ea[:, 1] == key[1]))
        if mask.any() and _segments_cross(p, q, P[mask], Q[mask]).any():
            continue
        if kind == "edge" and new_edge[1] < 0:
            c = len(node_list)
            node_list.append((float(q[0]), float(q[1])))
            cur_deg.append(2)
            edge_set.discard(key)
            edge_set.add((min(key[0], c), max(key[0], c)))
            edge_set.add((min(key[1], c), max(key[1], c)))
            new_edge = (e, c)
        c = new_edge[1]
        edge_set.add((min(e, c), max(e, c)))
        cur_deg[e] += 1
        cur_deg[c] += 1
    return compact_graph(np.asarray(node_list, dtype=np.float64), edges_arr())


def snap_nodes_to_heatmap(
    nodes: np.ndarray, edges: np.ndarray, heatmap: np.ndarray, radius: int = 3, threshold: float = 0.3, min_degree: int = 3
) -> np.ndarray:
    """Move junction nodes (degree >= ``min_degree``) to the local heatmap maximum within ``radius``."""
    nodes = np.asarray(nodes, dtype=np.float64).copy()
    if len(nodes) == 0 or radius <= 0:
        return nodes
    hm = np.asarray(heatmap, dtype=np.float64)
    H, W = hm.shape
    deg = node_degrees(len(nodes), clean_edges(edges))
    for i in np.flatnonzero(deg >= min_degree).tolist():
        c, r = int(nodes[i, 0]), int(nodes[i, 1])
        r0, r1 = max(r - radius, 0), min(r + radius + 1, H)
        c0, c1 = max(c - radius, 0), min(c + radius + 1, W)
        if r1 <= r0 or c1 <= c0:
            continue
        win = hm[r0:r1, c0:c1]
        k = int(np.argmax(win))
        if win.flat[k] >= threshold:
            rr, cc = divmod(k, win.shape[1])
            nodes[i] = (c0 + cc + 0.5, r0 + rr + 0.5)
    return nodes


def sample_map(values: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Nearest-pixel sampling of an ``(H, W)`` map at pixel-space points ``(N, 2)``."""
    v = np.asarray(values)
    H, W = v.shape[-2:]
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    cols = np.clip(np.floor(pts[:, 0]).astype(int), 0, W - 1)
    rows = np.clip(np.floor(pts[:, 1]).astype(int), 0, H - 1)
    return v[rows, cols]


def edge_mean_scores(nodes: np.ndarray, edges: np.ndarray, prob: np.ndarray, n_samples: int = 5) -> np.ndarray:
    """Mean probability sampled along every edge."""
    if len(edges) == 0:
        return np.zeros(0)
    t = (np.arange(n_samples) + 0.5) / n_samples
    a, b = nodes[edges[:, 0]], nodes[edges[:, 1]]
    pts = a[:, None] + t[None, :, None] * (b - a)[:, None]
    return sample_map(prob, pts.reshape(-1, 2)).reshape(len(edges), n_samples).mean(axis=1)


# ============================================================================ #
# centreline extractor
# ============================================================================ #
def _to_numpy(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


@POSTPROCESSORS.register("centerline_extractor")
class CenterlineExtractor:
    """Probability map (+ direction field, junction heatmap) -> road graph.

    Pipeline: threshold -> morphological clean-up -> skeletonize -> skeleton graph ->
    junction refinement -> spur pruning -> end-point snapping -> gap bridging (optionally
    guided by the ``(cos 2θ, sin 2θ)`` direction field) -> small-component removal ->
    topology-preserving simplification.

    Returns a :class:`VectorCollection` holding one :class:`GraphFeature` (or one
    :class:`LineFeature` per polyline with ``as_lines=True``) in pixel coordinates.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_area: int = 16,
        max_hole_area: int = 32,
        closing_radius: int = 0,
        prune_length: float = 10.0,
        snap_tolerance: float = 2.0,
        bridge_max_gap: float = 20.0,
        bridge_max_angle: float = 30.0,
        bridge_to_edges: bool = True,
        use_direction: bool = True,
        use_junction: bool = True,
        junction_threshold: float = 0.3,
        junction_snap_radius: int = 3,
        min_component_length: float = 10.0,
        simplify_tolerance: float = 1.0,
        as_lines: bool = False,
        category_id: int = 1,
    ) -> None:
        self.threshold = threshold
        self.min_area = min_area
        self.max_hole_area = max_hole_area
        self.closing_radius = closing_radius
        self.prune_length = prune_length
        self.snap_tolerance = snap_tolerance
        self.bridge_max_gap = bridge_max_gap
        self.bridge_max_angle = bridge_max_angle
        self.bridge_to_edges = bridge_to_edges
        self.use_direction = use_direction
        self.use_junction = use_junction
        self.junction_threshold = junction_threshold
        self.junction_snap_radius = junction_snap_radius
        self.min_component_length = min_component_length
        self.simplify_tolerance = simplify_tolerance
        self.as_lines = as_lines
        self.category_id = category_id

    # ------------------------------------------------------------------ #
    def binarize(self, prob: np.ndarray) -> np.ndarray:
        from skimage import morphology

        mask = np.asarray(prob) > self.threshold
        if self.closing_radius > 0:
            mask = morphology.binary_closing(mask, morphology.disk(self.closing_radius))
        if self.min_area > 0:
            mask = morphology.remove_small_objects(mask, max_size=self.min_area - 1) if _skimage_has_max_size() else morphology.remove_small_objects(mask, min_size=self.min_area)
        if self.max_hole_area > 0:
            mask = morphology.remove_small_holes(mask, max_size=self.max_hole_area) if _skimage_has_max_size() else morphology.remove_small_holes(mask, area_threshold=self.max_hole_area)
        return mask

    def extract_graph(
        self, prob: Any, direction: Any = None, junction: Any = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(nodes, edges, edge_scores)`` of the extracted road graph."""
        from skimage.morphology import skeletonize

        prob = _to_numpy(prob).astype(np.float32)
        prob = prob.reshape(prob.shape[-2:])
        direction = _to_numpy(direction)
        junction = _to_numpy(junction)
        if junction is not None:
            junction = junction.reshape(junction.shape[-2:])
        mask = self.binarize(prob)
        if not mask.any():
            return np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64), np.zeros(0)
        nodes, edges = skeleton_to_graph(skeletonize(mask))
        if self.use_junction and junction is not None:
            nodes = snap_nodes_to_heatmap(nodes, edges, junction, self.junction_snap_radius, self.junction_threshold)
        nodes, edges = prune_spurs(nodes, edges, self.prune_length)
        nodes, edges = snap_endpoints(nodes, edges, self.snap_tolerance)
        if self.bridge_max_gap > 0:
            nodes, edges = bridge_gaps(
                nodes,
                edges,
                direction if self.use_direction else None,
                max_gap=self.bridge_max_gap,
                max_angle_deg=self.bridge_max_angle,
                connect_to_edges=self.bridge_to_edges,
            )
        nodes, edges = remove_small_components(nodes, edges, self.min_component_length)
        nodes, edges = simplify_graph(nodes, edges, self.simplify_tolerance)
        scores = edge_mean_scores(nodes, edges, prob)
        return nodes, edges, scores

    def __call__(
        self, prob: Any, direction: Any = None, junction: Any = None, meta: Optional[GeoMeta] = None
    ) -> VectorCollection:
        nodes, edges, scores = self.extract_graph(prob, direction, junction)
        return graph_to_collection(nodes, edges, scores, meta, self.as_lines, self.category_id)


def graph_to_collection(
    nodes: np.ndarray,
    edges: np.ndarray,
    edge_scores: Optional[np.ndarray] = None,
    meta: Optional[GeoMeta] = None,
    as_lines: bool = False,
    category_id: int = 1,
) -> VectorCollection:
    """Wrap a graph into a pixel-space :class:`VectorCollection`."""
    from shapely.geometry import LineString

    if len(edges) == 0:
        return VectorCollection([], meta)
    score = float(np.mean(edge_scores)) if edge_scores is not None and len(edge_scores) else 1.0
    if not as_lines:
        return VectorCollection([GraphFeature(nodes, edges, edge_scores, category_id=category_id, score=score)], meta)
    feats: List[LineFeature] = []
    eidx = _edge_index(edges)
    cleaned = clean_edges(edges)
    for p in graph_to_paths(len(nodes), cleaned):
        s = score
        if edge_scores is not None and len(edge_scores) == len(edges):
            # edges were clean already when produced by the extractor
            ids = [eidx.get((min(u, v), max(u, v))) for u, v in zip(p[:-1], p[1:])]
            vals = [edge_scores[i] for i in ids if i is not None and i < len(edge_scores)]
            s = float(np.mean(vals)) if vals else score
        feats.append(LineFeature(LineString(nodes[p]), category_id=category_id, score=s))
    return VectorCollection(feats, meta)


_HAS_MAX_SIZE: Optional[bool] = None


def _skimage_has_max_size() -> bool:
    """skimage >= 0.26 renamed ``min_size``/``area_threshold`` to ``max_size``."""
    global _HAS_MAX_SIZE
    if _HAS_MAX_SIZE is None:
        import inspect

        from skimage import morphology

        _HAS_MAX_SIZE = "max_size" in inspect.signature(morphology.remove_small_objects).parameters
    return _HAS_MAX_SIZE


__all__ = [
    "graph_to_polylines",
    "graph_to_paths",
    "graph_to_collection",
    "skeleton_to_graph",
    "prune_spurs",
    "remove_small_components",
    "merge_degree2",
    "bridge_gaps",
    "simplify_graph",
    "snap_endpoints",
    "snap_nodes_to_heatmap",
    "densify_graph",
    "resample_polyline",
    "vectors_to_graph",
    "vectors_to_lines",
    "compact_graph",
    "clean_edges",
    "node_degrees",
    "graph_length",
    "connected_components",
    "douglas_peucker_indices",
    "direction_consistency",
    "edge_mean_scores",
    "CenterlineExtractor",
]
