"""Seamless stitching of per-tile predictions from sliding-window inference.

All inputs are in *global* pixel coordinates of the full raster, paired with the
:class:`~earthvec.geo.tiling.Tile` they were predicted on.

* :class:`PolygonStitcher` – objects fully inside a tile are complete and kept (with
  cross-tile de-duplication); objects truncated by a tile border are merged with their
  counterparts from neighbouring tiles (``mode="union"``) or resolved by keeping the most
  complete instance (``mode="nms"``).
* :class:`LineStitcher` – every tile keeps only the part of its lines inside its *core*
  region; line ends lying on core seams are snapped across tiles and the result is rebuilt
  as one topologically connected graph.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from earthvec.core.registry import POSTPROCESSORS
from earthvec.core.structures import (
    GeoMeta,
    GraphFeature,
    PolygonFeature,
    VectorCollection,
    VectorFeature,
)
from earthvec.geo.tiling import Tile

from .polygonize import make_valid_polygons, remove_collinear

TilePrediction = Tuple[Tile, VectorCollection]


def _cut_edges(tile: Tile, height: int, width: int) -> Tuple[bool, bool, bool, bool]:
    """Which tile edges (left, top, right, bottom) are interior cuts (not raster borders)."""
    b = tile.bounds
    return (b.minx > 0, b.miny > 0, b.maxx < width, b.maxy < height)


def _touches_cut(geom_bounds: Tuple[float, float, float, float], tile: Tile, cuts, margin: float) -> bool:
    minx, miny, maxx, maxy = geom_bounds
    b = tile.bounds
    left, top, right, bottom = cuts
    return (
        (left and minx <= b.minx + margin)
        or (top and miny <= b.miny + margin)
        or (right and maxx >= b.maxx - margin)
        or (bottom and maxy >= b.maxy - margin)
    )


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _clean_seams(poly: Polygon, angle_tol: float = 3.0) -> Polygon:
    """Remove nearly collinear vertices introduced along tile seams by the union."""
    try:
        ext = remove_collinear(np.asarray(poly.exterior.coords), angle_tol)
        holes = [remove_collinear(np.asarray(r.coords), angle_tol) for r in poly.interiors]
        cand = make_valid_polygons(Polygon(ext, [h for h in holes if len(h) >= 3]))
        if cand:
            best = max(cand, key=lambda p: p.area)
            if abs(best.area - poly.area) <= 0.01 * max(poly.area, 1.0) + 1.0:
                return best
    except Exception:
        pass
    return poly


@POSTPROCESSORS.register("polygon_stitcher")
class PolygonStitcher:
    """Merge per-tile polygon predictions into one collection.

    Parameters
    ----------
    mode:
        ``"union"`` merges truncated pieces across tiles; ``"nms"`` keeps only the largest
        piece of each overlapping group.
    iou_threshold:
        IoU above which two complete (interior) polygons from different tiles are duplicates.
    edge_margin:
        Distance (px) to a cut tile border under which a polygon counts as truncated.
    min_overlap:
        Minimum intersection area (px²) for truncated pieces to be merged.
    """

    def __init__(
        self,
        mode: str = "union",
        iou_threshold: float = 0.5,
        edge_margin: float = 2.0,
        min_overlap: float = 1.0,
        clean_seams: bool = True,
    ) -> None:
        if mode not in ("union", "nms"):
            raise ValueError("mode must be 'union' or 'nms'")
        self.mode = mode
        self.iou_threshold = iou_threshold
        self.edge_margin = edge_margin
        self.min_overlap = min_overlap
        self.clean_seams = clean_seams

    def __call__(
        self, predictions: Sequence[TilePrediction], height: int, width: int, meta: Optional[GeoMeta] = None
    ) -> VectorCollection:
        interior: List[Tuple[int, PolygonFeature]] = []
        border: List[Tuple[int, PolygonFeature]] = []
        for tile, vc in predictions:
            cuts = _cut_edges(tile, height, width)
            for f in vc.polygons():
                if f.geometry.is_empty:
                    continue
                if _touches_cut(f.geometry.bounds, tile, cuts, self.edge_margin):
                    border.append((tile.index, f))
                else:
                    interior.append((tile.index, f))

        kept = self._dedupe_interior(interior)
        kept_geoms = [f.geometry for f in kept]
        tree = shapely.STRtree(kept_geoms) if kept_geoms else None

        # drop truncated pieces already explained by a complete polygon
        remaining: List[Tuple[int, PolygonFeature]] = []
        for t, f in border:
            covered = False
            if tree is not None:
                for j in tree.query(f.geometry):
                    if kept[j].category_id != f.category_id:
                        continue
                    inter = f.geometry.intersection(kept_geoms[j]).area
                    if inter >= 0.5 * f.geometry.area:
                        covered = True
                        break
            if not covered:
                remaining.append((t, f))

        merged = self._merge_border(remaining)
        return VectorCollection(kept + merged, meta)

    # ------------------------------------------------------------------ #
    def _dedupe_interior(self, items: List[Tuple[int, PolygonFeature]]) -> List[PolygonFeature]:
        if not items:
            return []
        order = sorted(range(len(items)), key=lambda i: (-items[i][1].score, -items[i][1].geometry.area))
        geoms = [f.geometry for _, f in items]
        tree = shapely.STRtree(geoms)
        suppressed = np.zeros(len(items), bool)
        out: List[PolygonFeature] = []
        for i in order:
            if suppressed[i]:
                continue
            ti, fi = items[i]
            out.append(fi)
            for j in tree.query(fi.geometry):
                if j == i or suppressed[j] or items[j][0] == ti or items[j][1].category_id != fi.category_id:
                    continue
                inter = fi.geometry.intersection(geoms[j]).area
                union = fi.geometry.area + geoms[j].area - inter
                if union > 0 and inter / union >= self.iou_threshold:
                    suppressed[j] = True
        return out

    def _merge_border(self, items: List[Tuple[int, PolygonFeature]]) -> List[PolygonFeature]:
        if not items:
            return []
        geoms = [f.geometry for _, f in items]
        tree = shapely.STRtree(geoms)
        uf = _UnionFind(len(items))
        for i, g in enumerate(geoms):
            for j in tree.query(g):
                if j <= i or items[i][1].category_id != items[j][1].category_id:
                    continue
                if items[i][0] == items[j][0]:
                    continue  # pieces from the same tile are distinct objects
                if g.intersection(geoms[j]).area >= self.min_overlap:
                    uf.union(i, j)
        groups: Dict[int, List[int]] = {}
        for i in range(len(items)):
            groups.setdefault(uf.find(i), []).append(i)
        out: List[PolygonFeature] = []
        for members in groups.values():
            feats = [items[k][1] for k in members]
            score = float(max(f.score for f in feats))
            cat = feats[0].category_id
            if len(members) == 1:
                out.append(feats[0])
                continue
            if self.mode == "nms":
                out.append(max(feats, key=lambda f: f.geometry.area))
                continue
            u = unary_union([f.geometry for f in feats]).buffer(0)
            for p in make_valid_polygons(u):
                if self.clean_seams:
                    p = _clean_seams(p)
                out.append(PolygonFeature(p, cat, score, dict(feats[0].properties)))
        return out


@POSTPROCESSORS.register("line_stitcher")
class LineStitcher:
    """Merge per-tile line / graph predictions into connected graphs.

    Parameters
    ----------
    snap_distance:
        Max distance (px) between line ends on a seam to be connected.
    output:
        ``"graph"`` (one :class:`GraphFeature` per category) or ``"lines"``.
    """

    def __init__(self, snap_distance: float = 4.0, output: str = "graph", min_length: float = 0.0) -> None:
        if output not in ("graph", "lines"):
            raise ValueError("output must be 'graph' or 'lines'")
        self.snap_distance = snap_distance
        self.output = output
        self.min_length = min_length

    def __call__(
        self, predictions: Sequence[TilePrediction], height: int, width: int, meta: Optional[GeoMeta] = None
    ) -> VectorCollection:
        by_cat: Dict[int, List[LineString]] = {}
        seam_lines: List = []
        for tile, vc in predictions:
            c = tile.core
            core = box(c.minx, c.miny, c.maxx, c.maxy)
            for f in vc:
                if f.kind not in ("line", "graph"):
                    continue
                g = f.geometry.intersection(core)
                for part in _lines(g):
                    if part.length > 0:
                        by_cat.setdefault(f.category_id, []).append(part)
            # seams: core borders that are not raster borders
            for x in (c.minx, c.maxx):
                if 0 < x < width:
                    seam_lines.append(LineString([(x, c.miny), (x, c.maxy)]))
            for y in (c.miny, c.maxy):
                if 0 < y < height:
                    seam_lines.append(LineString([(c.minx, y), (c.maxx, y)]))
        seams = shapely.STRtree(seam_lines) if seam_lines else None

        feats: List[VectorFeature] = []
        for cat, lines in by_cat.items():
            lines = self._snap(lines, seams)
            graph = GraphFeature.from_lines(lines, snap_tol=1e-3, category_id=cat)
            if self.output == "graph":
                if len(graph.edges):
                    feats.append(graph)
            else:
                for lf in graph.to_line_features():
                    if lf.geometry.length >= self.min_length:
                        feats.append(lf)
        return VectorCollection(feats, meta)

    def _snap(self, lines: List[LineString], seams) -> List[LineString]:
        if seams is None or not lines:
            return lines
        coords = [np.asarray(line.coords) for line in lines]
        endpoints = np.concatenate([c[[0, -1], :2] for c in coords])
        # Distance to a union is the minimum distance to any member. Nearest
        # queries prune by the exact radius and work with GEOS versions before 3.10.
        radius = 0.5 + 1e-6
        indices, distances = seams.query_nearest(
            shapely.points(endpoints), max_distance=radius, all_matches=False, return_distance=True
        )
        # Preserve the original line/endpoint order independently of tree traversal.
        on_seam = np.zeros(len(endpoints), dtype=bool)
        on_seam[indices[0, distances <= radius]] = True
        ends = []
        for index in np.flatnonzero(on_seam):
            line_index, side = divmod(int(index), 2)
            k = (0, -1)[side]
            ends.append((line_index, k, coords[line_index][k]))
        if len(ends) < 2:
            return lines
        pts = np.array([e[2] for e in ends])
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        uf = _UnionFind(len(ends))
        for a, b in tree.query_pairs(self.snap_distance):
            if ends[a][0] != ends[b][0]:
                uf.union(a, b)
        clusters: Dict[int, List[int]] = {}
        for i in range(len(ends)):
            clusters.setdefault(uf.find(i), []).append(i)
        new_coords = [c.copy() for c in coords]
        for members in clusters.values():
            if len(members) < 2:
                continue
            target = pts[members].mean(axis=0)
            for m in members:
                i, k, _ = ends[m]
                new_coords[i][k] = target
        return [line for line in map(LineString, new_coords) if line.length > 0]


def _lines(g) -> List[LineString]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, LineString):
        return [g]
    out: List[LineString] = []
    for part in getattr(g, "geoms", []):
        out.extend(_lines(part))
    return out


def build_stitcher(task_type: str, **kwargs):
    """Default stitcher for a model ``task_type`` (``"polygon"`` or ``"line"``)."""
    return PolygonStitcher(**kwargs) if task_type == "polygon" else LineStitcher(**kwargs)


__all__ = ["PolygonStitcher", "LineStitcher", "build_stitcher"]
