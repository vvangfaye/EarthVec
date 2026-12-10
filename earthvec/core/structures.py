"""Unified geospatial and vector primitives shared by every EarthVec module.

Coordinate conventions
----------------------
* **Pixel space** – continuous ``(x, y) = (column, row)`` coordinates, where ``(0, 0)`` is the
  top-left *corner* of the top-left pixel (the rasterio / GDAL convention). The centre of
  pixel ``(row=i, col=j)`` is therefore ``(j + 0.5, i + 0.5)``.
* **Geo space** – coordinates in the raster CRS obtained with ``transform * (x, y)``.

Every model post-processor returns a :class:`VectorCollection` in *pixel* space; the
inference pipeline then converts it into *geo* space with the attached :class:`GeoMeta`.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry

try:  # affine ships with rasterio; keep it optional for the pure-pixel workflow.
    from affine import Affine
except Exception:  # pragma: no cover - exercised only without rasterio installed
    Affine = None  # type: ignore[assignment]


PIXEL = "pixel"
GEO = "geo"


# ============================================================================ #
# Bounding boxes and raster metadata
# ============================================================================ #
@dataclass(frozen=True)
class BoundingBox:
    """Axis aligned 2D bounding box ``(minx, miny, maxx, maxy)``."""

    minx: float
    miny: float
    maxx: float
    maxy: float

    def __post_init__(self) -> None:
        if self.minx > self.maxx or self.miny > self.maxy:
            raise ValueError(f"Invalid bounding box: {self}")

    def __iter__(self) -> Iterator[float]:
        return iter((self.minx, self.miny, self.maxx, self.maxy))

    @property
    def width(self) -> float:
        return self.maxx - self.minx

    @property
    def height(self) -> float:
        return self.maxy - self.miny

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersects(self, other: "BoundingBox") -> bool:
        return not (
            self.maxx < other.minx
            or other.maxx < self.minx
            or self.maxy < other.miny
            or other.maxy < self.miny
        )

    def __and__(self, other: "BoundingBox") -> "BoundingBox":
        if not self.intersects(other):
            raise ValueError(f"Bounding boxes do not intersect: {self} & {other}")
        return BoundingBox(
            max(self.minx, other.minx),
            max(self.miny, other.miny),
            min(self.maxx, other.maxx),
            min(self.maxy, other.maxy),
        )

    def __or__(self, other: "BoundingBox") -> "BoundingBox":
        return BoundingBox(
            min(self.minx, other.minx),
            min(self.miny, other.miny),
            max(self.maxx, other.maxx),
            max(self.maxy, other.maxy),
        )

    def contains(self, other: "BoundingBox") -> bool:
        return (
            self.minx <= other.minx
            and self.miny <= other.miny
            and self.maxx >= other.maxx
            and self.maxy >= other.maxy
        )

    def buffer(self, d: float) -> "BoundingBox":
        return BoundingBox(self.minx - d, self.miny - d, self.maxx + d, self.maxy + d)

    def to_polygon(self) -> Polygon:
        return shapely.box(self.minx, self.miny, self.maxx, self.maxy)

    @classmethod
    def from_geometry(cls, geom: BaseGeometry) -> "BoundingBox":
        return cls(*geom.bounds)


def _affine_to_shapely(t: Any) -> List[float]:
    """Convert an ``affine.Affine`` into shapely's ``[a, b, d, e, xoff, yoff]`` matrix."""
    return [t.a, t.b, t.d, t.e, t.c, t.f]


@dataclass
class GeoMeta:
    """Spatial metadata of a raster (or a window of a raster).

    ``crs`` may be anything accepted by :func:`pyproj.CRS.from_user_input` (``"EPSG:4326"``,
    a rasterio ``CRS`` ...). ``transform`` is an ``affine.Affine``. Both are ``None`` for plain,
    non-georeferenced images, in which case pixel space equals geo space.
    """

    height: int
    width: int
    crs: Any = None
    transform: Any = None
    nodata: Optional[float] = None
    count: int = 3
    dtype: str = "uint8"
    path: Optional[str] = None

    # ------------------------------------------------------------------ #
    @property
    def is_georeferenced(self) -> bool:
        return self.transform is not None and not _is_identity(self.transform)

    @property
    def gsd(self) -> Optional[float]:
        """Ground sampling distance (mean pixel size in CRS units)."""
        if self.transform is None:
            return None
        return float((abs(self.transform.a) + abs(self.transform.e)) / 2.0)

    @property
    def pixel_bounds(self) -> BoundingBox:
        return BoundingBox(0.0, 0.0, float(self.width), float(self.height))

    @property
    def bounds(self) -> BoundingBox:
        """Bounds in geo space (pixel bounds when not georeferenced)."""
        if self.transform is None:
            return self.pixel_bounds
        corners = self.pixel_to_geo(
            np.array([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]], float)
        )
        return BoundingBox(
            corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()
        )

    # ------------------------------------------------------------------ #
    def pixel_to_geo(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        if self.transform is None:
            return coords.copy()
        t = self.transform
        x, y = coords[..., 0], coords[..., 1]
        return np.stack([t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f], axis=-1)

    def geo_to_pixel(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        if self.transform is None:
            return coords.copy()
        t = ~self.transform
        x, y = coords[..., 0], coords[..., 1]
        return np.stack([t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f], axis=-1)

    def window(self, col_off: int, row_off: int, width: int, height: int) -> "GeoMeta":
        """Metadata of the sub-window ``[row_off:row_off+height, col_off:col_off+width]``."""
        transform = None
        if self.transform is not None:
            shift = Affine.translation(col_off, row_off)
            try:
                transform = self.transform @ shift
            except TypeError:  # older affine versions
                transform = self.transform * shift
        return GeoMeta(
            height=int(height),
            width=int(width),
            crs=self.crs,
            transform=transform,
            nodata=self.nodata,
            count=self.count,
            dtype=self.dtype,
            path=self.path,
        )

    def copy(self) -> "GeoMeta":
        return copy.copy(self)

    def crs_string(self) -> Optional[str]:
        if self.crs is None:
            return None
        try:
            from pyproj import CRS

            c = CRS.from_user_input(self.crs)
            epsg = c.to_epsg()
            return f"EPSG:{epsg}" if epsg else c.to_wkt()
        except Exception:
            return str(self.crs)


def _is_identity(t: Any) -> bool:
    try:
        return bool(t.is_identity)
    except Exception:
        return False


# ============================================================================ #
# Vector features
# ============================================================================ #
@dataclass
class VectorFeature:
    """Base class for one vector object."""

    geometry: BaseGeometry
    category_id: int = 1
    score: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default="feature", init=False, repr=False)

    # ------------------------------------------------------------------ #
    def map_coords(self, fn: Callable[[np.ndarray], np.ndarray]) -> "VectorFeature":
        """Return a copy whose coordinates were transformed by ``fn((N, 2)) -> (N, 2)``."""
        new = copy.copy(self)
        new.geometry = shapely.transform(self.geometry, fn)
        new.properties = dict(self.properties)
        return new

    @property
    def bounds(self) -> BoundingBox:
        return BoundingBox(*self.geometry.bounds)

    def to_geojson_feature(self) -> dict:
        props = {"category_id": int(self.category_id), "score": float(self.score), "kind": self.kind}
        props.update(_jsonable(self.properties))
        return {"type": "Feature", "geometry": mapping(self.geometry), "properties": props}


@dataclass
class PolygonFeature(VectorFeature):
    """A (multi)polygon instance, optionally carrying per-vertex corner scores."""

    corner_scores: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.kind = "polygon"
        if not isinstance(self.geometry, (Polygon, MultiPolygon)):
            raise TypeError(f"PolygonFeature expects (Multi)Polygon, got {self.geometry.geom_type}")

    @property
    def vertices(self) -> np.ndarray:
        """Exterior vertices (without the closing duplicate) of the largest part."""
        poly = self.geometry
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda p: p.area)
        return np.asarray(poly.exterior.coords)[:-1]


@dataclass
class LineFeature(VectorFeature):
    """A (multi)line string such as a road centreline or river segment."""

    def __post_init__(self) -> None:
        self.kind = "line"
        if not isinstance(self.geometry, (LineString, MultiLineString)):
            raise TypeError(f"LineFeature expects (Multi)LineString, got {self.geometry.geom_type}")


class GraphFeature(VectorFeature):
    """A planar graph ``G=(V, E)`` (e.g. a road network) with node coordinates.

    ``nodes``: ``(N, 2)`` float array, ``edges``: ``(E, 2)`` int array of node indices.
    ``geometry`` is derived lazily as a ``MultiLineString``.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        edges: np.ndarray,
        edge_scores: Optional[np.ndarray] = None,
        category_id: int = 1,
        score: float = 1.0,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.nodes = np.asarray(nodes, dtype=np.float64).reshape(-1, 2)
        self.edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        self.edge_scores = None if edge_scores is None else np.asarray(edge_scores, dtype=np.float64)
        self.category_id = category_id
        self.score = score
        self.properties = dict(properties or {})
        self.kind = "graph"

    @property
    def geometry(self) -> BaseGeometry:  # type: ignore[override]
        segs = [self.nodes[[i, j]] for i, j in self.edges if i != j]
        return MultiLineString(segs) if segs else MultiLineString()

    @geometry.setter
    def geometry(self, value: BaseGeometry) -> None:  # pragma: no cover - derived property
        raise AttributeError("GraphFeature.geometry is derived from nodes/edges")

    def map_coords(self, fn: Callable[[np.ndarray], np.ndarray]) -> "GraphFeature":
        return GraphFeature(
            fn(self.nodes.copy()) if len(self.nodes) else self.nodes.copy(),
            self.edges.copy(),
            None if self.edge_scores is None else self.edge_scores.copy(),
            self.category_id,
            self.score,
            dict(self.properties),
        )

    def degrees(self) -> np.ndarray:
        deg = np.zeros(len(self.nodes), dtype=np.int64)
        for i, j in self.edges:
            deg[i] += 1
            deg[j] += 1
        return deg

    def to_networkx(self):
        import networkx as nx

        g = nx.Graph()
        for i, p in enumerate(self.nodes):
            g.add_node(i, pos=(float(p[0]), float(p[1])))
        for k, (i, j) in enumerate(self.edges):
            w = float(np.linalg.norm(self.nodes[i] - self.nodes[j]))
            g.add_edge(int(i), int(j), length=w)
        return g

    @classmethod
    def from_networkx(cls, g, **kwargs: Any) -> "GraphFeature":
        ids = list(g.nodes)
        index = {n: k for k, n in enumerate(ids)}
        nodes = np.array([g.nodes[n]["pos"] for n in ids], dtype=np.float64).reshape(-1, 2)
        edges = np.array([[index[a], index[b]] for a, b in g.edges], dtype=np.int64).reshape(-1, 2)
        return cls(nodes, edges, **kwargs)

    def to_line_features(self) -> List[LineFeature]:
        """Split the graph into polylines between junction/end nodes (degree != 2)."""
        from earthvec.postprocess.line_extract import graph_to_polylines

        return [
            LineFeature(LineString(pl), category_id=self.category_id, score=self.score)
            for pl in graph_to_polylines(self.nodes, self.edges)
            if len(pl) >= 2
        ]

    @classmethod
    def from_lines(cls, lines: Iterable[BaseGeometry], snap_tol: float = 1e-6, **kwargs: Any) -> "GraphFeature":
        """Build a graph from line geometries, merging coincident vertices."""
        nodes: List[Tuple[float, float]] = []
        lookup: Dict[Tuple[int, int], int] = {}
        edges: List[Tuple[int, int]] = []
        scale = 1.0 / max(snap_tol, 1e-12)

        def nid(p: Sequence[float]) -> int:
            key = (int(round(p[0] * scale)), int(round(p[1] * scale)))
            if key not in lookup:
                lookup[key] = len(nodes)
                nodes.append((float(p[0]), float(p[1])))
            return lookup[key]

        for geom in lines:
            parts = geom.geoms if hasattr(geom, "geoms") else [geom]
            for part in parts:
                coords = np.asarray(part.coords)
                for a, b in zip(coords[:-1], coords[1:]):
                    i, j = nid(a), nid(b)
                    if i != j:
                        edges.append((i, j))
        return cls(np.array(nodes).reshape(-1, 2), np.array(edges).reshape(-1, 2), **kwargs)

    def to_geojson_feature(self) -> dict:
        feat = super().to_geojson_feature()
        feat["properties"]["num_nodes"] = int(len(self.nodes))
        feat["properties"]["num_edges"] = int(len(self.edges))
        return feat

    def __repr__(self) -> str:
        return f"GraphFeature(nodes={len(self.nodes)}, edges={len(self.edges)}, category_id={self.category_id})"


def feature_from_geometry(
    geom: BaseGeometry, category_id: int = 1, score: float = 1.0, properties: Optional[dict] = None
) -> VectorFeature:
    """Wrap a shapely geometry into the matching feature type."""
    props = dict(properties or {})
    if isinstance(geom, (Polygon, MultiPolygon)):
        return PolygonFeature(geom, category_id, score, props)
    if isinstance(geom, (LineString, MultiLineString)):
        return LineFeature(geom, category_id, score, props)
    raise TypeError(f"Unsupported geometry type: {geom.geom_type}")


# ============================================================================ #
# Vector collection
# ============================================================================ #
class VectorCollection:
    """An ordered collection of vector features plus optional spatial metadata."""

    def __init__(
        self,
        features: Optional[Iterable[VectorFeature]] = None,
        meta: Optional[GeoMeta] = None,
        coord_space: str = PIXEL,
    ) -> None:
        if coord_space not in (PIXEL, GEO):
            raise ValueError(f"coord_space must be 'pixel' or 'geo', got {coord_space!r}")
        self.features: List[VectorFeature] = list(features or [])
        self.meta = meta
        self.coord_space = coord_space

    # ------------------------------------------------------------------ #
    # container protocol
    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self) -> Iterator[VectorFeature]:
        return iter(self.features)

    def __getitem__(self, idx: Union[int, slice]) -> Union[VectorFeature, "VectorCollection"]:
        if isinstance(idx, slice):
            return self._new(self.features[idx])
        return self.features[idx]

    def __add__(self, other: "VectorCollection") -> "VectorCollection":
        if other.coord_space != self.coord_space:
            raise ValueError("Cannot add collections living in different coordinate spaces")
        return self._new(self.features + other.features)

    def __repr__(self) -> str:
        kinds: Dict[str, int] = {}
        for f in self.features:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
        return f"VectorCollection(n={len(self)}, kinds={kinds}, coord_space={self.coord_space!r})"

    def _new(self, features: Iterable[VectorFeature]) -> "VectorCollection":
        return VectorCollection(list(features), self.meta, self.coord_space)

    def append(self, f: VectorFeature) -> None:
        self.features.append(f)

    def extend(self, fs: Iterable[VectorFeature]) -> None:
        self.features.extend(fs)

    # ------------------------------------------------------------------ #
    # selection
    @property
    def geometries(self) -> List[BaseGeometry]:
        return [f.geometry for f in self.features]

    @property
    def crs(self) -> Any:
        return None if self.meta is None or self.coord_space == PIXEL else self.meta.crs

    def polygons(self) -> "VectorCollection":
        return self.filter(lambda f: f.kind == "polygon")

    def lines(self) -> "VectorCollection":
        return self.filter(lambda f: f.kind == "line")

    def graphs(self) -> "VectorCollection":
        return self.filter(lambda f: f.kind == "graph")

    def filter(self, fn: Callable[[VectorFeature], bool]) -> "VectorCollection":
        return self._new(f for f in self.features if fn(f))

    def by_category(self, category_id: int) -> "VectorCollection":
        return self.filter(lambda f: f.category_id == category_id)

    def with_min_score(self, thr: float) -> "VectorCollection":
        return self.filter(lambda f: f.score >= thr)

    # ------------------------------------------------------------------ #
    # geometry transforms
    def map_coords(self, fn: Callable[[np.ndarray], np.ndarray], coord_space: Optional[str] = None) -> "VectorCollection":
        out = VectorCollection([f.map_coords(fn) for f in self.features], self.meta, coord_space or self.coord_space)
        return out

    def translate(self, dx: float, dy: float) -> "VectorCollection":
        off = np.array([dx, dy], dtype=np.float64)
        return self.map_coords(lambda c: c + off)

    def scale(self, sx: float, sy: Optional[float] = None) -> "VectorCollection":
        s = np.array([sx, sx if sy is None else sy], dtype=np.float64)
        return self.map_coords(lambda c: c * s)

    def to_geo(self, meta: Optional[GeoMeta] = None) -> "VectorCollection":
        """Convert pixel coordinates into the CRS of ``meta`` (or the attached meta)."""
        meta = meta or self.meta
        if self.coord_space == GEO:
            return self
        if meta is None:
            raise ValueError("A GeoMeta is required to convert pixel coordinates into geo space")
        out = self.map_coords(meta.pixel_to_geo, coord_space=GEO)
        out.meta = meta
        return out

    def to_pixel(self, meta: Optional[GeoMeta] = None) -> "VectorCollection":
        meta = meta or self.meta
        if self.coord_space == PIXEL:
            return self
        if meta is None:
            raise ValueError("A GeoMeta is required to convert geo coordinates into pixel space")
        out = self.map_coords(meta.geo_to_pixel, coord_space=PIXEL)
        out.meta = meta
        return out

    def clip(self, box: BoundingBox) -> "VectorCollection":
        """Clip every geometry to ``box``. Graphs stay graphs (edges are clipped, new border nodes added)."""
        region = box.to_polygon()
        out: List[VectorFeature] = []
        for f in self.features:
            if isinstance(f, GraphFeature):
                if len(f.edges) == 0:
                    continue
                g = f.geometry.intersection(region)
                parts = _explode(g, "line")
                if parts:
                    out.append(
                        GraphFeature.from_lines(
                            parts, snap_tol=1e-6, category_id=f.category_id, score=f.score, properties=dict(f.properties)
                        )
                    )
                continue
            g = f.geometry.intersection(region)
            if g.is_empty:
                continue
            for part in _explode(g, f.kind):
                nf = copy.copy(f)
                nf.geometry = part
                nf.properties = dict(f.properties)
                if isinstance(nf, PolygonFeature):
                    nf.corner_scores = None
                out.append(nf)
        return self._new(out)

    # ------------------------------------------------------------------ #
    # conversions
    def to_geojson_dict(self) -> dict:
        fc: Dict[str, Any] = {
            "type": "FeatureCollection",
            "features": [f.to_geojson_feature() for f in self.features],
        }
        if self.coord_space == GEO and self.meta is not None and self.meta.crs is not None:
            fc["crs"] = {"type": "name", "properties": {"name": self.meta.crs_string()}}
        return fc

    def to_json(self) -> str:
        return json.dumps(self.to_geojson_dict())

    @classmethod
    def from_geojson_dict(
        cls,
        data: dict,
        meta: Optional[GeoMeta] = None,
        coord_space: str = GEO,
        category_field: Optional[str] = None,
    ) -> "VectorCollection":
        feats: List[VectorFeature] = []
        for item in data.get("features", []):
            if item.get("geometry") is None:
                continue
            props = dict(item.get("properties") or {})
            cat_key = category_field or ("category_id" if "category_id" in props else None)
            raw_cat = props.pop(cat_key, None) if cat_key else None
            cat = int(raw_cat) if raw_cat is not None else 1
            raw_score = props.pop("score", None)
            score = float(raw_score) if raw_score is not None else 1.0
            props.pop("kind", None)
            geom = shape(item["geometry"])
            for part in _explode(geom, None, keep_multi=True):
                feats.append(feature_from_geometry(part, cat, score, props))
        return cls(feats, meta, coord_space)

    def to_geodataframe(self):
        import geopandas as gpd

        rows = []
        for f in self.features:
            row = {"category_id": int(f.category_id), "score": float(f.score), "kind": f.kind}
            row.update(_jsonable(f.properties, flat=True))
            row["geometry"] = f.geometry
            rows.append(row)
        crs = self.meta.crs if (self.meta is not None and self.coord_space == GEO) else None
        if not rows:
            return gpd.GeoDataFrame({"category_id": [], "score": [], "kind": []}, geometry=[], crs=crs)
        return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)

    @classmethod
    def from_geodataframe(
        cls, gdf, meta: Optional[GeoMeta] = None, category_field: Optional[str] = None, coord_space: str = GEO
    ) -> "VectorCollection":
        feats: List[VectorFeature] = []
        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            props = {k: v for k, v in row.items() if k != gdf.geometry.name}
            cat_key = category_field or ("category_id" if "category_id" in props else None)
            raw_cat = props.pop(cat_key, None) if cat_key else None
            cat = int(raw_cat) if raw_cat is not None and raw_cat == raw_cat else 1
            raw_score = props.pop("score", None)
            score = float(raw_score) if raw_score is not None and raw_score == raw_score else 1.0
            props.pop("kind", None)
            for part in _explode(geom, None, keep_multi=True):
                feats.append(feature_from_geometry(part, cat, score, props))
        if meta is None and gdf.crs is not None:
            meta = GeoMeta(height=0, width=0, crs=gdf.crs)
        return cls(feats, meta, coord_space)

    def to_coco_annotations(self, image_id: int = 0, start_id: int = 1) -> List[dict]:
        """Export polygons as COCO annotations (pixel space required)."""
        if self.coord_space != PIXEL:
            raise ValueError("COCO export requires pixel coordinates; call to_pixel() first")
        anns: List[dict] = []
        ann_id = start_id
        for f in self.features:
            if f.kind != "polygon":
                continue
            polys = list(f.geometry.geoms) if isinstance(f.geometry, MultiPolygon) else [f.geometry]
            for poly in polys:
                if poly.is_empty:
                    continue
                seg = [np.asarray(poly.exterior.coords)[:-1].reshape(-1).round(3).tolist()]
                seg += [np.asarray(r.coords)[:-1].reshape(-1).round(3).tolist() for r in poly.interiors]
                minx, miny, maxx, maxy = poly.bounds
                anns.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": int(f.category_id),
                        "segmentation": seg,
                        "area": float(poly.area),
                        "bbox": [minx, miny, maxx - minx, maxy - miny],
                        "iscrowd": 0,
                        "score": float(f.score),
                    }
                )
                ann_id += 1
        return anns

    @classmethod
    def from_coco_annotations(cls, anns: Iterable[dict], meta: Optional[GeoMeta] = None) -> "VectorCollection":
        feats: List[VectorFeature] = []
        for a in anns:
            seg = a.get("segmentation")
            if not isinstance(seg, list) or not seg:
                continue
            rings = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in seg if len(s) >= 6]
            if not rings:
                continue
            poly = Polygon(rings[0], rings[1:])
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
                parts = [p for p in _explode(poly, "polygon")]
                if not parts:
                    continue
                poly = max(parts, key=lambda p: p.area)
            feats.append(PolygonFeature(poly, int(a.get("category_id", 1)), float(a.get("score", 1.0))))
        return cls(feats, meta, PIXEL)

    def save(self, path: str, **kwargs: Any) -> str:
        """Save to ``.geojson``/``.json``/``.shp``/``.gpkg``/``.coco.json`` (see :mod:`earthvec.geo.vector_io`)."""
        from earthvec.geo.vector_io import save_vectors

        return save_vectors(self, path, **kwargs)


# ============================================================================ #
# helpers
# ============================================================================ #
def _explode(geom: BaseGeometry, kind: Optional[str], keep_multi: bool = False) -> List[BaseGeometry]:
    """Split a geometry into simple parts of the requested kind."""
    if geom is None or geom.is_empty:
        return []
    if kind is None:
        if keep_multi and isinstance(geom, (Polygon, MultiPolygon, LineString, MultiLineString)):
            return [geom]
        if isinstance(geom, (Polygon, LineString)):
            return [geom]
    if isinstance(geom, Polygon):
        return [geom] if kind in (None, "polygon") else []
    if isinstance(geom, LineString):
        return [geom] if kind in (None, "line") else []
    if hasattr(geom, "geoms"):
        out: List[BaseGeometry] = []
        for g in geom.geoms:
            out.extend(_explode(g, kind))
        return out
    return []


def _jsonable(d: Dict[str, Any], flat: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, np.ndarray):
            if flat:
                continue
            v = v.tolist()
        elif not isinstance(v, (str, int, float, bool, type(None), list, dict)):
            v = str(v)
        if flat and isinstance(v, (list, dict)):
            v = json.dumps(v)
        out[k] = v
    return out


__all__ = [
    "PIXEL",
    "GEO",
    "BoundingBox",
    "GeoMeta",
    "VectorFeature",
    "PolygonFeature",
    "LineFeature",
    "GraphFeature",
    "VectorCollection",
    "feature_from_geometry",
]
