"""Generic line / road-network vector dataset and label loaders.

Supports image/label pairs across all common road-vectorization formats:

* **GIS vector files** (GeoJSON, ESRI Shapefile, GeoPackage) loaded via
  :func:`earthvec.geo.load_vectors` and reprojected into pixel coordinates when the image is
  georeferenced.
* **Graph JSON** (``{"nodes": [[x, y], ...], "edges": [[i, j], ...]}``).
* **CityScale-style pickle graphs** (``{node_tuple: [neighbor_tuples, ...]}``).
* **Binary road masks** (GeoTIFF / PNG / JPG / NumPy array) skeletonised into topological
  graphs via :func:`~earthvec.postprocess.line_extract.skeleton_to_graph`.

Every sample returned by :class:`LineVectorDataset` follows the EarthVec data contract::

    {
        "image": FloatTensor[C, H, W],
        "vectors": VectorCollection (pixel),
        "meta": GeoMeta,
        "path": str,
        "window": (x0, y0, w, h),
        **targets_from_encoder,
    }
"""

from __future__ import annotations

import inspect
import json
import os
import pickle
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from torch.utils.data import Dataset

from earthvec.core.registry import DATASETS
from earthvec.core.structures import (
    GEO,
    PIXEL,
    BoundingBox,
    GeoMeta,
    GraphFeature,
    VectorCollection,
)
from earthvec.datasets.base import Sample, _SampleFinalizer, list_images, match_label
from earthvec.geo.raster import RasterReader
from earthvec.geo.tiling import TileGrid
from earthvec.geo.vector_io import load_vectors
from earthvec.postprocess.line_extract import (
    compact_graph,
    graph_to_collection,
    prune_spurs,
    simplify_graph,
    skeleton_to_graph,
)

_VECTOR_EXTS = (".geojson", ".shp", ".gpkg")
_JSON_EXTS = (".json",)
_PICKLE_EXTS = (".p", ".pkl", ".pickle")
_MASK_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
_ALL_LABEL_EXTS = (
    ".geojson",
    ".json",
    ".shp",
    ".gpkg",
    ".p",
    ".pkl",
    ".pickle",
    ".png",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
)


# ============================================================================ #
# label loaders
# ============================================================================ #
def load_graph_json(
    path: str,
    meta: Optional[GeoMeta] = None,
    category_id: int = 1,
) -> VectorCollection:
    """Load a graph JSON file ``{"nodes": [[x, y], ...], "edges": [[i, j], ...]}``.

    If ``"coord_space": "geo"`` is set and ``meta.transform`` is available, node coordinates
    are converted to pixel space.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _graph_from_dict(data, meta=meta, category_id=category_id)


def _graph_from_dict(
    data: Dict[str, Any],
    meta: Optional[GeoMeta] = None,
    category_id: int = 1,
) -> VectorCollection:
    nodes = np.asarray(data.get("nodes", []), dtype=np.float64).reshape(-1, 2)
    edges = np.asarray(data.get("edges", []), dtype=np.int64).reshape(-1, 2)
    coord_space = str(data.get("coord_space", PIXEL)).lower()
    if coord_space == GEO and meta is not None and meta.transform is not None and len(nodes):
        nodes = meta.geo_to_pixel(nodes)
    raw_scores = data.get("edge_scores")
    edge_scores = None if raw_scores is None else np.asarray(raw_scores, dtype=np.float64)
    nodes, clean_e = compact_graph(nodes, edges)
    if len(clean_e) == 0:
        return VectorCollection([], meta, PIXEL)
    if edge_scores is not None and len(edge_scores) == len(edges) and len(clean_e) == len(edges):
        order = np.lexsort((np.sort(edges, 1)[:, 1], np.sort(edges, 1)[:, 0]))
        edge_scores = edge_scores[order]
    else:
        edge_scores = None
    score = float(np.mean(edge_scores)) if edge_scores is not None and len(edge_scores) else 1.0
    feat = GraphFeature(nodes, clean_e, edge_scores=edge_scores, category_id=category_id, score=score)
    return VectorCollection([feat], meta, PIXEL)


def load_pickle_graph(
    path: str,
    meta: Optional[GeoMeta] = None,
    swap_xy: bool = False,
    category_id: int = 1,
) -> VectorCollection:
    """Load a CityScale-style pickle graph ``{node_tuple: [neighbor_tuples, ...]}``.

    Also accepts a pickled ``{"nodes": ..., "edges": ...}`` dict or a ``networkx.Graph``
    with ``pos`` node attributes.

    Parameters
    ----------
    swap_xy:
        Swap ``(row, col)`` tuples into EarthVec ``(x, y) = (col, row)`` pixel coordinates.
        Set ``True`` for official Sat2Graph / CityScale pickles; keep ``False`` when node
        tuples are already ``(x, y)``.
    """
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, dict) and "nodes" in obj and "edges" in obj:
        vc = _graph_from_dict(obj, meta=meta, category_id=category_id)
        if swap_xy and len(vc):
            vc = vc.map_coords(lambda c: c[:, ::-1])
        return vc

    if hasattr(obj, "nodes") and hasattr(obj, "edges") and not isinstance(obj, dict):
        # networkx.Graph fallback
        feat = GraphFeature.from_networkx(obj, category_id=category_id)
        if swap_xy and len(feat.nodes):
            feat = feat.map_coords(lambda c: c[:, ::-1])
        nodes, edges = compact_graph(feat.nodes, feat.edges)
        if len(edges) == 0:
            return VectorCollection([], meta, PIXEL)
        return VectorCollection([GraphFeature(nodes, edges, category_id=category_id)], meta, PIXEL)

    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported pickle graph payload in {path!r}: {type(obj).__name__}")

    lookup: Dict[Tuple[float, float], int] = {}
    coords: List[Tuple[float, float]] = []
    edges_list: List[Tuple[int, int]] = []

    def _node_id(pt: Sequence[Any]) -> int:
        a, b = float(pt[0]), float(pt[1])
        xy = (b, a) if swap_xy else (a, b)
        idx = lookup.get(xy)
        if idx is None:
            idx = len(coords)
            lookup[xy] = idx
            coords.append(xy)
        return idx

    for node, neighbors in obj.items():
        u = _node_id(node)
        for nb in neighbors:
            v = _node_id(nb)
            if u != v:
                edges_list.append((u, v))

    nodes_arr = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    edges_arr = np.asarray(edges_list, dtype=np.int64).reshape(-1, 2)
    nodes_arr, edges_arr = compact_graph(nodes_arr, edges_arr)
    if len(edges_arr) == 0:
        return VectorCollection([], meta, PIXEL)
    return VectorCollection([GraphFeature(nodes_arr, edges_arr, category_id=category_id)], meta, PIXEL)


def mask_to_line_vectors(
    mask: np.ndarray,
    meta: Optional[GeoMeta] = None,
    threshold: float = 0.5,
    prune_length: float = 0.0,
    simplify_tolerance: float = 0.0,
    as_lines: bool = False,
    category_id: int = 1,
) -> VectorCollection:
    """Convert a binary road mask into a pixel-space graph :class:`VectorCollection`.

    Supports ``bool``, ``{0, 1}``, ``{0, 255}`` integer masks, float probability masks, and
    3-channel RGB road masks (e.g. DeepGlobe).
    """
    from skimage.morphology import skeletonize

    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.size == 0:
        return VectorCollection([], meta, PIXEL)
    if arr.dtype == np.bool_:
        bw = arr
    elif np.issubdtype(arr.dtype, np.integer):
        bw = arr > (127 if int(arr.max()) > 1 else 0)
    else:
        bw = arr > threshold

    if not bw.any():
        return VectorCollection([], meta, PIXEL)

    nodes, edges = skeleton_to_graph(skeletonize(bw))
    if prune_length > 0 and len(edges):
        nodes, edges = prune_spurs(nodes, edges, prune_length)
    if simplify_tolerance > 0 and len(edges):
        nodes, edges = simplify_graph(nodes, edges, simplify_tolerance)
    return graph_to_collection(nodes, edges, meta=meta, as_lines=as_lines, category_id=category_id)


def _is_graph_json_file(path: str) -> bool:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return (
        isinstance(data, dict)
        and "nodes" in data
        and "edges" in data
        and data.get("type") != "FeatureCollection"
    )


def _detect_label_type(label: Any, label_type: str) -> str:
    if label_type != "auto":
        return label_type
    if isinstance(label, np.ndarray):
        return "mask"
    if not isinstance(label, (str, os.PathLike)):
        return "object"
    ext = os.path.splitext(os.fspath(label))[1].lower()
    if ext in _PICKLE_EXTS:
        return "pickle"
    if ext in _MASK_EXTS:
        return "mask"
    if ext in _VECTOR_EXTS:
        return "vector"
    if ext in _JSON_EXTS:
        return "graph_json" if _is_graph_json_file(os.fspath(label)) else "vector"
    raise ValueError(f"Cannot infer line label format for {label!r}; set label_type explicitly")


def load_line_vectors(
    label: Any,
    meta: Optional[GeoMeta] = None,
    label_type: str = "auto",
    category_field: Optional[str] = None,
    category_id: int = 1,
    swap_pickle_xy: bool = False,
    mask_threshold: float = 0.5,
    mask_prune_length: float = 0.0,
    mask_simplify_tolerance: float = 0.0,
    as_lines: bool = False,
) -> VectorCollection:
    """Load line / road-graph labels from a file, mask array, callable or :class:`VectorCollection`."""
    if label is None:
        return VectorCollection([], meta, PIXEL)
    if callable(label):
        sig = inspect.signature(label)
        n_params = sum(
            1
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        )
        label = label(meta) if n_params >= 1 else label()
        if label is None:
            return VectorCollection([], meta, PIXEL)
    if isinstance(label, VectorCollection):
        vc = label
        if vc.coord_space == GEO and meta is not None and meta.transform is not None:
            vc = vc.to_pixel(meta)
        return VectorCollection(vc.features, meta, PIXEL)

    kind = _detect_label_type(label, label_type)
    if kind == "mask":
        if isinstance(label, (str, os.PathLike)):
            with RasterReader(os.fspath(label), [1]) as r:
                arr = r.read()[..., 0]
        else:
            arr = np.asarray(label)
        return mask_to_line_vectors(
            arr,
            meta=meta,
            threshold=mask_threshold,
            prune_length=mask_prune_length,
            simplify_tolerance=mask_simplify_tolerance,
            as_lines=as_lines,
            category_id=category_id,
        )

    path = os.fspath(label)
    if kind == "graph_json":
        return load_graph_json(path, meta=meta, category_id=category_id)
    if kind == "pickle":
        return load_pickle_graph(path, meta=meta, swap_xy=swap_pickle_xy, category_id=category_id)
    if kind == "vector":
        to_pixel = meta is not None and meta.transform is not None
        vc = load_vectors(path, meta=meta, to_pixel=to_pixel, category_field=category_field)
        if vc.coord_space == GEO:
            vc = vc.to_pixel(meta) if to_pixel else VectorCollection(vc.features, meta, PIXEL)
        return VectorCollection(vc.features, meta, PIXEL)
    raise ValueError(f"Unknown label_type {kind!r}")


# ============================================================================ #
# dataset
# ============================================================================ #
def _crop_mask_array(arr: np.ndarray, x0: int, y0: int, cw: int, ch: int) -> np.ndarray:
    if arr.ndim == 3:
        arr = arr[..., 0]
    out = np.zeros((ch, cw), dtype=arr.dtype)
    H, W = arr.shape[:2]
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + cw, W), min(y0 + ch, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out


@DATASETS.register("line_vector")
class LineVectorDataset(Dataset, _SampleFinalizer):
    """Generic dataset for line / road-network vectorization.

    Can be constructed from:

    1. A directory tree (``root``, optional ``split``, ``image_dir``, ``label_dir``),
    2. Explicit ``items=[(image_path, label), ...]`` pairs, or
    3. ``image_paths`` paired with ``label_paths`` or ``label_fn(image_path, meta)``.

    Each label may be a GeoJSON / Shapefile / GeoPackage, a graph JSON
    (``{"nodes": [...], "edges": [...]}``), a CityScale-style pickle graph
    (``{node_tuple: [neighbor_tuples, ...]}``), a binary road mask (raster file or
    ``np.ndarray``), a :class:`VectorCollection`, or ``None``.

    Parameters
    ----------
    tile_size:
        When set, serves fixed ``tile_size x tile_size`` crops using ``crop_mode``
        (``"random"``, ``"grid"``, or ``"center"``). Vectors are clipped to the crop and
        translated to local pixel coordinates; mask rasters are streamed lazily per window.
    overlap:
        Overlap in pixels between adjacent tiles when ``crop_mode="grid"``.
    samples_per_epoch:
        Optional fixed epoch length in ``crop_mode="random"`` (draws random images/windows).
        Defaults to one random crop per image when ``None``.
    transforms:
        Synchronised image + vector transforms (list of configs or callable).
    target_encoder:
        Encoder name / config / callable (e.g. ``"centerline"`` or ``"graph"``).
    normalize:
        Normalisation mode or dict for :class:`~earthvec.datasets.transforms.ToTensor`.
    """

    def __init__(
        self,
        root: Optional[str] = None,
        split: Optional[str] = None,
        image_dir: str = "images",
        label_dir: Optional[str] = "labels",
        items: Optional[Sequence[Tuple[str, Any]]] = None,
        image_paths: Optional[Sequence[str]] = None,
        label_paths: Optional[Sequence[Any]] = None,
        label_fn: Optional[Callable[[str, GeoMeta], Any]] = None,
        label_type: str = "auto",
        label_exts: Sequence[str] = _ALL_LABEL_EXTS,
        tile_size: Optional[int] = None,
        overlap: int = 0,
        crop_mode: str = "random",
        mode: Optional[str] = None,
        samples_per_epoch: Optional[int] = None,
        bands: Optional[Sequence[int]] = None,
        category_field: Optional[str] = None,
        category_id: int = 1,
        swap_pickle_xy: bool = False,
        mask_threshold: float = 0.5,
        mask_prune_length: float = 0.0,
        mask_simplify_tolerance: float = 0.0,
        as_lines: bool = False,
        cache_labels: bool = True,
        transforms: Any = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
        pickle_bottom_origin: bool = False,
    ) -> None:
        self._init_finalizer(transforms, target_encoder, normalize)
        resolved_mode = mode if mode is not None else crop_mode
        if resolved_mode not in ("random", "grid", "center"):
            raise ValueError(f"crop_mode must be 'random', 'grid', or 'center', got {resolved_mode!r}")

        self.label_fn = label_fn
        self.label_type = label_type
        self.tile_size = int(tile_size) if tile_size is not None else None
        self.overlap = int(overlap)
        self.crop_mode = resolved_mode
        self.samples_per_epoch = int(samples_per_epoch) if samples_per_epoch is not None else None
        self.bands = bands
        self.category_field = category_field
        self.category_id = int(category_id)
        self.swap_pickle_xy = bool(swap_pickle_xy)
        self.pickle_bottom_origin = bool(pickle_bottom_origin)
        self.mask_threshold = float(mask_threshold)
        self.mask_prune_length = float(mask_prune_length)
        self.mask_simplify_tolerance = float(mask_simplify_tolerance)
        self.as_lines = bool(as_lines)
        self.cache_labels = bool(cache_labels)
        self._label_cache: Dict[int, VectorCollection] = {}

        if items is not None:
            self.image_paths = [os.fspath(p) for p, _ in items]
            self._labels: List[Any] = [lab for _, lab in items]
        elif image_paths is not None:
            self.image_paths = [os.fspath(p) for p in image_paths]
            if label_paths is not None:
                if len(label_paths) != len(self.image_paths):
                    raise ValueError("label_paths must have the same length as image_paths")
                self._labels = list(label_paths)
            else:
                self._labels = [None] * len(self.image_paths)
        elif root is not None:
            base = os.path.join(root, split) if split else root
            img_root = image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir)
            self.image_paths = list_images(img_root)
            if label_fn is None and label_dir is not None:
                lab_root = label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir)
                self._labels = [
                    match_label(p, lab_root, label_exts) if os.path.isdir(lab_root) else None
                    for p in self.image_paths
                ]
            else:
                self._labels = [None] * len(self.image_paths)
        else:
            raise ValueError("Provide one of 'items', 'image_paths', or 'root'")

        if not self.image_paths:
            raise ValueError("No images found for LineVectorDataset")

        self.metas: List[GeoMeta] = []
        self.grids: List[TileGrid] = []
        for p in self.image_paths:
            with RasterReader(p, bands) as r:
                meta = r.meta
            self.metas.append(meta)
            if self.tile_size is not None:
                self.grids.append(TileGrid(meta.height, meta.width, self.tile_size, self.overlap))
        self.index: List[Tuple[int, int]] = (
            [(i, t.index) for i, g in enumerate(self.grids) for t in g] if self.tile_size is not None else []
        )

    def __len__(self) -> int:
        if self.tile_size is None:
            return len(self.image_paths)
        if self.crop_mode == "grid":
            return len(self.index)
        if self.crop_mode == "random" and self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.image_paths)

    # ------------------------------------------------------------------ #
    def _raw_label(self, img_idx: int) -> Any:
        if self.label_fn is not None:
            return self.label_fn(self.image_paths[img_idx], self.metas[img_idx])
        return self._labels[img_idx]

    def _is_mask_source(self, raw: Any) -> bool:
        if raw is None or isinstance(raw, VectorCollection) or callable(raw):
            return False
        if isinstance(raw, np.ndarray):
            return True
        if isinstance(raw, (str, os.PathLike)):
            if self.label_type == "mask":
                return True
            if self.label_type == "auto":
                return os.path.splitext(os.fspath(raw))[1].lower() in _MASK_EXTS
        return False

    def _full_vectors(self, img_idx: int) -> VectorCollection:
        if self.cache_labels and img_idx in self._label_cache:
            return self._label_cache[img_idx]
        raw = self._raw_label(img_idx)
        vc = load_line_vectors(
            raw,
            meta=self.metas[img_idx],
            label_type=self.label_type,
            category_field=self.category_field,
            category_id=self.category_id,
            swap_pickle_xy=self.swap_pickle_xy,
            mask_threshold=self.mask_threshold,
            mask_prune_length=self.mask_prune_length,
            mask_simplify_tolerance=self.mask_simplify_tolerance,
            as_lines=self.as_lines,
        )
        if self.pickle_bottom_origin:
            # Convert once in full-image coordinates, before caching, clipping or augmentation.
            height = self.metas[img_idx].height
            vc = vc.map_coords(lambda xy: np.column_stack((xy[:, 0], height - xy[:, 1])))
        if self.cache_labels:
            self._label_cache[img_idx] = vc
        return vc

    def _window_vectors(self, img_idx: int, x0: int, y0: int, cw: int, ch: int, win_meta: GeoMeta) -> VectorCollection:
        meta = self.metas[img_idx]
        full_window = x0 == 0 and y0 == 0 and cw == meta.width and ch == meta.height

        # Stream mask rasters / arrays lazily per window so large scenes stay fast and low-memory.
        if not full_window and img_idx not in self._label_cache:
            raw = self._raw_label(img_idx)
            if self._is_mask_source(raw):
                if isinstance(raw, (str, os.PathLike)):
                    with RasterReader(os.fspath(raw), [1]) as r:
                        mask_win = r.read_window(x0, y0, cw, ch)[..., 0]
                else:
                    mask_win = _crop_mask_array(np.asarray(raw), x0, y0, cw, ch)
                return mask_to_line_vectors(
                    mask_win,
                    meta=win_meta,
                    threshold=self.mask_threshold,
                    prune_length=self.mask_prune_length,
                    simplify_tolerance=self.mask_simplify_tolerance,
                    as_lines=self.as_lines,
                    category_id=self.category_id,
                )

        vc = self._full_vectors(img_idx)
        if full_window:
            return VectorCollection(vc.features, win_meta, PIXEL)
        if not len(vc):
            return VectorCollection([], win_meta, PIXEL)
        sub = vc.clip(BoundingBox(x0, y0, x0 + cw, y0 + ch)).translate(-x0, -y0)
        return VectorCollection(sub.features, win_meta, PIXEL)

    def _select_window(self, index: int) -> Tuple[int, int, int, int, int]:
        if self.tile_size is None:
            meta = self.metas[index]
            return index, 0, 0, meta.width, meta.height
        ts = self.tile_size
        if self.crop_mode == "grid":
            img_idx, tidx = self.index[index]
            tile = self.grids[img_idx][tidx]
            return img_idx, tile.col_off, tile.row_off, ts, ts
        if self.crop_mode == "center":
            meta = self.metas[index]
            return index, (meta.width - ts) // 2, (meta.height - ts) // 2, ts, ts
        # random crop
        img_idx = random.randrange(len(self.image_paths)) if self.samples_per_epoch is not None else index
        meta = self.metas[img_idx]
        x0 = random.randint(0, meta.width - ts) if meta.width >= ts else -random.randint(0, ts - meta.width)
        y0 = random.randint(0, meta.height - ts) if meta.height >= ts else -random.randint(0, ts - meta.height)
        return img_idx, x0, y0, ts, ts

    def load_raw(self, index: int) -> Sample:
        img_idx, x0, y0, cw, ch = self._select_window(index)
        meta = self.metas[img_idx]
        full_window = x0 == 0 and y0 == 0 and cw == meta.width and ch == meta.height
        win_meta = meta if full_window else meta.window(x0, y0, cw, ch)
        with RasterReader(self.image_paths[img_idx], self.bands) as r:
            image = r.read_window(x0, y0, cw, ch)
        vc = self._window_vectors(img_idx, x0, y0, cw, ch, win_meta)
        return {
            "image": image,
            "vectors": vc,
            "meta": win_meta,
            "path": self.image_paths[img_idx],
            "window": (x0, y0, cw, ch),
        }

    def __getitem__(self, index: int) -> Sample:
        return self.finalize(self.load_raw(index))


__all__ = [
    "LineVectorDataset",
    "load_graph_json",
    "load_pickle_graph",
    "mask_to_line_vectors",
    "load_line_vectors",
]
