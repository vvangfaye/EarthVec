"""Local road and river benchmark adapters."""

from __future__ import annotations

import json
import os
from typing import Any, Optional, Sequence

import numpy as np

from earthvec.core.registry import DATASETS
from earthvec.core.structures import GEO, PIXEL, GeoMeta, VectorCollection
from earthvec.datasets.base import list_images, match_label
from earthvec.geo.crs import reproject_coords
from earthvec.geo.raster import RasterReader
from earthvec.geo.vector_io import load_vectors
from earthvec.postprocess.line_extract import graph_to_collection, prune_spurs, simplify_graph, skeleton_to_graph

from .base import LineVectorDataset, load_graph_json
from .road_datasets import (
    SpaceNet3RoadsDataset,
    _default_crop_mode,
    _first_existing_dir,
)

_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_MASK_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".TIF", ".TIFF", ".PNG")
_VECTOR_EXTS = (".geojson", ".json", ".shp", ".gpkg")
_GRAPH_EXTS = (".p", ".pkl", ".pickle") + _VECTOR_EXTS


def _base(root: str, split: Optional[str]) -> str:
    if split:
        names = [split, split.capitalize(), split.lower(), split.upper()]
        if split.lower() in ("val", "valid", "validation"):
            names.extend(("val", "valid", "validation", "Val", "Valid"))
        for name in names:
            path = os.path.join(root, name)
            if os.path.isdir(path):
                return path
    return os.fspath(root)


def _directory(base: str, explicit: Optional[str], candidates: Sequence[str]) -> Optional[str]:
    if explicit is not None:
        return explicit if os.path.isabs(explicit) else os.path.join(base, explicit)
    return _first_existing_dir(base, candidates)


class _VectorLoader:
    def __init__(self, path: str, category_field: Optional[str] = None) -> None:
        self.path = path
        self.category_field = category_field

    def __call__(self, meta: GeoMeta) -> VectorCollection:
        if self.path.lower().endswith((".geojson", ".json")):
            with open(self.path, encoding="utf-8") as stream:
                data = json.load(stream)
            vc = VectorCollection.from_geojson_dict(data)
            if self.category_field:
                for feature in vc:
                    feature.category_id = int(feature.properties.get(self.category_field, feature.category_id))
            if data.get("coord_space") == PIXEL:
                return VectorCollection(vc.features, meta, PIXEL)
            crs = data.get("crs") or "EPSG:4326"
            src_crs = crs.get("properties", {}).get("name", "EPSG:4326") if isinstance(crs, dict) else crs
        else:
            vc = load_vectors(self.path, category_field=self.category_field)
            src_crs = vc.meta.crs if vc.meta is not None else None
        if meta.crs is not None and src_crs is not None:
            from pyproj import CRS

            if CRS.from_user_input(src_crs) != CRS.from_user_input(meta.crs):
                vc = vc.map_coords(lambda coords: reproject_coords(coords, src_crs, meta.crs))
        vc = VectorCollection(vc.features, meta, GEO if meta.transform is not None else PIXEL)
        return vc.to_pixel(meta) if vc.coord_space == GEO else vc


class _GraphOrVectorLoader(_VectorLoader):
    def __call__(self, meta: GeoMeta) -> VectorCollection:
        if self.path.lower().endswith((".json", ".geojson")):
            with open(self.path, encoding="utf-8") as stream:
                data = json.load(stream)
            if "nodes" in data and "edges" in data:
                if data.get("coord_space") == GEO and data.get("crs") and meta.crs is not None:
                    vc = load_graph_json(self.path)
                    crs = data["crs"]
                    src_crs = crs.get("properties", {}).get("name") if isinstance(crs, dict) else crs
                    vc = vc.map_coords(lambda coords: reproject_coords(coords, src_crs, meta.crs))
                    return VectorCollection(vc.features, meta, GEO).to_pixel(meta)
                return load_graph_json(self.path, meta=meta)
        return super().__call__(meta)


@DATASETS.register("massachusetts_roads")
class MassachusettsRoadsDataset(LineVectorDataset):
    """Massachusetts binary road masks, including the official tiff/tif layout."""

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: Optional[int] = 512,
        **kwargs: Any,
    ) -> None:
        base = _base(root, split)
        images = _directory(base, image_dir, ("tiff", "sat", "images", "image", "img"))
        labels = _directory(base, label_dir, ("tif", "map", "masks", "mask", "labels", "label", "gt"))
        if images is None or not os.path.isdir(images):
            raise FileNotFoundError(f"Massachusetts Roads image directory not found under {base!r}")
        pairs = [(p, match_label(p, labels, _MASK_EXTS) if labels else None) for p in list_images(images)]
        _default_crop_mode(split, kwargs)
        kwargs.setdefault("label_type", "mask")
        super().__init__(items=pairs, tile_size=tile_size, **kwargs)


@DATASETS.register("global_scale")
class GlobalScaleDataset(LineVectorDataset):
    """2048-pixel tiles with trusted local adjacency pickles or GeoJSON roads."""

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: Optional[int] = 512,
        swap_xy: bool = True,
        **kwargs: Any,
    ) -> None:
        base = _base(root, split)
        has_split_dir = base != os.fspath(root)
        if not has_split_dir:
            base = _first_existing_dir(base, ("2048", "20cities", "tiles")) or base
        images = _directory(base, image_dir, ("images", "img", "sat")) or base
        labels = _directory(base, label_dir, ("graphs", "labels", "geojson", "vectors")) or base
        paths = list_images(images, _IMAGE_EXTS)
        sat_paths = [p for p in paths if os.path.splitext(p)[0].lower().endswith("_sat")]
        if sat_paths:
            paths = sat_paths
        else:
            paths = [p for p in paths if not os.path.splitext(p)[0].lower().endswith(("_mask", "_vis"))]
        split_file = os.path.join(root, "data_split.json")
        if not has_split_dir and split and os.path.isfile(split_file):
            with open(split_file, encoding="utf-8") as stream:
                splits = json.load(stream)
            key = split.lower()
            if key in ("val", "valid", "validation"):
                key = next((k for k in (key, "val", "valid", "validation") if k in splits), key)
            if key not in splits:
                raise ValueError(f"Split {split!r} is absent from {split_file!r}")
            allowed = {self._tile_id(str(value)) for value in splits[key]}
            paths = [p for p in paths if self._tile_id(p) in allowed]
        pairs = []
        for path in paths:
            label = self._match_graph(path, labels)
            if label and label.lower().endswith(_VECTOR_EXTS):
                label = _GraphOrVectorLoader(label, kwargs.get("category_field"))
            pairs.append((path, label))
        _default_crop_mode(split, kwargs)
        kwargs.setdefault("swap_pickle_xy", swap_xy)
        super().__init__(items=pairs, tile_size=tile_size, **kwargs)

    @staticmethod
    def _tile_id(path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0]
        for suffix in ("_refine_gt_graph", "_graph_gt", "_gt_graph", "_graph", "_sat"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        return stem[len("region_") :] if stem.startswith("region_") else stem

    @staticmethod
    def _match_graph(path: str, directory: str) -> Optional[str]:
        direct = match_label(path, directory, _GRAPH_EXTS)
        if direct:
            return direct
        stem = os.path.splitext(os.path.basename(path))[0]
        stem = stem[:-4] if stem.endswith("_sat") else stem
        for suffix in ("_refine_gt_graph", "_graph_gt", "_gt_graph", "_graph", ""):
            for ext in _GRAPH_EXTS:
                label = os.path.join(directory, stem + suffix + ext)
                if os.path.isfile(label):
                    return label
        return None


@DATASETS.register("spacenet5_roads")
class SpaceNet5RoadsDataset(SpaceNet3RoadsDataset):
    """SpaceNet 5 roads retaining speed, lanes, bridge and other feature properties."""

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: Optional[int] = 512,
        **kwargs: Any,
    ) -> None:
        base = _base(root, split)
        labels = _directory(base, label_dir, ("geojson_roads_speed", "geojson_roads", "geojson", "labels"))
        images = _directory(base, image_dir, ("PS-RGB", "RGB-PanSharpen", "images", "img"))
        if images is None or not os.path.isdir(images):
            raise FileNotFoundError(f"SpaceNet5 image directory not found under {base!r}")
        pairs = []
        for path in list_images(images, _IMAGE_EXTS):
            label = self._match_spacenet_label(path, labels) if labels else None
            pairs.append((path, _VectorLoader(label, kwargs.get("category_field")) if label else None))
        _default_crop_mode(split, kwargs)
        LineVectorDataset.__init__(self, items=pairs, tile_size=tile_size, **kwargs)


class _RiverMaskLoader:
    def __init__(self, path: str, category_id: int, threshold: float, prune: float, simplify: float, as_lines: bool):
        self.path = path
        self.category_id = category_id
        self.threshold = threshold
        self.prune = prune
        self.simplify = simplify
        self.as_lines = as_lines

    def __call__(self, meta: GeoMeta) -> VectorCollection:
        from scipy import ndimage
        from skimage.morphology import medial_axis

        with RasterReader(self.path, [1]) as reader:
            mask = reader.read()[..., 0]
        if np.issubdtype(mask.dtype, np.integer):
            binary = mask > (127 if mask.size and mask.max() > 1 else 0)
        else:
            binary = mask > self.threshold
        if not binary.any():
            return VectorCollection([], meta, PIXEL)
        skeleton, distance = medial_axis(binary, return_distance=True)
        components, count = ndimage.label(skeleton, structure=np.ones((3, 3)))
        features = []
        for component in range(1, count + 1):
            axis = components == component
            width = float(2 * distance[axis].mean())
            nodes, edges = skeleton_to_graph(axis)
            if self.prune > 0 and len(edges):
                nodes, edges = prune_spurs(nodes, edges, self.prune)
            if self.simplify > 0 and len(edges):
                nodes, edges = simplify_graph(nodes, edges, self.simplify)
            vc = graph_to_collection(nodes, edges, meta=meta, as_lines=self.as_lines, category_id=self.category_id)
            for feature in vc:
                feature.properties["mean_width_px"] = width
                features.append(feature)
        return VectorCollection(features, meta, PIXEL)


@DATASETS.register("river_centerline")
class RiverCenterlineDataset(LineVectorDataset):
    """River vectors or water-mask medial axes with component mean widths in pixels."""

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        label_type: str = "auto",
        tile_size: Optional[int] = 512,
        **kwargs: Any,
    ) -> None:
        if label_type not in ("auto", "vector", "mask"):
            raise ValueError("label_type must be 'auto', 'vector', or 'mask'")
        base = _base(root, split)
        images = _directory(base, image_dir, ("images", "img", "image", "tiff"))
        if images is None or not os.path.isdir(images):
            raise FileNotFoundError(f"River image directory not found under {base!r}")
        candidates = ("masks", "mask", "water", "labels") if label_type == "mask" else (
            "vectors", "vec", "geojson", "labels", "masks", "mask", "water"
        )
        labels = _directory(base, label_dir, candidates)
        exts = _MASK_EXTS if label_type == "mask" else _VECTOR_EXTS
        if label_type == "auto":
            exts += _MASK_EXTS
        pairs = []
        for path in list_images(images, _IMAGE_EXTS):
            label = match_label(path, labels, exts) if labels else None
            loader = None
            if label:
                if label.lower().endswith(_VECTOR_EXTS):
                    loader = _VectorLoader(label, kwargs.get("category_field"))
                else:
                    loader = _RiverMaskLoader(
                        label, kwargs.get("category_id", 1), kwargs.get("mask_threshold", 0.5),
                        kwargs.get("mask_prune_length", 0.0), kwargs.get("mask_simplify_tolerance", 0.0),
                        kwargs.get("as_lines", False),
                    )
            pairs.append((path, loader))
        _default_crop_mode(split, kwargs)
        super().__init__(items=pairs, tile_size=tile_size, **kwargs)


__all__ = ["MassachusettsRoadsDataset", "GlobalScaleDataset", "SpaceNet5RoadsDataset", "RiverCenterlineDataset"]
