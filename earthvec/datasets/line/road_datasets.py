"""Benchmark presets for road-network / line vectorization datasets.

Registered presets
------------------
* ``spacenet3_roads`` (:class:`SpaceNet3RoadsDataset`) – SpaceNet 3 Road Network Detection
  (GeoTIFF + GeoJSON road centrelines).
* ``deepglobe_roads`` (:class:`DeepGlobeRoadsDataset`) – DeepGlobe Road Extraction
  (RGB images + binary road masks converted to skeleton graphs).
* ``cityscale`` (:class:`CityScaleDataset`) – CityScale / Sat2Graph road-graph benchmark
  (RGB tiles + CityScale pickle adjacency graphs).
* ``vhr_road_centerline`` (:class:`VHRRoadCenterlineDataset`) – VHR-Road large scenes
  (high-resolution rasters + GeoJSON/Shapefile/GPKG centrelines or binary road masks).
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence, Tuple

from earthvec.core.registry import DATASETS
from earthvec.datasets.base import list_images, match_label

from .base import LineVectorDataset

_IMG_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_VEC_EXTS = (".geojson", ".json", ".shp", ".gpkg")
_MASK_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")
_GRAPH_EXTS = (".p", ".pkl", ".pickle", ".json")


def _first_existing_dir(base: str, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        cand = name if os.path.isabs(name) else os.path.join(base, name)
        if os.path.isdir(cand):
            return cand
    return None


def _split_base(root: str, split: Optional[str]) -> str:
    if split:
        cand = os.path.join(root, split)
        if os.path.isdir(cand):
            return cand
    return root


def _default_crop_mode(split: Optional[str], kwargs: dict) -> None:
    if "crop_mode" not in kwargs and "mode" not in kwargs:
        kwargs["crop_mode"] = "random" if (split in (None, "", "train")) else "grid"


@DATASETS.register("spacenet3_roads")
class SpaceNet3RoadsDataset(LineVectorDataset):
    """SpaceNet 3 Road Network Detection dataset (GeoTIFF + GeoJSON centrelines).

    Expected directory layout::

        root/
          <split>/                       # e.g. train / val / test (or root/ directly)
            RGB-PanSharpen/              # or images/ | PS-RGB/
              RGB-PanSharpen_AOI_2_Vegas_img1.tif   (or <stem>.tif)
            geojson_roads/               # or geojson/ | geojson_roads_speed/ | labels/
              spacenetroads_AOI_2_Vegas_img1.geojson (or <stem>.geojson)

    Supports both official SpaceNet 3 filename prefixes (``RGB-PanSharpen_<id>.tif`` paired
    with ``spacenetroads_<id>.geojson`` / ``geojson_roads_<id>.geojson``) and matching stems.
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: Optional[int] = 512,
        **kwargs: Any,
    ) -> None:
        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("RGB-PanSharpen", "PS-RGB", "images", "img"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"SpaceNet3 image directory not found under {base!r} (expected RGB-PanSharpen/ or images/)"
            )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("geojson_roads", "geojson_roads_speed", "geojson", "labels"))
        )
        images = list_images(img_root, _IMG_EXTS)
        pairs: List[Tuple[str, Optional[str]]] = []
        for img in images:
            lab = self._match_spacenet_label(img, lab_root) if lab_root and os.path.isdir(lab_root) else None
            pairs.append((img, lab))
        _default_crop_mode(split, kwargs)
        kwargs.setdefault("label_type", "vector")
        super().__init__(items=pairs, tile_size=tile_size, **kwargs)

    @staticmethod
    def _match_spacenet_label(image_path: str, label_dir: str) -> Optional[str]:
        direct = match_label(image_path, label_dir, _VEC_EXTS)
        if direct is not None:
            return direct
        stem = os.path.splitext(os.path.basename(image_path))[0]
        for img_pre in ("RGB-PanSharpen_", "PS-RGB_", "MUL-PanSharpen_"):
            if stem.startswith(img_pre):
                suffix = stem[len(img_pre) :]
                for lab_pre in ("spacenetroads_", "geojson_roads_", "geojson_roads_speed_", ""):
                    for ext in _VEC_EXTS:
                        cand = os.path.join(label_dir, lab_pre + suffix + ext)
                        if os.path.exists(cand):
                            return cand
        return None


@DATASETS.register("deepglobe_roads")
class DeepGlobeRoadsDataset(LineVectorDataset):
    """DeepGlobe Road Extraction dataset (1024 x 1024 RGB + binary road masks).

    Binary road masks are converted on the fly into topological road graphs via
    :func:`~earthvec.postprocess.line_extract.skeleton_to_graph`.

    Supported directory layouts::

        # Layout A (separate subdirectories):
        root/<split>/images/<id>_sat.jpg   (or <id>.png / .tif)
        root/<split>/masks/<id>_mask.png   (or <id>.png / .tif)

        # Layout B (official flat archive):
        root/<split>/<id>_sat.jpg
        root/<split>/<id>_mask.png
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: Optional[int] = 512,
        mask_prune_length: float = 5.0,
        mask_simplify_tolerance: float = 1.0,
        **kwargs: Any,
    ) -> None:
        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("images", "img"))
        )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("masks", "mask", "gt", "labels"))
        )

        if img_root is not None and os.path.isdir(img_root):
            images = list_images(img_root, _IMG_EXTS)
            search_lab = lab_root if lab_root and os.path.isdir(lab_root) else img_root
        else:
            # Official flat layout: <id>_sat.jpg and <id>_mask.png in the same folder
            all_imgs = list_images(base, _IMG_EXTS)
            sat_imgs = [p for p in all_imgs if "_sat." in os.path.basename(p).lower()]
            images = sat_imgs if sat_imgs else [p for p in all_imgs if "_mask." not in os.path.basename(p).lower()]
            search_lab = lab_root if lab_root and os.path.isdir(lab_root) else base

        pairs: List[Tuple[str, Optional[str]]] = [
            (img, self._match_deepglobe_mask(img, search_lab)) for img in images
        ]
        _default_crop_mode(split, kwargs)
        kwargs.setdefault("label_type", "mask")
        super().__init__(
            items=pairs,
            tile_size=tile_size,
            mask_prune_length=mask_prune_length,
            mask_simplify_tolerance=mask_simplify_tolerance,
            **kwargs,
        )

    @staticmethod
    def _match_deepglobe_mask(image_path: str, mask_dir: str) -> Optional[str]:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        base_id = stem[:-4] if stem.lower().endswith("_sat") else stem
        for candidate_stem in (f"{base_id}_mask", base_id, stem):
            for ext in _MASK_EXTS:
                cand = os.path.join(mask_dir, candidate_stem + ext)
                if os.path.exists(cand) and os.path.abspath(cand) != os.path.abspath(image_path):
                    return cand
        return None


@DATASETS.register("cityscale")
class CityScaleDataset(LineVectorDataset):
    """CityScale / Sat2Graph road-graph dataset (2048 x 2048 RGB + pickle road graphs).

    Supported directory layouts::

        # Layout A (split subdirectories):
        root/<split>/images/region_<id>_sat.png       (or <stem>.png)
        root/<split>/graphs/region_<id>_refine_gt_graph.p (or <stem>.p/.pkl/.json)

        # Layout B (official flat archive + optional data_split.json):
        root/data_split.json                          # {"train": [...], "valid": [...], "test": [...]}
        root/20cities/region_<id>_sat.png             (or root/region_<id>_sat.png)
        root/20cities/region_<id>_refine_gt_graph.p

    Parameters
    ----------
    swap_xy:
        Official CityScale pickle graphs store nodes as ``(row, col)``; ``swap_xy=True``
        (default) converts them to EarthVec ``(x, y) = (col, row)`` pixel coordinates. Set
        ``False`` if your pickle graphs already use ``(x, y)`` coordinates.
    """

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
        split_dir = os.path.join(root, split) if split else None
        has_split_dir = split_dir is not None and os.path.isdir(split_dir)
        base = split_dir if has_split_dir else (_first_existing_dir(root, ("20cities",)) or root)

        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else (_first_existing_dir(base, ("images", "img")) or base)
        )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else (_first_existing_dir(base, ("graphs", "labels")) or base)
        )

        images = list_images(img_root, _IMG_EXTS)
        # Filter out auxiliary mask/vis PNGs when stored flat alongside *_sat.png
        sat_only = [p for p in images if "_sat." in os.path.basename(p).lower()]
        if sat_only:
            images = sat_only

        # Apply official data_split.json when no per-split folder exists
        split_file = os.path.join(root, "data_split.json")
        if not has_split_dir and split and os.path.isfile(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                splits = json.load(f)
            key = "valid" if split == "val" and "valid" in splits else split
            if key in splits:
                allowed = {str(x) for x in splits[key]}
                images = [p for p in images if self._region_id(p) in allowed]

        pairs: List[Tuple[str, Optional[str]]] = [
            (img, self._match_cityscale_graph(img, lab_root)) for img in images
        ]
        _default_crop_mode(split, kwargs)
        kwargs.setdefault("swap_pickle_xy", swap_xy)
        super().__init__(items=pairs, tile_size=tile_size, **kwargs)

    @staticmethod
    def _region_id(path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.startswith("region_"):
            rest = stem[len("region_") :]
            return rest.split("_")[0]
        return stem

    @staticmethod
    def _match_cityscale_graph(image_path: str, graph_dir: str) -> Optional[str]:
        direct = match_label(image_path, graph_dir, _GRAPH_EXTS)
        if direct is not None:
            return direct
        stem = os.path.splitext(os.path.basename(image_path))[0]
        prefix = stem[:-4] if stem.lower().endswith("_sat") else stem
        for suffix in ("_refine_gt_graph", "_graph_gt", "_gt_graph", ""):
            for ext in _GRAPH_EXTS:
                cand = os.path.join(graph_dir, prefix + suffix + ext)
                if os.path.exists(cand):
                    return cand
        return None


@DATASETS.register("vhr_road_centerline")
class VHRRoadCenterlineDataset(LineVectorDataset):
    """VHR-Road large-scene dataset adapted for road centreline / graph vectorization.

    Supports high-resolution rasters (e.g. 12,500 x 12,500 px, 0.2 m GSD) paired with either
    vector centreline labels (GeoJSON / Shapefile / GeoPackage) or binary road masks
    (streamed lazily per window and skeletonised via :func:`skeleton_to_graph`).

    Expected directory layout::

        root/
          <split>/                    # train / val / test (or root/ directly)
            img/                      # or images/  (*.tif / *.tiff / *.png)
            vec/                      # or geojson/ | labels/  (*.geojson / .shp / .gpkg)
            # OR
            mask/                     # or masks/   (*.tif / *.png binary road mask)
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        label_type: str = "auto",
        tile_size: Optional[int] = 512,
        overlap: int = 0,
        mask_prune_length: float = 5.0,
        mask_simplify_tolerance: float = 1.0,
        **kwargs: Any,
    ) -> None:
        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("img", "images"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"VHR-Road image directory not found under {base!r} (expected img/ or images/)"
            )

        if label_dir is not None:
            lab_root = label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir)
        elif label_type == "mask":
            lab_root = _first_existing_dir(base, ("mask", "masks", "gt"))
        elif label_type == "vector":
            lab_root = _first_existing_dir(base, ("vec", "geojson", "vectors", "labels"))
        else:
            lab_root = _first_existing_dir(base, ("vec", "geojson", "vectors", "labels", "mask", "masks", "gt"))

        images = list_images(img_root, _IMG_EXTS)
        exts = _MASK_EXTS if label_type == "mask" else (_VEC_EXTS if label_type == "vector" else _VEC_EXTS + _MASK_EXTS)
        pairs: List[Tuple[str, Optional[str]]] = [
            (img, match_label(img, lab_root, exts) if lab_root and os.path.isdir(lab_root) else None)
            for img in images
        ]
        _default_crop_mode(split, kwargs)
        super().__init__(
            items=pairs,
            label_type=label_type,
            tile_size=tile_size,
            overlap=overlap,
            mask_prune_length=mask_prune_length,
            mask_simplify_tolerance=mask_simplify_tolerance,
            **kwargs,
        )


__all__ = [
    "SpaceNet3RoadsDataset",
    "DeepGlobeRoadsDataset",
    "CityScaleDataset",
    "VHRRoadCenterlineDataset",
]
