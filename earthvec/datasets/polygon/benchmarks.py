"""Widely-used remote sensing polygon vectorization benchmark datasets.

Registered presets
------------------
* ``whu_building_tiles`` (:class:`WHUBuildingTilesDataset`) – WHU Building Dataset
  512 x 512 aerial tiles + binary masks lazily converted to pixel-space polygons.
* ``massachusetts_buildings`` (:class:`MassachusettsBuildingsDataset`) – Massachusetts
  Buildings Dataset (Mnih 2013, 1500 x 1500 aerial tiles + binary masks).
* ``xview2`` (:class:`XView2Dataset`) – xBD / xView2 Building Footprint & Damage
  Assessment dataset (RGB images + WKT JSON annotations with damage subtypes).
* ``airs`` (:class:`AIRSDataset`) – AIRS Aerial Imagery for Roof Segmentation
  (0.075 m VHR aerial orthophotos + binary masks or COCO JSON annotations).
* ``loveda`` (:class:`LoveDADataset`) – LoveDA Land-Cover Benchmark (Urban & Rural
  domains, 1024 x 1024 RGB + multi-class land-cover masks).
* ``open_buildings`` (:class:`OpenBuildingsDataset`) – Adapter pairing local GeoTIFF
  rasters with Google Open Buildings WKT CSVs or Microsoft Global ML Building
  Footprints (GeoJSON / GeoPackage / Shapefile).
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import shapely
from shapely import wkt as shapely_wkt
from shapely.geometry import MultiPolygon, Polygon

from earthvec.core.registry import DATASETS
from earthvec.core.structures import (
    GEO,
    PIXEL,
    BoundingBox,
    GeoMeta,
    PolygonFeature,
    VectorCollection,
)
from earthvec.geo.crs import reproject_coords
from earthvec.geo.raster import RasterReader
from earthvec.geo.vector_io import load_coco, load_vectors
from earthvec.postprocess.polygonize import make_valid_polygons, mask_to_polygons

from ..base import (
    TiledRasterVectorDataset,
    VectorPatchDataset,
    list_images,
    mask_to_vectors,
    match_label,
)

_IMG_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_MASK_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".TIF", ".TIFF", ".PNG")
_COCO_CANDIDATES = ("label.json", "annotations.json", "annotation.json")

XVIEW2_DAMAGE_MAP: Dict[str, int] = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
}

LOVEDA_CLASSES: Dict[int, str] = {
    0: "nodata",
    1: "background",
    2: "building",
    3: "road",
    4: "water",
    5: "barren",
    6: "forest",
    7: "agriculture",
}


# ============================================================================ #
# shared helpers
# ============================================================================ #
def _first_existing_dir(base: str, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        cand = name if os.path.isabs(name) else os.path.join(base, name)
        if os.path.isdir(cand):
            return cand
    return None


def _first_existing_file(base: str, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        cand = name if os.path.isabs(name) else os.path.join(base, name)
        if os.path.isfile(cand):
            return cand
    return None


def _split_base(root: str, split: Optional[str]) -> str:
    if split:
        candidates = [split, split.capitalize(), split.lower(), split.upper()]
        if split.lower() == "val":
            candidates.extend(["valid", "Valid"])
        elif split.lower() == "valid":
            candidates.extend(["val", "Val"])
        for name in dict.fromkeys(candidates):
            cand = os.path.join(root, name)
            if os.path.isdir(cand):
                return cand
    return root


def _default_tiled_mode(split: Optional[str], kwargs: Dict[str, Any]) -> None:
    if "mode" not in kwargs:
        if split in (None, "", "train") or kwargs.get("samples_per_epoch") is not None:
            kwargs["mode"] = "random"
        else:
            kwargs["mode"] = "grid"


def _crs_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    try:
        from pyproj import CRS

        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:
        return str(a) == str(b)


def _binarize_mask(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        return (arr > (127 if int(arr.max()) > 1 else 0)).astype(np.uint8)
    return (arr > 0.5).astype(np.uint8)


def _reproject_bbox(
    bounds: BoundingBox,
    src_crs: Any,
    dst_crs: Any,
    samples_per_edge: int = 8,
) -> BoundingBox:
    """Reproject a bounding box from ``src_crs`` into ``dst_crs`` via perimeter sampling."""
    xs = np.linspace(bounds.minx, bounds.maxx, samples_per_edge)
    ys = np.linspace(bounds.miny, bounds.maxy, samples_per_edge)
    pts = np.concatenate(
        [
            np.stack([xs, np.full_like(xs, bounds.miny)], axis=-1),
            np.stack([xs, np.full_like(xs, bounds.maxy)], axis=-1),
            np.stack([np.full_like(ys, bounds.minx), ys], axis=-1),
            np.stack([np.full_like(ys, bounds.maxx), ys], axis=-1),
        ],
        axis=0,
    )
    reproj = reproject_coords(pts, src_crs, dst_crs)
    return BoundingBox(
        float(reproj[:, 0].min()),
        float(reproj[:, 1].min()),
        float(reproj[:, 0].max()),
        float(reproj[:, 1].max()),
    )


class _LazyBinaryMaskLoader:
    """Picklable callable that lazily extracts pixel-space polygons from a binary mask."""

    def __init__(self, mask_path: str, min_area: float = 4.0) -> None:
        self.mask_path = mask_path
        self.min_area = float(min_area)

    def __call__(self) -> VectorCollection:
        with RasterReader(self.mask_path, [1]) as r:
            arr = r.read()[..., 0]
            meta = r.meta
        return mask_to_vectors(_binarize_mask(arr), meta, self.min_area)


class _MaskDirLabelFn:
    """Picklable ``label_fn(image_path, meta)`` matching stem-aligned mask rasters."""

    def __init__(self, label_dir: str, exts: Sequence[str] = _MASK_EXTS) -> None:
        self.label_dir = label_dir
        self.exts = tuple(exts)

    def __call__(self, image_path: str, meta: GeoMeta) -> Optional[str]:
        return match_label(image_path, self.label_dir, self.exts)


class _MaskMapLabelFn:
    """Picklable ``label_fn(image_path, meta)`` backed by an explicit ``image -> mask`` dict."""

    def __init__(self, mapping: Dict[str, Optional[str]]) -> None:
        self.mapping = mapping

    def __call__(self, image_path: str, meta: GeoMeta) -> Optional[str]:
        return self.mapping.get(image_path)


class _COCOLabelFn:
    """Picklable ``label_fn(image_path, meta)`` resolving per-image COCO polygon annotations."""

    def __init__(self, coco_file: str) -> None:
        self.coco_file = coco_file
        self._by_stem: Optional[Dict[str, VectorCollection]] = None

    def __call__(self, image_path: str, meta: GeoMeta) -> VectorCollection:
        if self._by_stem is None:
            per_image, images = load_coco(self.coco_file)
            self._by_stem = {
                os.path.splitext(os.path.basename(im["file_name"]))[0]: per_image.get(
                    im["id"], VectorCollection()
                )
                for im in images
            }
        stem = os.path.splitext(os.path.basename(image_path))[0]
        vc = self._by_stem.get(stem)
        if vc is None:
            return VectorCollection([], meta, PIXEL)
        return VectorCollection(vc.features, meta, PIXEL)


def load_xview2_json(
    path: str,
    meta: Optional[GeoMeta] = None,
    damage_classes: bool = False,
    ignore_unclassified: bool = True,
) -> VectorCollection:
    """Parse an official xBD / xView2 label JSON into pixel-space :class:`PolygonFeature`s.

    Parameters
    ----------
    path:
        Path to an xBD JSON file containing ``data["features"]["xy"]``.
    meta:
        Optional :class:`GeoMeta` attached to the returned collection.
    damage_classes:
        If ``False``, every building polygon gets ``category_id=1``. If ``True``,
        maps ``no-damage -> 1``, ``minor-damage -> 2``, ``major-damage -> 3``,
        ``destroyed -> 4``.
    ignore_unclassified:
        When ``damage_classes=True``, skip buildings with ``subtype == "un-classified"``
        (otherwise assign ``category_id=5``). Features without a ``subtype`` key
        (e.g. pre-disaster JSONs) default to ``category_id=1``.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    xy_feats = data.get("features", {}).get("xy", [])
    feats: List[PolygonFeature] = []
    for item in xy_feats:
        wkt_str = item.get("wkt")
        if not wkt_str or not isinstance(wkt_str, str):
            continue
        raw_props = dict(item.get("properties") or {})
        subtype = raw_props.get("subtype")

        if not damage_classes:
            cat_id = 1
        elif subtype is None:
            cat_id = 1
        elif subtype in XVIEW2_DAMAGE_MAP:
            cat_id = XVIEW2_DAMAGE_MAP[subtype]
        elif ignore_unclassified:
            continue
        else:
            cat_id = 5

        geom = shapely_wkt.loads(wkt_str)
        if geom.is_empty:
            continue
        if isinstance(geom, (Polygon, MultiPolygon)) and geom.is_valid:
            polys: Sequence[Union[Polygon, MultiPolygon]] = [geom]
        else:
            polys = make_valid_polygons(geom)
        for poly in polys:
            feats.append(PolygonFeature(poly, category_id=cat_id, properties=dict(raw_props)))

    return VectorCollection(feats, meta, PIXEL)


class _LazyXView2Loader:
    """Picklable lazy loader for xBD / xView2 JSON labels."""

    def __init__(self, json_path: str, damage_classes: bool = False, ignore_unclassified: bool = True) -> None:
        self.json_path = json_path
        self.damage_classes = bool(damage_classes)
        self.ignore_unclassified = bool(ignore_unclassified)

    def __call__(self) -> VectorCollection:
        return load_xview2_json(
            self.json_path,
            damage_classes=self.damage_classes,
            ignore_unclassified=self.ignore_unclassified,
        )


# ============================================================================ #
# 1. WHU Building Dataset (512 x 512 aerial tiles)
# ============================================================================ #
@DATASETS.register("whu_building_tiles")
class WHUBuildingTilesDataset(VectorPatchDataset):
    """WHU Building Dataset (Aerial Imagery 512 x 512 tiles, Ji et al., TGRS 2019).

    Lazily extracts pixel-space :class:`PolygonFeature` instances from each binary label
    tile via :func:`~earthvec.datasets.base.mask_to_vectors`.

    Supported directory layouts::

        root/
          <split>/                     # train / val / test (or flat root/)
            image/*.tif|png            # also accepts images/ or img/
            label/*.tif|png            # also accepts labels/, masks/, mask/, or gt/

    Parameters
    ----------
    root:
        Dataset root directory.
    split:
        Split subdirectory name (e.g. ``"train"``, ``"val"``, ``"test"``, or ``""`` for flat).
    image_dir, label_dir:
        Optional explicit image / mask subdirectory names or absolute paths.
    min_mask_area:
        Minimum polygon area (in pixels) retained when vectorising binary masks.
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        min_mask_area: float = 4.0,
        **kwargs: Any,
    ) -> None:
        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("image", "images", "img"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"WHU Building Tiles image directory not found under {base!r} (expected image/, images/, or img/)"
            )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("label", "labels", "masks", "mask", "gt"))
        )

        images = list_images(img_root, _IMG_EXTS)
        if not images:
            raise ValueError(f"No images found in {img_root!r} for WHUBuildingTilesDataset")

        items: List[Tuple[str, Optional[Callable[[], VectorCollection]]]] = []
        for img_path in images:
            lab_path = match_label(img_path, lab_root, _MASK_EXTS) if lab_root and os.path.isdir(lab_root) else None
            loader = _LazyBinaryMaskLoader(lab_path, min_area=min_mask_area) if lab_path is not None else None
            items.append((img_path, loader))

        self.root = root
        self.split = split
        self.min_mask_area = float(min_mask_area)
        kwargs.setdefault("random_crop", split in (None, "", "train"))
        super().__init__(items, **kwargs)


# ============================================================================ #
# 2. Massachusetts Buildings Dataset (Mnih 2013)
# ============================================================================ #
@DATASETS.register("massachusetts_buildings")
class MassachusettsBuildingsDataset(TiledRasterVectorDataset):
    """Massachusetts Buildings Dataset (Mnih 2013, 1500 x 1500 aerial tiles + binary masks).

    Supported directory layouts::

        root/<split>/tiff/*.tiff   + root/<split>/tif/*.tif
        root/<split>/sat/*.tif     + root/<split>/map/*.tif
        root/<split>/images/*.png  + root/<split>/masks/*.png

    Labels are matched to imagery by filename stem regardless of extension.

    Parameters
    ----------
    root:
        Dataset root directory.
    split:
        Split subdirectory name (``"train"``, ``"val"``, ``"test"``, or ``""`` for flat).
    image_dir, label_dir:
        Optional explicit image / mask subdirectory names or absolute paths.
    tile_size:
        Tile crop size in pixels (default ``512``).
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        tile_size: int = 512,
        **kwargs: Any,
    ) -> None:
        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("tiff", "sat", "images", "image", "img"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"Massachusetts Buildings image directory not found under {base!r} "
                "(expected tiff/, sat/, or images/)"
            )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("tif", "map", "masks", "mask", "labels", "label", "gt"))
        )

        images = list_images(img_root, _IMG_EXTS)
        label_fn = _MaskDirLabelFn(lab_root) if lab_root and os.path.isdir(lab_root) else None
        _default_tiled_mode(split, kwargs)
        self.root = root
        self.split = split
        super().__init__(images, label_fn=label_fn, tile_size=tile_size, **kwargs)


# ============================================================================ #
# 3. xBD / xView2 Building Footprint & Damage Assessment Dataset
# ============================================================================ #
@DATASETS.register("xview2")
class XView2Dataset(VectorPatchDataset):
    """xBD / xView2 Building Footprint & Damage Assessment dataset (CVPRW 2019).

    Official directory layout::

        root/
          <split>/                       # e.g. train / tier3 / test / hold (or "" for flat)
            images/*_pre_disaster.png
            images/*_post_disaster.png
            labels/*_pre_disaster.json
            labels/*_post_disaster.json

    Each label JSON stores pixel-space WKT polygons under ``data["features"]["xy"]`` with
    optional ``properties`` containing ``subtype`` and ``uid``.

    Parameters
    ----------
    root:
        Dataset root directory.
    split:
        Split subdirectory name (use ``""`` or ``None`` for flat ``root/images`` + ``root/labels``).
    disaster_phase:
        Filter images by phase: ``"all"`` (default), ``"pre"`` (``*_pre_disaster``),
        or ``"post"`` (``*_post_disaster``).
    damage_classes:
        If ``False`` (default), all building footprints receive ``category_id=1``.
        If ``True``, maps ``no-damage -> 1``, ``minor-damage -> 2``, ``major-damage -> 3``,
        ``destroyed -> 4`` while preserving ``subtype`` and ``uid`` in ``properties``.
    ignore_unclassified:
        When ``damage_classes=True``, omit buildings labelled ``"un-classified"``
        (default ``True``; if ``False``, maps them to ``category_id=5``).
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        disaster_phase: str = "all",
        damage_classes: bool = False,
        ignore_unclassified: bool = True,
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if disaster_phase not in ("all", "pre", "post"):
            raise ValueError(f"disaster_phase must be 'all', 'pre', or 'post', got {disaster_phase!r}")

        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("images", "image", "img"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"xView2 image directory not found under {base!r} (expected images/)"
            )
        lab_root = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("labels", "label"))
        )

        images = list_images(img_root, _IMG_EXTS)
        if disaster_phase == "pre":
            images = [
                p for p in images if os.path.splitext(os.path.basename(p))[0].lower().endswith("_pre_disaster")
            ]
        elif disaster_phase == "post":
            images = [
                p for p in images if os.path.splitext(os.path.basename(p))[0].lower().endswith("_post_disaster")
            ]

        items: List[Tuple[str, Optional[Callable[[], VectorCollection]]]] = []
        for img_path in images:
            lab_path = match_label(img_path, lab_root, (".json", ".JSON")) if lab_root and os.path.isdir(lab_root) else None
            loader = (
                _LazyXView2Loader(
                    lab_path,
                    damage_classes=damage_classes,
                    ignore_unclassified=ignore_unclassified,
                )
                if lab_path is not None
                else None
            )
            items.append((img_path, loader))

        self.root = root
        self.split = split
        self.disaster_phase = disaster_phase
        self.damage_classes = bool(damage_classes)
        self.ignore_unclassified = bool(ignore_unclassified)
        kwargs.setdefault("random_crop", split in (None, "", "train"))
        super().__init__(items, **kwargs)


# ============================================================================ #
# 4. AIRS Aerial Imagery for Roof Segmentation
# ============================================================================ #
@DATASETS.register("airs")
class AIRSDataset(TiledRasterVectorDataset):
    """AIRS Aerial Imagery for Roof Segmentation (0.075 m VHR aerial orthophotos).

    Supported directory layouts::

        # Mask mode:
        root/<split>/image/*.tif
        root/<split>/label/*.tif

        # COCO mode:
        root/<split>/image/*.tif
        root/<split>/label.json          # or annotations.json / annotation.json

    When ``label_type="auto"`` (default), mask mode is selected if a ``label/`` directory
    exists, otherwise COCO mode is selected if ``label.json`` / ``annotations.json`` exists.

    Parameters
    ----------
    root:
        Dataset root directory.
    split:
        Split subdirectory name (``"train"``, ``"val"``, ``"test"``, or ``""`` for flat).
    label_type:
        ``"auto"``, ``"mask"``, or ``"coco"``.
    image_dir, label_dir, coco_file:
        Optional explicit overrides for image directory, mask directory, or COCO JSON file.
    tile_size:
        Tile crop size in pixels (default ``512``).
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        label_type: str = "auto",
        image_dir: Optional[str] = None,
        label_dir: Optional[str] = None,
        coco_file: Optional[str] = None,
        tile_size: int = 512,
        **kwargs: Any,
    ) -> None:
        if label_type not in ("auto", "mask", "coco"):
            raise ValueError(f"label_type must be 'auto', 'mask', or 'coco', got {label_type!r}")

        base = _split_base(root, split)
        img_root = (
            (image_dir if os.path.isabs(image_dir) else os.path.join(base, image_dir))
            if image_dir is not None
            else _first_existing_dir(base, ("image", "images", "img"))
        )
        if img_root is None or not os.path.isdir(img_root):
            raise FileNotFoundError(
                f"AIRS image directory not found under {base!r} (expected image/ or images/)"
            )

        resolved_lab_dir = (
            (label_dir if os.path.isabs(label_dir) else os.path.join(base, label_dir))
            if label_dir is not None
            else _first_existing_dir(base, ("label", "labels", "mask", "masks", "gt"))
        )
        resolved_coco = (
            (coco_file if os.path.isabs(coco_file) else os.path.join(base, coco_file))
            if coco_file is not None
            else _first_existing_file(base, _COCO_CANDIDATES)
        )

        if label_type == "auto":
            if coco_file is not None:
                resolved_type = "coco"
            elif label_dir is not None:
                resolved_type = "mask"
            elif resolved_lab_dir is not None and os.path.isdir(resolved_lab_dir):
                resolved_type = "mask"
            elif resolved_coco is not None and os.path.isfile(resolved_coco):
                resolved_type = "coco"
            else:
                resolved_type = "none"
        else:
            resolved_type = label_type

        label_fn: Optional[Callable[[str, GeoMeta], Any]]
        if resolved_type == "mask":
            if resolved_lab_dir is None or not os.path.isdir(resolved_lab_dir):
                raise FileNotFoundError(f"AIRS mask directory not found under {base!r}")
            label_fn = _MaskDirLabelFn(resolved_lab_dir)
        elif resolved_type == "coco":
            if resolved_coco is None or not os.path.isfile(resolved_coco):
                raise FileNotFoundError(
                    f"AIRS COCO annotation file not found under {base!r} (expected label.json or annotations.json)"
                )
            label_fn = _COCOLabelFn(resolved_coco)
        else:
            label_fn = None

        images = list_images(img_root, _IMG_EXTS)
        _default_tiled_mode(split, kwargs)
        self.root = root
        self.split = split
        self.label_type = resolved_type
        super().__init__(images, label_fn=label_fn, tile_size=tile_size, **kwargs)


# ============================================================================ #
# 5. LoveDA Land-Cover Benchmark (NeurIPS 2021)
# ============================================================================ #
@DATASETS.register("loveda")
class LoveDADataset(TiledRasterVectorDataset):
    """LoveDA Land-Cover Benchmark (NeurIPS 2021 — Urban & Rural domains, 1024 x 1024).

    Class IDs in official masks:
    ``0=nodata, 1=background, 2=building, 3=road, 4=water, 5=barren, 6=forest, 7=agriculture``.

    Supported directory layouts::

        # Official domain layout:
        root/<split>/Urban/images_png/*.png   + masks_png/*.png
        root/<split>/Rural/images_png/*.png   + masks_png/*.png

        # Flat layout:
        root/<split>/images_png/*.png         + masks_png/*.png

    Parameters
    ----------
    root:
        Dataset root directory.
    split:
        Split subdirectory name (``"train"``, ``"val"``, ``"test"``, or ``"Train"``/``"Val"``/``"Test"``).
    domains:
        Domain subdirectories to include (default ``("Urban", "Rural")``).
    target_classes:
        LoveDA class IDs to vectorise into polygons (default ``(2,)`` for buildings;
        e.g. ``(4,)`` for water or ``(2, 3, 4)`` for multi-class extraction).
    remap_categories:
        When ``True`` (default), remap ``target_classes`` to contiguous ``1..K`` IDs;
        when ``False``, preserve the original LoveDA class IDs.
    tile_size:
        Tile crop size in pixels (default ``512``).
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = "train",
        domains: Union[str, Sequence[str]] = ("Urban", "Rural"),
        target_classes: Sequence[int] = (2,),
        remap_categories: bool = True,
        tile_size: int = 512,
        **kwargs: Any,
    ) -> None:
        if isinstance(domains, str):
            domains = (domains,)
        if not target_classes:
            raise ValueError("target_classes must contain at least one LoveDA class ID")

        base = _split_base(root, split)
        images: List[str] = []
        mask_map: Dict[str, Optional[str]] = {}

        found_domain = False
        for dom in domains:
            dom_dir = _first_existing_dir(base, (dom, dom.capitalize(), dom.lower()))
            if dom_dir is None:
                continue
            found_domain = True
            img_dir = _first_existing_dir(dom_dir, ("images_png", "images", "image", "img"))
            if img_dir is None:
                continue
            msk_dir = _first_existing_dir(dom_dir, ("masks_png", "masks", "mask", "gt"))
            for img_path in list_images(img_dir, _IMG_EXTS):
                images.append(img_path)
                mask_map[img_path] = match_label(img_path, msk_dir, _MASK_EXTS) if msk_dir else None

        if not found_domain:
            img_dir = _first_existing_dir(base, ("images_png", "images", "image", "img"))
            if img_dir is None:
                raise FileNotFoundError(
                    f"LoveDA image directory not found under {base!r} "
                    f"(expected {list(domains)}/images_png/ or images_png/)"
                )
            msk_dir = _first_existing_dir(base, ("masks_png", "masks", "mask", "gt"))
            for img_path in list_images(img_dir, _IMG_EXTS):
                images.append(img_path)
                mask_map[img_path] = match_label(img_path, msk_dir, _MASK_EXTS) if msk_dir else None

        if not images:
            raise ValueError(f"No LoveDA images found under {base!r} for domains={list(domains)}")

        self.root = root
        self.split = split
        self.domains = tuple(domains)
        self.target_classes = tuple(int(c) for c in target_classes)
        self.remap_categories = bool(remap_categories)
        self.class_to_category: Dict[int, int] = {
            cls_id: (idx if self.remap_categories else cls_id)
            for idx, cls_id in enumerate(self.target_classes, start=1)
        }

        _default_tiled_mode(split, kwargs)
        super().__init__(images, label_fn=_MaskMapLabelFn(mask_map), tile_size=tile_size, **kwargs)

    def _window_vectors(self, img_idx: int, x0: int, y0: int, size: int) -> VectorCollection:
        lab = self._labels(img_idx)
        meta = self.metas[img_idx].window(x0, y0, size, size)
        if lab is None:
            return VectorCollection([], meta, PIXEL)
        if isinstance(lab, str):
            with RasterReader(lab, [1]) as r:
                m = r.read_window(x0, y0, size, size)[..., 0]
        else:
            arr = np.asarray(lab)
            m = np.zeros((size, size), dtype=arr.dtype)
            h, w = arr.shape[:2]
            sx0, sy0 = max(x0, 0), max(y0, 0)
            sx1, sy1 = min(x0 + size, w), min(y0 + size, h)
            if sx1 > sx0 and sy1 > sy0:
                m[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]

        feats: List[PolygonFeature] = []
        for cls_id in self.target_classes:
            cls_mask = m == cls_id
            if not cls_mask.any():
                continue
            cat_id = self.class_to_category[cls_id]
            props = {
                "loveda_class": cls_id,
                "class_name": LOVEDA_CLASSES.get(cls_id, str(cls_id)),
            }
            for poly in mask_to_polygons(cls_mask, 0.5, self.min_mask_area):
                feats.append(PolygonFeature(poly, category_id=cat_id, properties=dict(props)))
        return VectorCollection(feats, meta, PIXEL)


# ============================================================================ #
# 6. Google Open Buildings / Microsoft Global ML Building Footprints Adapter
# ============================================================================ #
class _OpenBuildingsIndex:
    """Spatial index over building polygons (CSV WKT or GIS vector) with per-raster reprojection."""

    def __init__(
        self,
        vector_file: str,
        vector_crs: Any = "EPSG:4326",
        min_confidence: float = 0.65,
        wkt_column: str = "geometry",
        confidence_column: str = "confidence",
        category_field: Optional[str] = None,
    ) -> None:
        self.vector_file = vector_file
        self.vector_crs = vector_crs
        self.min_confidence = float(min_confidence)
        self.wkt_column = wkt_column
        self.confidence_column = confidence_column
        self.category_field = category_field

        self.features: List[PolygonFeature] = []
        self.src_crs: Any = vector_crs
        self._load()
        self.tree = shapely.STRtree([f.geometry for f in self.features]) if self.features else None

    def _load(self) -> None:
        low = self.vector_file.lower()
        if low.endswith(".csv") or low.endswith(".csv.gz"):
            self._load_csv()
        else:
            self._load_gis_vector()

    def _load_csv(self) -> None:
        opener = gzip.open if self.vector_file.lower().endswith(".csv.gz") else open
        with opener(self.vector_file, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or self.wkt_column not in reader.fieldnames:
                raise KeyError(
                    f"WKT column {self.wkt_column!r} not found in {self.vector_file!r}; "
                    f"available columns: {reader.fieldnames}"
                )
            for row in reader:
                conf = 1.0
                if self.confidence_column in row and row[self.confidence_column] not in (None, ""):
                    conf = float(row[self.confidence_column])
                    if conf < self.min_confidence:
                        continue
                wkt_str = row.get(self.wkt_column)
                if not wkt_str or not wkt_str.strip():
                    continue
                geom = shapely_wkt.loads(wkt_str)
                if geom.is_empty:
                    continue
                props: Dict[str, Any] = {}
                for k, v in row.items():
                    if k == self.wkt_column:
                        continue
                    if k == self.confidence_column and v not in (None, ""):
                        props[k] = conf
                    else:
                        props[k] = v
                cat_id = 1
                if self.category_field and row.get(self.category_field) not in (None, ""):
                    cat_id = int(row[self.category_field])
                if isinstance(geom, (Polygon, MultiPolygon)) and geom.is_valid:
                    polys: Sequence[Union[Polygon, MultiPolygon]] = [geom]
                else:
                    polys = make_valid_polygons(geom)
                for poly in polys:
                    self.features.append(
                        PolygonFeature(poly, category_id=cat_id, score=conf, properties=dict(props))
                    )
        self.src_crs = self.vector_crs

    def _load_gis_vector(self) -> None:
        vc = load_vectors(self.vector_file, meta=None, to_pixel=False, category_field=self.category_field)
        if vc.meta is not None and vc.meta.crs is not None:
            self.src_crs = vc.meta.crs
        else:
            self.src_crs = self.vector_crs
        for feat in vc.features:
            if not isinstance(feat, PolygonFeature):
                continue
            conf = feat.score
            if self.confidence_column in feat.properties and feat.properties[self.confidence_column] is not None:
                try:
                    conf = float(feat.properties[self.confidence_column])
                except (TypeError, ValueError):
                    pass
                else:
                    if conf < self.min_confidence:
                        continue
            geom = feat.geometry
            if geom.is_empty:
                continue
            if isinstance(geom, (Polygon, MultiPolygon)) and geom.is_valid:
                polys: Sequence[Union[Polygon, MultiPolygon]] = [geom]
            else:
                polys = make_valid_polygons(geom)
            for poly in polys:
                self.features.append(
                    PolygonFeature(
                        poly,
                        category_id=feat.category_id,
                        score=conf,
                        properties=dict(feat.properties),
                    )
                )

    def __call__(self, image_path: str, meta: GeoMeta) -> VectorCollection:
        if self.tree is None or not self.features:
            return VectorCollection([], meta, PIXEL)

        need_reproj = (
            meta.crs is not None
            and self.src_crs is not None
            and not _crs_equal(self.src_crs, meta.crs)
        )
        if need_reproj:
            query_box = _reproject_bbox(meta.bounds, meta.crs, self.src_crs)
        else:
            query_box = meta.bounds

        hit_indices = self.tree.query(query_box.to_polygon(), predicate="intersects")
        if len(hit_indices) == 0:
            return VectorCollection([], meta, PIXEL)

        matched: List[PolygonFeature] = []
        for idx in sorted(int(i) for i in hit_indices):
            feat = self.features[idx]
            if need_reproj:
                feat = feat.map_coords(lambda c: reproject_coords(c, self.src_crs, meta.crs))  # type: ignore[assignment]
            matched.append(feat)

        if meta.transform is not None:
            vc = VectorCollection(matched, meta, GEO).clip(meta.bounds)
            return vc.to_pixel(meta)
        return VectorCollection(matched, meta, PIXEL).clip(meta.pixel_bounds)


@DATASETS.register("open_buildings")
class OpenBuildingsDataset(TiledRasterVectorDataset):
    """Adapter for Google Open Buildings (CSV WKT) or Microsoft Global ML Building Footprints
    (GeoJSON / GeoPackage / Shapefile) paired with local GeoTIFF imagery.

    Expected inputs::

        # Option A: Google Open Buildings CSV + GeoTIFF directory
        OpenBuildingsDataset(
            image_dir="path/to/geotiffs",
            vector_file="path/to/open_buildings.csv",
            vector_crs="EPSG:4326",
            min_confidence=0.65,
        )

        # Option B: Microsoft Global ML Building Footprints GeoJSON/GPKG/SHP + root/images/
        OpenBuildingsDataset(
            root="path/to/dataset",
            vector_file="path/to/buildings.geojson",
        )

    Building polygons are indexed once in a :class:`shapely.STRtree`, spatially queried per
    GeoTIFF, reprojected from ``vector_crs`` to each raster's ``meta.crs`` via
    :func:`~earthvec.geo.reproject_coords`, clipped to the raster bounds, and converted to
    pixel coordinates.

    Parameters
    ----------
    image_dir:
        Directory containing local GeoTIFF rasters (or omit and pass ``root`` with ``images/``).
    vector_file:
        Path to building footprints (``.csv``, ``.csv.gz``, ``.geojson``, ``.json``, ``.gpkg``, ``.shp``).
    root:
        Optional dataset root directory containing ``images/`` (or ``<split>/images/``).
    split:
        Optional split subdirectory under ``root``.
    vector_crs:
        CRS of the building polygons when not embedded in the vector file (default ``"EPSG:4326"``).
    min_confidence:
        Minimum confidence threshold for rows/features carrying ``confidence_column`` (default ``0.65``).
    wkt_column:
        Column name holding WKT polygon geometry in CSV files (default ``"geometry"``).
    confidence_column:
        Column / property name holding confidence scores (default ``"confidence"``).
    category_field:
        Optional column / property name for per-feature category IDs.
    tile_size:
        Tile crop size in pixels (default ``512``).
    """

    def __init__(
        self,
        image_dir: Optional[str] = None,
        vector_file: Optional[str] = None,
        root: Optional[str] = None,
        split: Optional[str] = None,
        vector_crs: Any = "EPSG:4326",
        min_confidence: float = 0.65,
        wkt_column: str = "geometry",
        confidence_column: str = "confidence",
        category_field: Optional[str] = None,
        tile_size: int = 512,
        **kwargs: Any,
    ) -> None:
        if vector_file is None:
            raise ValueError("vector_file is required for OpenBuildingsDataset")

        base = _split_base(root, split) if root is not None else None
        if image_dir is not None:
            if os.path.isdir(image_dir):
                img_root = image_dir
            elif base is not None and os.path.isdir(os.path.join(base, image_dir)):
                img_root = os.path.join(base, image_dir)
            else:
                raise FileNotFoundError(f"OpenBuildings image_dir not found: {image_dir!r}")
        elif base is not None:
            img_root = _first_existing_dir(base, ("images", "image", "img")) or base
        else:
            raise ValueError("Provide image_dir or root for OpenBuildingsDataset")

        resolved_vec = vector_file
        if not os.path.exists(resolved_vec) and root is not None:
            for cand_base in ([base, root] if base and base != root else [root]):
                cand = os.path.join(cand_base, vector_file)
                if os.path.exists(cand):
                    resolved_vec = cand
                    break
        if not os.path.isfile(resolved_vec):
            raise FileNotFoundError(f"OpenBuildings vector_file not found: {vector_file!r}")

        images = list_images(img_root, _IMG_EXTS)
        index_fn = _OpenBuildingsIndex(
            vector_file=resolved_vec,
            vector_crs=vector_crs,
            min_confidence=min_confidence,
            wkt_column=wkt_column,
            confidence_column=confidence_column,
            category_field=category_field,
        )
        self.vector_file = resolved_vec
        self.vector_crs = index_fn.src_crs
        self.min_confidence = float(min_confidence)
        self._index = index_fn

        _default_tiled_mode(split, kwargs)
        super().__init__(images, label_fn=index_fn, tile_size=tile_size, **kwargs)


__all__ = [
    "XVIEW2_DAMAGE_MAP",
    "LOVEDA_CLASSES",
    "load_xview2_json",
    "WHUBuildingTilesDataset",
    "MassachusettsBuildingsDataset",
    "XView2Dataset",
    "AIRSDataset",
    "LoveDADataset",
    "OpenBuildingsDataset",
]
