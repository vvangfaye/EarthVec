"""Large-scene polygon datasets: Inria, SpaceNet buildings, and the HoliTracer benchmarks
(WHU-Building, GLH-Water, VHR-Road), all served as tiles from full-size rasters."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from earthvec.core.registry import DATASETS
from earthvec.core.structures import GeoMeta, VectorCollection
from earthvec.geo.vector_io import load_coco, load_vectors

from ..base import TiledRasterVectorDataset, list_images, match_label
from ..spacenet import chip_directories, chip_label

_MASK_EXTS = (".tif", ".tiff", ".png", ".TIF")
_VEC_EXTS = (".geojson", ".json", ".shp", ".gpkg")


def make_label_fn(
    label_type: str,
    label_dir: Optional[str] = None,
    coco_file: Optional[str] = None,
    vector_file: Optional[str] = None,
    category_field: Optional[str] = None,
) -> Callable[[str, GeoMeta], Any]:
    """Build a ``label_fn(image_path, meta)`` for :class:`TiledRasterVectorDataset`.

    ``label_type``:
      * ``"mask"`` – per-image label raster in ``label_dir`` with the same stem (read lazily).
      * ``"vector"`` – per-image vector file in ``label_dir`` (GeoJSON/Shapefile/GPKG), or one
        global ``vector_file`` covering all images (clipped per image by CRS coordinates).
      * ``"coco"`` – a COCO JSON whose ``file_name`` matches the image basename.
    """
    if label_type == "mask":
        if not label_dir:
            raise ValueError("label_dir is required for label_type='mask'")

        def fn(path: str, meta: GeoMeta) -> Any:
            lab = match_label(path, label_dir, _MASK_EXTS)
            if lab is None:
                raise FileNotFoundError(f"No mask for {path} in {label_dir}")
            return lab

        return fn

    if label_type == "vector":
        global_vc: Dict[str, VectorCollection] = {}

        def fn(path: str, meta: GeoMeta) -> Any:
            if vector_file:
                if "vc" not in global_vc:
                    global_vc["vc"] = load_vectors(vector_file, meta=GeoMeta(0, 0, crs=meta.crs), category_field=category_field)
                vc = global_vc["vc"]
                vc = VectorCollection(vc.features, meta, vc.coord_space).clip(meta.bounds)
                return VectorCollection(vc.features, meta, "geo").to_pixel(meta)
            lab = match_label(path, label_dir or os.path.dirname(path), _VEC_EXTS)
            if lab is None:
                return VectorCollection([], meta)
            return load_vectors(lab, meta=meta, to_pixel=meta.transform is not None, category_field=category_field)

        return fn

    if label_type == "coco":
        if not coco_file:
            raise ValueError("coco_file is required for label_type='coco'")
        cache: Dict[str, Any] = {}

        def fn(path: str, meta: GeoMeta) -> Any:
            if "by_name" not in cache:
                per_image, images = load_coco(coco_file)
                cache["by_name"] = {
                    os.path.splitext(os.path.basename(im["file_name"]))[0]: per_image.get(im["id"], VectorCollection())
                    for im in images
                }
            stem = os.path.splitext(os.path.basename(path))[0]
            return cache["by_name"].get(stem, VectorCollection([], meta))

        return fn

    raise ValueError(f"Unknown label_type {label_type!r}")


@DATASETS.register("large_scene")
class LargeSceneDataset(TiledRasterVectorDataset):
    """Generic large-image polygon dataset.

    Layout::

        root/<split>/<image_dir>/*.tif         images (GeoTIFF or plain)
        root/<split>/<label_dir>/*.tif|png     masks         (label_type="mask")
        root/<split>/<label_dir>/*.geojson     vectors       (label_type="vector")
        root/<split>/<coco_file>               COCO json     (label_type="coco")
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_dir: str = "img",
        label_type: str = "mask",
        label_dir: str = "mask",
        coco_file: Optional[str] = None,
        vector_file: Optional[str] = None,
        category_field: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        base = os.path.join(root, split)
        images = list_images(os.path.join(base, image_dir))
        label_fn = make_label_fn(
            label_type,
            label_dir=os.path.join(base, label_dir),
            coco_file=os.path.join(base, coco_file) if coco_file and not os.path.isabs(coco_file) else coco_file,
            vector_file=vector_file,
            category_field=category_field,
        )
        if "mode" not in kwargs and split not in (None, "", "train") and kwargs.get("samples_per_epoch") is None:
            kwargs["mode"] = "grid"
        super().__init__(images, label_fn, **kwargs)


@DATASETS.register("whu_building")
class WHUBuildingDataset(LargeSceneDataset):
    """WHU-Building large-scene benchmark used by HoliTracer (10,000 x 10,000 px, 0.075 m).

    Layout: ``root/{train,val,test}/{img,mask}/``.
    """

    def __init__(self, root: str, split: str = "train", **kwargs: Any) -> None:
        kwargs.setdefault("tile_size", 512)
        super().__init__(root, split, image_dir="img", label_type="mask", label_dir="mask", **kwargs)


@DATASETS.register("glh_water")
class GLHWaterDataset(LargeSceneDataset):
    """GLH-Water benchmark (12,800 x 12,800 px, 0.3 m). Layout: ``root/{split}/{img,mask}/``."""

    def __init__(self, root: str, split: str = "train", **kwargs: Any) -> None:
        kwargs.setdefault("tile_size", 512)
        super().__init__(root, split, image_dir="img", label_type="mask", label_dir="mask", **kwargs)


@DATASETS.register("vhr_road")
class VHRRoadDataset(LargeSceneDataset):
    """VHR-Road polygon benchmark (12,500 x 12,500 px, 0.2 m). Layout: ``root/{split}/{img,mask}/``."""

    def __init__(self, root: str, split: str = "train", **kwargs: Any) -> None:
        kwargs.setdefault("tile_size", 512)
        super().__init__(root, split, image_dir="img", label_type="mask", label_dir="mask", **kwargs)


@DATASETS.register("inria")
class InriaDataset(LargeSceneDataset):
    """Inria Aerial Image Labeling (5000 x 5000 px GeoTIFF, 0.3 m).

    Layout (official archive): ``root/train/images/*.tif`` and ``root/train/gt/*.tif``.
    Validation is commonly the first five tiles of each city; pass ``cities``/``exclude_ids``
    to filter.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        val_ids: Sequence[int] = (1, 2, 3, 4, 5),
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("tile_size", 512)
        if "mode" not in kwargs and split not in (None, "", "train") and kwargs.get("samples_per_epoch") is None:
            kwargs["mode"] = "grid"
        self._requested_spe = kwargs.get("samples_per_epoch")
        super().__init__(root, "train" if split in ("train", "val") else split, image_dir="images", label_type="mask", label_dir="gt", **kwargs)
        if split in ("train", "val"):
            def tile_id(p: str) -> int:
                stem = os.path.splitext(os.path.basename(p))[0]
                digits = "".join(ch for ch in stem if ch.isdigit())
                return int(digits) if digits else -1

            keep = [i for i, p in enumerate(self.image_paths) if (tile_id(p) in val_ids) == (split == "val")]
            self._subset(keep)

    def _subset(self, keep: List[int]) -> None:
        self.image_paths = [self.image_paths[i] for i in keep]
        self.metas = [self.metas[i] for i in keep]
        self.grids = [self.grids[i] for i in keep]
        self._label_cache = {}
        self.index = [(i, t.index) for i, g in enumerate(self.grids) for t in g]
        self.samples_per_epoch = int(self._requested_spe or len(self.index))


@DATASETS.register("spacenet_buildings")
class SpaceNetBuildingDataset(LargeSceneDataset):
    """SpaceNet building footprints (GeoTIFF + GeoJSON with the same stem).

    AWS ``AOI_*/PS-RGB`` and ``geojson_buildings`` pairs can be filtered by ``aois``.
    Flat layout: ``root/<split>/images/*.tif`` and ``root/<split>/geojson/*.geojson``. Labels are
    reprojected into each image's pixel grid using its CRS and geotransform.
    """

    def __init__(
        self, root: str, split: str = "train", aois: Optional[Sequence[str]] = None,
        category_field: Optional[str] = None, vector_file: Optional[str] = None, **kwargs: Any,
    ) -> None:
        base = os.path.join(root, split) if split and os.path.isdir(os.path.join(root, split)) else root
        self.label_paths = {}
        for images, labels in chip_directories(
            base, aois, ("images", "PS-RGB", "RGB-PanSharpen"), ("geojson", "geojson_buildings")
        ):
            for image in images:
                self.label_paths[image] = chip_label(
                    image, labels, ("geojson_buildings_", "buildings_"), _VEC_EXTS
                ) if labels else None

        def label_fn(path, meta):
            label = self.label_paths[path]
            if not label:
                return VectorCollection([], meta)
            return load_vectors(label, meta=meta, to_pixel=meta.transform is not None, category_field=category_field)

        loader = make_label_fn("vector", vector_file=vector_file, category_field=category_field) if vector_file else label_fn
        kwargs.setdefault("tile_size", 512)
        if split and split != "train" and kwargs.get("samples_per_epoch") is None:
            kwargs.setdefault("mode", "grid")
        TiledRasterVectorDataset.__init__(self, list(self.label_paths), loader, **kwargs)


__all__ = [
    "make_label_fn",
    "LargeSceneDataset",
    "WHUBuildingDataset",
    "GLHWaterDataset",
    "VHRRoadDataset",
    "InriaDataset",
    "SpaceNetBuildingDataset",
]
