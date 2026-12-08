"""Dataset foundations.

Two families are provided:

* **Patch / tiled datasets** (:class:`VectorPatchDataset`, :class:`TiledRasterVectorDataset`) –
  map-style datasets that return ready-to-train samples. They cover chip datasets such as
  CrowdAI as well as large scenes (Inria, WHU-Building, GLH-Water ...), with optional
  HoliTracer-style multi-scale context stacks.
* **Geo datasets** (:class:`GeoRasterDataset`, :class:`GeoVectorDataset`) – TorchGeo-style
  datasets indexed by geographic :class:`BoundingBox` queries and combinable with ``&``
  (intersection) and ``|`` (union). Wrap them with :class:`GeoSampleDataset` + a sampler from
  :mod:`earthvec.datasets.samplers` to train directly on GeoTIFF + GeoPackage/Shapefile labels.

Every training sample is a dict::

    {"image": FloatTensor[C,H,W] (or [S,C,H,W]), "vectors": VectorCollection (pixel),
     "meta": GeoMeta, **targets_from_encoder}
"""

from __future__ import annotations

import abc
import glob
import os
import random
import warnings
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from earthvec.core.structures import (
    GEO,
    PIXEL,
    BoundingBox,
    GeoMeta,
    PolygonFeature,
    VectorCollection,
)
from earthvec.geo.raster import RasterReader
from earthvec.geo.tiling import TileGrid
from earthvec.geo.vector_io import load_vectors
from earthvec.postprocess.polygonize import mask_to_polygons

from .encoders import build_encoder
from .transforms import CenterCropPad, RandomCrop, ToTensor, build_transforms

Sample = Dict[str, Any]


# ============================================================================ #
# collate
# ============================================================================ #
def collate_fn(samples: List[Sample]) -> Dict[str, Any]:
    """Stack tensors of equal shape, keep everything else (vectors, metas, ...) as lists."""
    out: Dict[str, Any] = {}
    for k in samples[0].keys():
        vals = [s.get(k) for s in samples]
        if all(isinstance(v, torch.Tensor) for v in vals) and len({tuple(v.shape) for v in vals}) == 1:
            out[k] = torch.stack(vals, 0)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            out[k] = torch.tensor(vals)
        else:
            out[k] = vals
    return out


# ============================================================================ #
# shared sample finalisation
# ============================================================================ #
class _SampleFinalizer:
    """Apply augmentation -> tensor conversion -> target encoding."""

    def _init_finalizer(
        self,
        transforms: Optional[Union[Callable, Sequence[Any]]] = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
    ) -> None:
        self.transforms = build_transforms(transforms) if isinstance(transforms, (list, tuple)) else transforms
        self.target_encoder = build_encoder(target_encoder)
        norm = {"mode": normalize} if isinstance(normalize, str) else dict(normalize or {"mode": "imagenet"})
        self.to_tensor = ToTensor(**norm)

    def finalize(self, sample: Sample) -> Sample:
        if self.transforms is not None:
            sample = self.transforms(sample)
        sample = self.to_tensor(sample)
        if sample.get("vectors") is None:
            sample["vectors"] = VectorCollection([], sample.get("meta"))
        if self.target_encoder is not None:
            sample = self.target_encoder(sample)
        return sample


# ============================================================================ #
# patch datasets
# ============================================================================ #
class VectorPatchDataset(Dataset, _SampleFinalizer):
    """Image chips with vector labels.

    Parameters
    ----------
    items:
        ``[(image_path, VectorCollection | callable -> VectorCollection | None), ...]``.
        Geo-space collections are converted to the pixel space of the image.
    tile_size:
        If set, images are randomly cropped (``random_crop=True``) or centre-cropped/padded.
    """

    def __init__(
        self,
        items: Sequence[Tuple[str, Any]],
        tile_size: Optional[int] = None,
        random_crop: bool = True,
        bands: Optional[Sequence[int]] = None,
        transforms: Any = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
    ) -> None:
        self._init_finalizer(transforms, target_encoder, normalize)
        self.items = list(items)
        self.tile_size = tile_size
        self.random_crop = random_crop
        self.bands = bands

    def __len__(self) -> int:
        return len(self.items)

    def load_raw(self, index: int) -> Sample:
        path, vectors = self.items[index]
        with RasterReader(path, self.bands) as r:
            image, meta = r.read(), r.meta
        vc = vectors() if callable(vectors) else vectors
        if vc is None:
            vc = VectorCollection([], meta)
        if vc.coord_space == GEO:
            vc = vc.to_pixel(meta)
        vc = VectorCollection(vc.features, meta, PIXEL)
        sample: Sample = {"image": image, "vectors": vc, "meta": meta, "path": path}
        if self.tile_size is not None:
            crop = RandomCrop(self.tile_size) if self.random_crop else CenterCropPad(self.tile_size)
            sample = crop(sample)
        return sample

    def __getitem__(self, index: int) -> Sample:
        return self.finalize(self.load_raw(index))


class TiledRasterVectorDataset(Dataset, _SampleFinalizer):
    """Large rasters with vector or mask labels, served as fixed-size tiles.

    Each image is covered by a :class:`TileGrid`; in ``mode="random"`` every item draws a
    random window from a random image (``samples_per_epoch`` items per epoch), in
    ``mode="grid"`` items enumerate every grid tile deterministically.

    ``label_fn(image_path, meta)`` returns the labels of one image: a pixel- or geo-space
    :class:`VectorCollection`, a label-mask ``np.ndarray``, or the *path* of a label raster
    (read lazily per window). Polygons are extracted from masks per tile.

    With ``multiscale_factors=(1, 3, 6)`` the image is returned as a context stack
    ``[S, C, tile, tile]`` (each window centred on the tile and resized to ``tile_size``),
    which is the input format of HoliTracer.
    """

    def __init__(
        self,
        image_paths: Sequence[str],
        label_fn: Optional[Callable[[str, GeoMeta], Any]] = None,
        tile_size: int = 512,
        overlap: int = 0,
        mode: str = "random",
        samples_per_epoch: Optional[int] = None,
        multiscale_factors: Optional[Sequence[int]] = None,
        bands: Optional[Sequence[int]] = None,
        min_mask_area: float = 4.0,
        cache_labels: bool = True,
        transforms: Any = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
    ) -> None:
        self._init_finalizer(transforms, target_encoder, normalize)
        if mode not in ("random", "grid"):
            raise ValueError("mode must be 'random' or 'grid'")
        self.image_paths = list(image_paths)
        if not self.image_paths:
            raise ValueError("No images found for TiledRasterVectorDataset")
        self.label_fn = label_fn
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.mode = mode
        self.multiscale_factors = tuple(multiscale_factors) if multiscale_factors else None
        self.bands = bands
        self.min_mask_area = min_mask_area
        self.cache_labels = cache_labels
        self._label_cache: Dict[int, Any] = {}

        self.metas: List[GeoMeta] = []
        self.grids: List[TileGrid] = []
        for p in self.image_paths:
            with RasterReader(p, bands) as r:
                meta = r.meta
            self.metas.append(meta)
            self.grids.append(TileGrid(meta.height, meta.width, self.tile_size, self.overlap))
        self.index: List[Tuple[int, int]] = [(i, t.index) for i, g in enumerate(self.grids) for t in g]
        self.samples_per_epoch = int(samples_per_epoch or len(self.index))

    def __len__(self) -> int:
        return self.samples_per_epoch if self.mode == "random" else len(self.index)

    # ------------------------------------------------------------------ #
    def _labels(self, img_idx: int) -> Any:
        if self.label_fn is None:
            return None
        if self.cache_labels and img_idx in self._label_cache:
            return self._label_cache[img_idx]
        lab = self.label_fn(self.image_paths[img_idx], self.metas[img_idx])
        if isinstance(lab, VectorCollection):
            if lab.coord_space == GEO:
                lab = lab.to_pixel(self.metas[img_idx])
            lab = VectorCollection(lab.features, self.metas[img_idx], PIXEL)
        if self.cache_labels:
            self._label_cache[img_idx] = lab
        return lab

    def _window_vectors(self, img_idx: int, x0: int, y0: int, size: int) -> VectorCollection:
        lab = self._labels(img_idx)
        meta = self.metas[img_idx].window(x0, y0, size, size)
        if lab is None:
            return VectorCollection([], meta)
        if isinstance(lab, VectorCollection):
            sub = lab.clip(BoundingBox(x0, y0, x0 + size, y0 + size)).translate(-x0, -y0)
            return VectorCollection(sub.features, meta, PIXEL)
        if isinstance(lab, str):
            with RasterReader(lab, [1]) as r:
                m = r.read_window(x0, y0, size, size)[..., 0]
        else:
            lab = np.asarray(lab)
            m = np.zeros((size, size), dtype=lab.dtype)
            H, W = lab.shape[:2]
            sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + size, W), min(y0 + size, H)
            if sx1 > sx0 and sy1 > sy0:
                m[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = lab[sy0:sy1, sx0:sx1]
        return mask_to_vectors(m, meta, self.min_mask_area)

    def _read(self, img_idx: int, x0: int, y0: int) -> np.ndarray:
        import cv2

        with RasterReader(self.image_paths[img_idx], self.bands) as r:
            if not self.multiscale_factors:
                return r.read_window(x0, y0, self.tile_size, self.tile_size)
            stack = []
            for f in self.multiscale_factors:
                size = int(f * self.tile_size)
                pad = (size - self.tile_size) // 2
                win = r.read_window(x0 - pad, y0 - pad, size, size)
                if size != self.tile_size:
                    win = cv2.resize(win, (self.tile_size, self.tile_size), interpolation=cv2.INTER_AREA)
                    if win.ndim == 2:
                        win = win[..., None]
                stack.append(win)
            return np.stack(stack, 0)

    def __getitem__(self, index: int) -> Sample:
        if self.mode == "random":
            img_idx = random.randrange(len(self.image_paths))
            meta = self.metas[img_idx]
            x0 = random.randint(0, max(meta.width - self.tile_size, 0))
            y0 = random.randint(0, max(meta.height - self.tile_size, 0))
        else:
            img_idx, t = self.index[index]
            tile = self.grids[img_idx][t]
            x0, y0 = tile.col_off, tile.row_off
        sample: Sample = {
            "image": self._read(img_idx, x0, y0),
            "vectors": self._window_vectors(img_idx, x0, y0, self.tile_size),
            "meta": self.metas[img_idx].window(x0, y0, self.tile_size, self.tile_size),
            "path": self.image_paths[img_idx],
            "window": (x0, y0, self.tile_size, self.tile_size),
        }
        return self.finalize(sample)


def mask_to_vectors(mask: np.ndarray, meta: Optional[GeoMeta] = None, min_area: float = 4.0) -> VectorCollection:
    """Convert a (binary or multi-class) label mask into pixel-space polygon features.

    Binary masks (values {0, 1} or {0, 255}) produce category 1; multi-class masks keep the
    label value as ``category_id``.
    """
    values = [int(v) for v in np.unique(mask) if v != 0]
    binary = len(values) <= 1 and all(v in (1, 255) for v in values)
    feats = []
    for v in values:
        for p in mask_to_polygons(mask == v, 0.5, min_area):
            feats.append(PolygonFeature(p, 1 if binary else v))
    return VectorCollection(feats, meta, PIXEL)


def list_images(directory: str, exts: Sequence[str] = (".tif", ".tiff", ".png", ".jpg", ".jpeg")) -> List[str]:
    files: List[str] = []
    for e in exts:
        files.extend(glob.glob(os.path.join(directory, f"*{e}")))
        files.extend(glob.glob(os.path.join(directory, f"*{e.upper()}")))
    return sorted(set(files))


def match_label(image_path: str, label_dir: str, exts: Sequence[str]) -> Optional[str]:
    """Find ``label_dir/<image stem><ext>`` for the first existing extension."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    for e in exts:
        cand = os.path.join(label_dir, stem + e)
        if os.path.exists(cand):
            return cand
    return None


# ============================================================================ #
# TorchGeo-style geo datasets
# ============================================================================ #
class GeoDataset(abc.ABC):
    """Abstract dataset indexed by geographic bounding boxes (in ``self.crs``)."""

    crs: Any = None
    res: float = 1.0

    @property
    @abc.abstractmethod
    def bounds(self) -> BoundingBox: ...

    @abc.abstractmethod
    def __getitem__(self, query: BoundingBox) -> Sample: ...

    def __and__(self, other: "GeoDataset") -> "IntersectionDataset":
        return IntersectionDataset(self, other)

    def __or__(self, other: "GeoDataset") -> "UnionDataset":
        return UnionDataset(self, other)

    def regions(self) -> List[BoundingBox]:
        """Bounding boxes of the individual files / regions covered by the dataset."""
        return [self.bounds]


def _crs_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    try:
        from pyproj import CRS

        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:
        return str(a) == str(b)


class GeoRasterDataset(GeoDataset):
    """Georeferenced rasters sharing one CRS, queried by geo bounding box.

    ``paths`` may be a directory, glob pattern, file or list of files. Rasters in a different
    CRS are reprojected on the fly with ``rasterio.vrt.WarpedVRT``; overlapping rasters are
    mosaicked with ``rasterio.merge``.
    """

    def __init__(
        self,
        paths: Union[str, Sequence[str]],
        bands: Optional[Sequence[int]] = None,
        crs: Any = None,
        res: Optional[float] = None,
    ) -> None:
        import rasterio
        from rtree.index import Index

        self.files = _expand_paths(paths)
        if not self.files:
            raise FileNotFoundError(f"No rasters found in {paths}")
        self.bands = list(bands) if bands else None
        self.index = Index()
        self._bounds: List[BoundingBox] = []
        for i, f in enumerate(self.files):
            with rasterio.open(f) as ds:
                if crs is None:
                    crs = ds.crs
                if res is None:
                    res = float(abs(ds.transform.a))
                if self.bands is None:
                    self.bands = list(range(1, min(3, ds.count) + 1))
                if _crs_equal(ds.crs, crs):
                    b = BoundingBox(*ds.bounds)
                else:
                    from rasterio.warp import transform_bounds

                    b = BoundingBox(*transform_bounds(ds.crs, crs, *ds.bounds))
            self._bounds.append(b)
            self.index.insert(i, tuple(b))
        self.crs, self.res = crs, float(res)

    @property
    def bounds(self) -> BoundingBox:
        out = self._bounds[0]
        for b in self._bounds[1:]:
            out = out | b
        return out

    def regions(self) -> List[BoundingBox]:
        return list(self._bounds)

    def __getitem__(self, query: BoundingBox) -> Sample:
        import rasterio
        from affine import Affine
        from rasterio.enums import Resampling
        from rasterio.merge import merge
        from rasterio.vrt import WarpedVRT

        hits = list(self.index.intersection(tuple(query)))
        if not hits:
            raise IndexError(f"Query {query} does not intersect dataset bounds {self.bounds}")
        width = max(1, int(round(query.width / self.res)))
        height = max(1, int(round(query.height / self.res)))
        datasets = []
        try:
            for i in hits:
                ds = rasterio.open(self.files[i])
                if not _crs_equal(ds.crs, self.crs):
                    ds = WarpedVRT(ds, crs=self.crs, resampling=Resampling.bilinear)
                datasets.append(ds)
            arr, _ = merge(
                datasets,
                bounds=tuple(query),
                res=self.res,
                indexes=self.bands,
                resampling=Resampling.bilinear,
            )
        finally:
            for ds in datasets:
                ds.close()
        out = np.zeros((arr.shape[0], height, width), dtype=arr.dtype)
        h, w = min(height, arr.shape[1]), min(width, arr.shape[2])
        out[:, :h, :w] = arr[:, :h, :w]
        image = np.ascontiguousarray(np.transpose(out, (1, 2, 0)))
        meta = GeoMeta(
            height=height,
            width=width,
            crs=self.crs,
            transform=Affine(self.res, 0, query.minx, 0, -self.res, query.maxy),
            count=image.shape[2],
            dtype=str(image.dtype),
        )
        return {"image": image, "meta": meta, "bbox": query}


class GeoVectorDataset(GeoDataset):
    """Vector labels (GeoJSON / Shapefile / GeoPackage) queried by geo bounding box."""

    def __init__(
        self,
        paths: Union[str, Sequence[str]],
        crs: Any = None,
        res: float = 1.0,
        category_field: Optional[str] = None,
    ) -> None:
        import shapely

        files = _expand_paths(paths, exts=(".geojson", ".json", ".shp", ".gpkg"))
        if not files:
            raise FileNotFoundError(f"No vector files found in {paths}")
        feats = []
        for f in files:
            meta = GeoMeta(0, 0, crs=crs) if crs is not None else None
            vc = load_vectors(f, meta=meta, category_field=category_field)
            if crs is None and vc.meta is not None:
                crs = vc.meta.crs
            feats.extend(vc.features)
        self.features = feats
        self.crs, self.res = crs, res
        self.tree = shapely.STRtree([f.geometry for f in feats]) if feats else None

    @property
    def bounds(self) -> BoundingBox:
        import shapely

        if not self.features:
            raise ValueError("Empty vector dataset")
        return BoundingBox(*shapely.total_bounds([f.geometry for f in self.features]))

    def __getitem__(self, query: BoundingBox) -> Sample:
        meta = GeoMeta(0, 0, crs=self.crs)
        if self.tree is None:
            return {"vectors": VectorCollection([], meta, GEO), "bbox": query}
        idx = self.tree.query(query.to_polygon())
        vc = VectorCollection([self.features[i] for i in sorted(idx)], meta, GEO)
        return {"vectors": vc.clip(query), "bbox": query}


class IntersectionDataset(GeoDataset):
    """Spatial intersection of two geo datasets (e.g. imagery ``&`` labels)."""

    def __init__(self, a: GeoDataset, b: GeoDataset) -> None:
        if a.crs is not None and b.crs is not None and not _crs_equal(a.crs, b.crs):
            warnings.warn("IntersectionDataset: CRSs differ; reproject the vector labels to the raster CRS")
        self.datasets = [a, b]
        self.crs = a.crs if a.crs is not None else b.crs
        self.res = getattr(a, "res", 1.0)
        regions = []
        for ra in a.regions():
            for rb in b.regions():
                if ra.intersects(rb):
                    inter = ra & rb
                    if inter.area > 0:
                        regions.append(inter)
        if not regions:
            raise RuntimeError("Datasets have no spatial intersection")
        self._regions = regions

    @property
    def bounds(self) -> BoundingBox:
        out = self._regions[0]
        for r in self._regions[1:]:
            out = out | r
        return out

    def regions(self) -> List[BoundingBox]:
        return list(self._regions)

    def __getitem__(self, query: BoundingBox) -> Sample:
        out: Sample = {}
        for ds in self.datasets:
            for k, v in ds[query].items():
                if k == "vectors" and "vectors" in out:
                    out["vectors"] = out["vectors"] + v
                elif k == "meta" and "meta" in out:
                    continue
                else:
                    out[k] = v
        if "vectors" in out and "meta" in out and out["vectors"].coord_space == GEO:
            out["vectors"] = VectorCollection(out["vectors"].features, out["meta"], GEO).to_pixel(out["meta"])
        return out


class UnionDataset(GeoDataset):
    """Union of two geo datasets (the first raster intersecting a query provides the image)."""

    def __init__(self, a: GeoDataset, b: GeoDataset) -> None:
        self.datasets = [a, b]
        self.crs = a.crs
        self.res = getattr(a, "res", 1.0)

    @property
    def bounds(self) -> BoundingBox:
        return self.datasets[0].bounds | self.datasets[1].bounds

    def regions(self) -> List[BoundingBox]:
        return self.datasets[0].regions() + self.datasets[1].regions()

    def __getitem__(self, query: BoundingBox) -> Sample:
        out: Sample = {}
        for ds in self.datasets:
            if not any(r.intersects(query) for r in ds.regions()):
                continue
            for k, v in ds[query].items():
                if k == "vectors" and "vectors" in out:
                    out["vectors"] = out["vectors"] + v
                elif k in ("image", "meta") and k in out:
                    continue
                else:
                    out[k] = v
        if not out:
            raise IndexError(f"Query {query} outside both datasets")
        return out


class GeoSampleDataset(Dataset, _SampleFinalizer):
    """Map-style wrapper turning a :class:`GeoDataset` + sampler into training samples."""

    def __init__(
        self,
        dataset: GeoDataset,
        sampler: Iterable[BoundingBox],
        transforms: Any = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
    ) -> None:
        self._init_finalizer(transforms, target_encoder, normalize)
        self.dataset = dataset
        self.queries = list(sampler)

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, index: int) -> Sample:
        s = dict(self.dataset[self.queries[index]])
        if "image" not in s:
            raise KeyError("GeoSampleDataset needs a dataset that provides images (e.g. rasters & vectors)")
        if "vectors" in s and s["vectors"].coord_space == GEO and s.get("meta") is not None:
            s["vectors"] = VectorCollection(s["vectors"].features, s["meta"], GEO).to_pixel(s["meta"])
        return self.finalize(s)


def _expand_paths(
    paths: Union[str, Sequence[str]], exts: Sequence[str] = (".tif", ".tiff", ".vrt", ".jp2")
) -> List[str]:
    if isinstance(paths, (str, os.PathLike)):
        paths = [os.fspath(paths)]
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for e in exts:
                files.extend(glob.glob(os.path.join(p, "**", f"*{e}"), recursive=True))
        elif any(ch in p for ch in "*?["):
            files.extend(glob.glob(p, recursive=True))
        elif os.path.exists(p):
            files.append(p)
    return sorted(set(files))


__all__ = [
    "collate_fn",
    "VectorPatchDataset",
    "TiledRasterVectorDataset",
    "mask_to_vectors",
    "GeoDataset",
    "GeoRasterDataset",
    "GeoVectorDataset",
    "IntersectionDataset",
    "UnionDataset",
    "GeoSampleDataset",
    "list_images",
    "match_label",
]
