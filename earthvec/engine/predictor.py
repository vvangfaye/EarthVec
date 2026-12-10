"""Sliding-window inference for arbitrarily large (Geo)TIFF rasters with constant memory.

Pipeline::

    RasterReader.read_window -> normalise -> batched model.forward_raw -> model.postprocess
      -> translate to global pixel coords -> Polygon/LineStitcher -> GeoMeta.pixel_to_geo -> save
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from earthvec.core.structures import BoundingBox, GeoMeta, VectorCollection
from earthvec.geo.raster import RasterReader, normalize_image
from earthvec.geo.tiling import Tile, TileGrid
from earthvec.postprocess.stitching import LineStitcher, PolygonStitcher

logger = logging.getLogger(__name__)


def resolve_device(device: Optional[str] = "auto") -> torch.device:
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _ArrayReader:
    """Minimal in-memory stand-in for :class:`RasterReader`."""

    def __init__(self, image: np.ndarray, meta: Optional[GeoMeta]) -> None:
        if image.ndim == 2:
            image = image[..., None]
        self.image = image
        self.meta = meta or GeoMeta(height=image.shape[0], width=image.shape[1], count=image.shape[2], dtype=str(image.dtype))

    def read_window(self, col_off: int, row_off: int, width: int, height: int, fill_value: float = 0) -> np.ndarray:
        out = np.full((height, width, self.image.shape[2]), fill_value, dtype=self.image.dtype)
        H, W = self.image.shape[:2]
        r0, c0 = max(row_off, 0), max(col_off, 0)
        r1, c1 = min(row_off + height, H), min(col_off + width, W)
        if r1 > r0 and c1 > c0:
            out[r0 - row_off : r1 - row_off, c0 - col_off : c1 - col_off] = self.image[r0:r1, c0:c1]
        return out

    def close(self) -> None:
        pass


class GeoInferencePipeline:
    """Run a vectorization model over a full raster and return stitched vectors.

    Parameters
    ----------
    model:
        A :class:`~earthvec.models.base.BaseVectorizer` (or an
        :class:`~earthvec.deploy.ort_predictor.ORTPredictor`).
    tile_size, overlap:
        Sliding-window geometry in pixels. ``overlap`` should exceed the size of the objects
        you expect to be cut (e.g. 128 px for buildings at 0.3 m).
    stitcher:
        Custom stitcher; defaults to :class:`PolygonStitcher` / :class:`LineStitcher` according
        to ``model.task_type``. ``stitch_mode`` / ``snap_distance`` configure the defaults.
    normalize:
        ``"imagenet"``, ``"minmax"``, ``"percentile"`` or a dict for
        :func:`earthvec.geo.normalize_image`.
    """

    def __init__(
        self,
        model: Any,
        tile_size: int = 512,
        overlap: int = 128,
        batch_size: int = 4,
        device: Optional[str] = "auto",
        normalize: Union[str, Dict[str, Any]] = "imagenet",
        bands: Optional[Sequence[int]] = None,
        stitcher: Optional[Callable] = None,
        stitch_mode: str = "union",
        snap_distance: float = 4.0,
        min_score: float = 0.0,
        amp: bool = False,
        progress: bool = False,
        skip_empty: bool = True,
    ) -> None:
        self.model = model
        self.device = resolve_device(device)
        if isinstance(model, torch.nn.Module):
            self.model = model.to(self.device).eval()
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.batch_size = int(batch_size)
        self.norm = {"mode": normalize} if isinstance(normalize, str) else dict(normalize)
        self.bands = bands
        self.task_type = getattr(model, "task_type", "polygon")
        if stitcher is None:
            stitcher = (
                PolygonStitcher(mode=stitch_mode)
                if self.task_type == "polygon"
                else LineStitcher(snap_distance=snap_distance)
            )
        self.stitcher = stitcher
        self.min_score = min_score
        self.amp = amp and self.device.type == "cuda"
        self.progress = progress
        self.skip_empty = skip_empty
        self.multiscale = bool(getattr(model, "requires_multiscale_context", False))
        self.factors = tuple(getattr(model, "multiscale_factors", (1,))) if self.multiscale else None

    # ------------------------------------------------------------------ #
    def predict_raster(
        self,
        source: Union[str, np.ndarray],
        meta: Optional[GeoMeta] = None,
        output: Optional[str] = None,
        to_geo: bool = True,
        region: Optional[BoundingBox] = None,
    ) -> VectorCollection:
        """Vectorize a raster file or an ``(H, W, C)`` array.

        ``region`` (pixel bounding box) restricts inference to a sub-window. Returns geo
        coordinates when the raster is georeferenced and ``to_geo`` is True, else pixel coords.
        """
        reader = RasterReader(source, self.bands) if isinstance(source, (str, os.PathLike)) else _ArrayReader(source, meta)
        try:
            full_meta = reader.meta
            x_off, y_off = 0, 0
            H, W = full_meta.height, full_meta.width
            if region is not None:
                x_off = max(0, int(np.floor(region.minx)))
                y_off = max(0, int(np.floor(region.miny)))
                x1 = min(full_meta.width, int(np.ceil(region.maxx)))
                y1 = min(full_meta.height, int(np.ceil(region.maxy)))
                W, H = max(0, x1 - x_off), max(0, y1 - y_off)
                if W == 0 or H == 0:
                    empty = VectorCollection([], full_meta, "geo" if (to_geo and full_meta.transform is not None) else "pixel")
                    if output:
                        empty.save(output)
                    return empty
            grid = TileGrid(H, W, self.tile_size, self.overlap, self.factors)
            preds: List[Tuple[Tile, VectorCollection]] = []
            tiles = list(grid)
            iterator: Iterable = range(0, len(tiles), self.batch_size)
            if self.progress:
                try:
                    from tqdm import tqdm

                    iterator = tqdm(iterator, desc="tiles", unit="batch")
                except ImportError:  # pragma: no cover
                    pass
            for start in iterator:
                batch_tiles = tiles[start : start + self.batch_size]
                images, metas, keep = [], [], []
                for t in batch_tiles:
                    arr = self._read_tile(reader, grid, t, x_off, y_off)
                    if self.skip_empty and _is_empty(arr, full_meta.nodata):
                        continue
                    images.append(self._to_tensor(arr, full_meta.nodata))
                    metas.append(full_meta.window(t.col_off + x_off, t.row_off + y_off, t.width, t.height))
                    keep.append(t)
                if not images:
                    continue
                results = self._run(torch.stack(images, 0), metas)
                for t, vc in zip(keep, results):
                    if self.min_score > 0:
                        vc = vc.with_min_score(self.min_score)
                    preds.append((t, vc.translate(t.col_off, t.row_off)))
            vectors = self.stitcher(preds, H, W)
            vectors = vectors.clip(BoundingBox(0, 0, W, H))
            if x_off or y_off:
                vectors = vectors.translate(x_off, y_off)
            vectors.meta = full_meta
            vectors.coord_space = "pixel"
            if to_geo and full_meta.transform is not None:
                vectors = vectors.to_geo()
            if output:
                vectors.save(output)
            return vectors
        finally:
            reader.close()

    def predict_image(self, image: np.ndarray, meta: Optional[GeoMeta] = None) -> VectorCollection:
        """Single forward pass on an image that fits in one tile (no stitching)."""
        x = self._to_tensor(image if image.ndim == 3 else image[..., None], None)
        if self.multiscale:
            x = x.unsqueeze(0).expand(len(self.factors), *x.shape).contiguous()
        meta = meta or GeoMeta(image.shape[0], image.shape[1])
        return self._run(x.unsqueeze(0), [meta])[0]

    # ------------------------------------------------------------------ #
    def _read_tile(self, reader: Any, grid: TileGrid, t: Tile, x_off: int, y_off: int) -> np.ndarray:
        if not self.multiscale:
            return reader.read_window(t.col_off + x_off, t.row_off + y_off, t.width, t.height)
        import cv2

        stack = []
        for c, r, size in grid.context_windows(t):
            win = reader.read_window(c + x_off, r + y_off, size, size)
            if size != self.tile_size:
                win = cv2.resize(win, (self.tile_size, self.tile_size), interpolation=cv2.INTER_AREA)
                if win.ndim == 2:
                    win = win[..., None]
            stack.append(win)
        return np.stack(stack, 0)

    def _to_tensor(self, arr: np.ndarray, nodata: Optional[float]) -> torch.Tensor:
        if arr.ndim == 4:
            x = np.stack([normalize_image(a, nodata=nodata, **self.norm) for a in arr]).transpose(0, 3, 1, 2)
        else:
            x = normalize_image(arr, nodata=nodata, **self.norm).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(x))

    @torch.no_grad()
    def _run(self, images: torch.Tensor, metas: List[GeoMeta]) -> List[VectorCollection]:
        images = images.to(self.device)
        with torch.autocast(self.device.type, enabled=self.amp):
            outputs = self.model.forward_raw(images)
        outputs = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in outputs.items()}
        return self.model.postprocess(outputs, {"image": images, "meta": metas})


def _is_empty(arr: np.ndarray, nodata: Optional[float]) -> bool:
    a = arr[0] if arr.ndim == 4 else arr
    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and np.isnan(nodata):
            return bool(np.all(np.isnan(a)))
        return bool(np.all(a == nodata))
    return bool(a.max() == a.min() == 0)


def predict_raster(
    model: Any,
    source: Union[str, np.ndarray],
    output: Optional[str] = None,
    **kwargs: Any,
) -> VectorCollection:
    """Functional shortcut for ``GeoInferencePipeline(model, **kwargs).predict_raster(source, output=output)``."""
    return GeoInferencePipeline(model, **kwargs).predict_raster(source, output=output)


__all__ = ["GeoInferencePipeline", "predict_raster", "resolve_device"]
