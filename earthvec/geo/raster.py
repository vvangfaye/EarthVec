"""Raster reading with windowed streaming for huge GeoTIFF / COG files.

``RasterReader`` uses rasterio when available and transparently falls back to OpenCV/PIL
for plain images (PNG/JPG/BMP...), which then carry an identity-free :class:`GeoMeta`.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from earthvec.core.structures import GeoMeta

_PLAIN_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def _has_rasterio() -> bool:
    try:
        import rasterio  # noqa: F401

        return True
    except Exception:
        return False


def require_rasterio(feature: str = "this feature"):
    try:
        import rasterio

        return rasterio
    except Exception as e:  # pragma: no cover
        raise ImportError(
            f"rasterio is required for {feature}. Install with `pip install earthvec[geo]`."
        ) from e


class RasterReader:
    """Read whole rasters or windows, returning ``(H, W, C)`` arrays.

    Parameters
    ----------
    path:
        Raster file path (GeoTIFF/COG/VRT or a plain image).
    bands:
        1-based band indices to read (default: the first three bands, or all if fewer).
    """

    def __init__(self, path: str, bands: Optional[Sequence[int]] = None) -> None:
        self.path = os.fspath(path)
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        ext = os.path.splitext(self.path)[1].lower()
        self._use_rasterio = _has_rasterio()
        self._ds = None
        self._array: Optional[np.ndarray] = None
        if self._use_rasterio:
            import rasterio
            from rasterio.errors import NotGeoreferencedWarning, RasterioIOError

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", NotGeoreferencedWarning)
                    self._ds = rasterio.open(self.path)
            except RasterioIOError:
                if ext not in _PLAIN_EXT:
                    raise
                self._use_rasterio = False
        if self._use_rasterio:
            count = self._ds.count
            self.bands = list(bands) if bands else list(range(1, min(3, count) + 1))
            self.meta = GeoMeta(
                height=self._ds.height,
                width=self._ds.width,
                crs=self._ds.crs,
                transform=self._ds.transform if self._ds.crs is not None or not self._ds.transform.is_identity else None,
                nodata=self._ds.nodata,
                count=len(self.bands),
                dtype=str(self._ds.dtypes[0]),
                path=self.path,
            )
        else:
            self._array = _read_plain(self.path)
            count = self._array.shape[2]
            self.bands = list(bands) if bands else list(range(1, min(3, count) + 1))
            self._array = self._array[..., [b - 1 for b in self.bands]]
            self.meta = GeoMeta(
                height=self._array.shape[0],
                width=self._array.shape[1],
                count=len(self.bands),
                dtype=str(self._array.dtype),
                path=self.path,
            )

    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> Tuple[int, int]:
        return self.meta.height, self.meta.width

    def read(self) -> np.ndarray:
        return self.read_window(0, 0, self.meta.width, self.meta.height)

    def read_window(
        self, col_off: int, row_off: int, width: int, height: int, fill_value: float = 0
    ) -> np.ndarray:
        """Read a window; regions outside the raster are filled with ``fill_value``."""
        col_off, row_off, width, height = int(col_off), int(row_off), int(width), int(height)
        if self._use_rasterio:
            from rasterio.windows import Window

            data = self._ds.read(
                self.bands,
                window=Window(col_off, row_off, width, height),
                boundless=True,
                fill_value=fill_value,
            )
            return np.ascontiguousarray(np.transpose(data, (1, 2, 0)))
        assert self._array is not None
        out = np.full((height, width, self._array.shape[2]), fill_value, dtype=self._array.dtype)
        H, W = self._array.shape[:2]
        r0, c0 = max(row_off, 0), max(col_off, 0)
        r1, c1 = min(row_off + height, H), min(col_off + width, W)
        if r1 > r0 and c1 > c0:
            out[r0 - row_off : r1 - row_off, c0 - col_off : c1 - col_off] = self._array[r0:r1, c0:c1]
        return out

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()
            self._ds = None

    def __enter__(self) -> "RasterReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass


def _read_plain(path: str) -> np.ndarray:
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        from PIL import Image

        img = np.asarray(Image.open(path))
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    if img.ndim == 2:
        img = img[..., None]
    return img


def load_raster(path: str, bands: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, GeoMeta]:
    """Read a full raster into memory. Returns ``(image[H, W, C], meta)``."""
    with RasterReader(path, bands) as r:
        return r.read(), r.meta


def write_raster(
    path: str, array: np.ndarray, meta: Optional[GeoMeta] = None, compress: str = "deflate"
) -> str:
    """Write ``(H, W)`` or ``(H, W, C)`` arrays as GeoTIFF (keeps CRS/transform from ``meta``)."""
    arr = array[..., None] if array.ndim == 2 else array
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if ext in _PLAIN_EXT:
        import cv2

        out = arr if arr.shape[2] == 1 else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, out)
        return path
    rasterio = require_rasterio("GeoTIFF writing")
    profile = dict(
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=arr.shape[2],
        dtype=str(arr.dtype),
        compress=compress,
    )
    if meta is not None:
        if meta.crs is not None:
            profile["crs"] = meta.crs
        if meta.transform is not None:
            profile["transform"] = meta.transform
        if meta.nodata is not None:
            profile["nodata"] = meta.nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.transpose(arr, (2, 0, 1)))
    return path


def normalize_image(
    image: np.ndarray,
    mode: str = "imagenet",
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    percentiles: Tuple[float, float] = (2.0, 98.0),
    nodata: Optional[float] = None,
) -> np.ndarray:
    """Normalise a ``(H, W, C)`` image into float32.

    ``mode``:
      * ``"imagenet"`` – scale to [0, 1] by dtype range then ImageNet mean/std.
      * ``"minmax"`` – scale to [0, 1] by dtype range.
      * ``"percentile"`` – per-band percentile stretch to [0, 1] (good for 16-bit imagery).
      * ``"meanstd"`` – use the provided ``mean``/``std`` directly on raw values.
    """
    img = image.astype(np.float32)
    valid = None
    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and np.isnan(nodata):
            valid = np.any(~np.isnan(img), axis=-1)
        else:
            valid = np.any(image != nodata, axis=-1)
    if mode == "meanstd":
        if mean is None or std is None:
            raise ValueError("mean and std are required for mode='meanstd'")
        img = (img - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    else:
        if mode == "percentile":
            for c in range(img.shape[2]):
                band = img[..., c]
                if valid is not None:
                    vals = band[valid]
                    vals = vals[~np.isnan(vals)]
                else:
                    vals = band[~np.isnan(band)]
                lo, hi = np.percentile(vals, percentiles) if vals.size else (0.0, 1.0)
                img[..., c] = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1)
        else:
            scale = _dtype_max(image.dtype)
            img = img / scale
        if mode == "imagenet":
            m = np.asarray(mean if mean is not None else (0.485, 0.456, 0.406), np.float32)
            s = np.asarray(std if std is not None else (0.229, 0.224, 0.225), np.float32)
            c = img.shape[2]
            m = np.resize(m, c)
            s = np.resize(s, c)
            img = (img - m) / s
    if valid is not None:
        img[~valid] = 0
        if isinstance(nodata, (float, np.floating)) and np.isnan(nodata):
            img = np.nan_to_num(img, nan=0.0)
    return img


def _dtype_max(dtype: np.dtype) -> float:
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).max) if dtype != np.uint16 else 65535.0
    return 1.0


__all__ = ["RasterReader", "load_raster", "write_raster", "normalize_image", "require_rasterio"]
