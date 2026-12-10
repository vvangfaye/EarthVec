"""Coordinate reference system helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import numpy as np

from earthvec.core.structures import GEO, GeoMeta, VectorCollection


@lru_cache(maxsize=128)
def _cached_transformer(src_crs: Any, dst_crs: Any):
    from pyproj import Transformer

    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def reproject_coords(coords: np.ndarray, src_crs: Any, dst_crs: Any) -> np.ndarray:
    """Reproject an ``(N, 2)`` coordinate array between CRSs with pyproj."""
    from pyproj import Transformer

    coords = np.asarray(coords, dtype=np.float64)
    if coords.size == 0:
        return coords.copy()
    try:
        tr = _cached_transformer(src_crs, dst_crs)
    except TypeError:
        tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    x, y = tr.transform(coords[..., 0], coords[..., 1])
    return np.stack([x, y], axis=-1)


def reproject_vectors(vectors: VectorCollection, dst_crs: Any) -> VectorCollection:
    """Reproject a geo-space collection into ``dst_crs``."""
    if vectors.coord_space != GEO or vectors.meta is None or vectors.meta.crs is None:
        raise ValueError("reproject_vectors requires a geo-space collection with a CRS")
    src = vectors.meta.crs
    out = vectors.map_coords(lambda c: reproject_coords(c, src, dst_crs))
    meta = vectors.meta.copy()
    meta.crs = dst_crs
    meta.transform = None  # pixel <-> geo relation is no longer valid after reprojection
    out.meta = meta
    return out


def make_geometa(
    height: int,
    width: int,
    origin_x: float,
    origin_y: float,
    pixel_size: float,
    crs: Optional[Any] = "EPSG:32650",
) -> GeoMeta:
    """Create a north-up :class:`GeoMeta` from an upper-left origin and pixel size."""
    from affine import Affine

    return GeoMeta(
        height=height,
        width=width,
        crs=crs,
        transform=Affine(pixel_size, 0.0, origin_x, 0.0, -pixel_size, origin_y),
    )


def meters_to_pixels(distance_m: float, meta: Optional[GeoMeta]) -> float:
    """Convert a ground distance into pixels using the raster GSD (identity if unknown)."""
    if meta is None or meta.gsd is None or meta.gsd == 0:
        return float(distance_m)
    return float(distance_m) / meta.gsd


__all__ = ["reproject_coords", "reproject_vectors", "make_geometa", "meters_to_pixels"]
