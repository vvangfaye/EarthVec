"""Geospatial I/O: raster streaming, vector formats, CRS utilities and tiling."""

from .crs import make_geometa, meters_to_pixels, reproject_coords, reproject_vectors
from .raster import RasterReader, load_raster, normalize_image, write_raster
from .tiling import Tile, TileGrid
from .vector_io import load_coco, load_vectors, save_coco, save_vectors

__all__ = [
    "RasterReader",
    "load_raster",
    "write_raster",
    "normalize_image",
    "load_vectors",
    "save_vectors",
    "load_coco",
    "save_coco",
    "reproject_coords",
    "reproject_vectors",
    "make_geometa",
    "meters_to_pixels",
    "Tile",
    "TileGrid",
]
