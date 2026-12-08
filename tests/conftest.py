"""Shared pytest fixtures: synthetic georeferenced scenes (coordinator-owned).

Workers may *use* these fixtures but should not edit this file.
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    yield


def make_building_scene(height: int = 256, width: int = 256, n: int = 8, seed: int = 0):
    """Return ``(image uint8[H,W,3], mask uint8[H,W], polygons list[Polygon])`` with
    axis-aligned / rotated rectangular 'buildings' on a textured background."""
    from shapely import affinity
    from shapely.geometry import box

    rng = np.random.default_rng(seed)
    img = (rng.normal(90, 12, (height, width, 3))).clip(0, 255).astype(np.uint8)
    polys = []
    tries = 0
    while len(polys) < n and tries < 200:
        tries += 1
        w, h = rng.integers(14, 40, 2)
        x, y = rng.integers(4, width - w - 4), rng.integers(4, height - h - 4)
        p = box(float(x), float(y), float(x + w), float(y + h))
        if rng.random() < 0.4:
            p = affinity.rotate(p, float(rng.uniform(-30, 30)), origin="centroid")
        if any(p.buffer(3).intersects(q) for q in polys):
            continue
        if p.bounds[0] < 1 or p.bounds[1] < 1 or p.bounds[2] > width - 1 or p.bounds[3] > height - 1:
            continue
        polys.append(p)
    from earthvec.postprocess.polygonize import rasterize_polygons

    mask = rasterize_polygons(polys, height, width)
    img[mask > 0] = np.array([200, 190, 180], np.uint8)
    return img, mask, polys


@pytest.fixture
def building_scene():
    return make_building_scene()


@pytest.fixture
def geo_scene(tmp_path):
    """A georeferenced GeoTIFF + mask GeoTIFF + GeoJSON labels (EPSG:32650, 0.5 m)."""
    from earthvec.core.structures import PolygonFeature, VectorCollection
    from earthvec.geo import make_geometa, write_raster

    img, mask, polys = make_building_scene(300, 260, 10, seed=1)
    meta = make_geometa(300, 260, 500000.0, 3000000.0, 0.5, "EPSG:32650")
    d = tmp_path / "scene"
    (d / "img").mkdir(parents=True)
    (d / "mask").mkdir()
    (d / "vec").mkdir()
    img_path = write_raster(str(d / "img" / "tile_1.tif"), img, meta)
    mask_path = write_raster(str(d / "mask" / "tile_1.tif"), mask, meta)
    vc = VectorCollection([PolygonFeature(p) for p in polys], meta)
    vec_path = vc.save(str(d / "vec" / "tile_1.geojson"))
    return {
        "dir": str(d),
        "image": img,
        "mask": mask,
        "polygons": polys,
        "meta": meta,
        "image_path": img_path,
        "mask_path": mask_path,
        "vector_path": vec_path,
    }
