
import numpy as np
import pytest
from shapely.geometry import box

from earthvec.core import GEO, PIXEL, PolygonFeature, VectorCollection
from earthvec.geo import (
    RasterReader,
    TileGrid,
    load_coco,
    load_raster,
    load_vectors,
    meters_to_pixels,
    normalize_image,
    reproject_vectors,
    save_coco,
    write_raster,
)
from earthvec.postprocess import mask_to_polygons, rasterize_polygons, regularize_polygon


def test_raster_window_and_meta(tmp_path, geo_scene):
    r = RasterReader(geo_scene["image_path"])
    assert r.meta.crs_string() == "EPSG:32650"
    assert r.meta.gsd == 0.5
    full = r.read()
    assert (full == geo_scene["image"]).all()
    win = r.read_window(-5, -5, 20, 20)
    assert win.shape == (20, 20, 3)
    assert (win[:5] == 0).all() and (win[5:, 5:] == full[:15, :15]).all()
    r.close()
    # plain image fallback
    p = write_raster(str(tmp_path / "a.png"), geo_scene["image"][:32, :32])
    img, meta = load_raster(p)
    assert img.shape == (32, 32, 3) and meta.transform is None and (img == geo_scene["image"][:32, :32]).all()


@pytest.mark.parametrize("ext, world_ext", [("jpg", "jgw"), ("png", "pgw")])
def test_plain_raster_streams_and_preserves_worldfile(tmp_path, ext, world_ext):
    from affine import Affine

    path = write_raster(str(tmp_path / f"image.{ext}"), np.full((32, 40, 3), 127, np.uint8))
    (tmp_path / f"image.{world_ext}").write_text("0.25\n0\n0\n-0.25\n100\n200\n")
    with RasterReader(path) as reader:
        assert reader._array is None
        assert reader.meta.transform == Affine(0.25, 0, 99.875, 0, -0.25, 200.125)
        assert reader.meta.crs is None
        assert reader.meta.gsd == pytest.approx(0.25)
        window = reader.read_window(-3, -2, 12, 10, fill_value=19)
        assert window.shape == (10, 12, 3)
        assert (window[:2] == 19).all()
        assert (window[:, :3] == 19).all()
        assert (window[2:, 3:] == 127).all()


def test_plain_raster_without_rasterio(tmp_path, monkeypatch):
    monkeypatch.setattr("earthvec.geo.raster._has_rasterio", lambda: False)
    image = np.full((12, 10, 3), 127, np.uint8)
    path = write_raster(str(tmp_path / "image.png"), image)
    with RasterReader(path) as reader:
        assert reader.meta.transform is None
        assert np.array_equal(reader.read(), image)


def test_normalize_modes():
    img = (np.random.rand(8, 8, 3) * 65535).astype(np.uint16)
    for mode in ("imagenet", "minmax", "percentile"):
        out = normalize_image(img, mode)
        assert out.dtype == np.float32 and out.shape == img.shape
    out = normalize_image(img, "minmax")
    assert out.max() <= 1.0 and out.min() >= 0.0


@pytest.mark.parametrize("ext", ["geojson", "gpkg", "shp"])
def test_vector_io_roundtrip(tmp_path, geo_scene, ext):
    meta = geo_scene["meta"]
    vc = VectorCollection([PolygonFeature(p, 1, 0.8) for p in geo_scene["polygons"]], meta)
    path = vc.save(str(tmp_path / f"out.{ext}"))
    loaded = load_vectors(path)
    assert len(loaded) == len(vc) and loaded.coord_space == GEO
    px = load_vectors(path, meta=meta, to_pixel=True)
    assert px.coord_space == PIXEL
    for a, b in zip(px, vc):
        assert a.geometry.symmetric_difference(b.geometry).area < 1e-3
        assert a.score == pytest.approx(0.8)


@pytest.mark.parametrize("ext", ["gpkg", "shp"])
def test_empty_vector_io_with_pyogrio_default(tmp_path, geo_scene, ext):
    import geopandas as gpd

    previous_engine = gpd.options.io_engine
    gpd.options.io_engine = "pyogrio"
    try:
        vectors = VectorCollection([], geo_scene["meta"]).to_geo()
        path = vectors.save(str(tmp_path / f"empty.{ext}"))
    finally:
        gpd.options.io_engine = previous_engine
    loaded = load_vectors(path)
    assert len(loaded) == 0
    assert loaded.meta.crs_string() == "EPSG:32650"


def test_coco_io(tmp_path):
    vc = VectorCollection([PolygonFeature(box(1, 1, 5, 5)), PolygonFeature(box(10, 10, 20, 12), 2)])
    path = save_coco({7: vc}, [{"id": 7, "file_name": "a.png", "height": 32, "width": 32}], str(tmp_path / "a.coco.json"))
    per_image, images = load_coco(path)
    assert images[0]["id"] == 7 and len(per_image[7]) == 2
    assert load_vectors(path)[1].category_id == 2


def test_reproject(geo_scene):
    vc = VectorCollection([PolygonFeature(geo_scene["polygons"][0])], geo_scene["meta"]).to_geo()
    wgs = reproject_vectors(vc, "EPSG:4326")
    lon, lat = wgs[0].geometry.centroid.coords[0]
    assert 110 < lon < 120 and 20 < lat < 30
    assert meters_to_pixels(5.0, geo_scene["meta"]) == pytest.approx(10.0)


def test_tile_grid_cores_partition():
    tg = TileGrid(1000, 777, 256, 64)
    area = sum(t.core.area for t in tg)
    assert area == pytest.approx(1000 * 777)
    for t in tg:
        assert t.bounds.contains(t.core)
    assert tg.owner_of(776.5, 999.5).index == len(tg) - 1
    small = TileGrid(100, 80, 256, 64, (1, 3))
    assert len(small) == 1
    (c0, r0, s0), (c1, r1, s1) = small.context_windows(small[0])
    assert (c0, r0, s0) == (0, 0, 256) and s1 == 768 and c1 == -256


def test_mask_polygon_exact_roundtrip():
    rng = np.random.default_rng(0)
    m = np.zeros((96, 96), np.uint8)
    for _ in range(5):
        x, y = rng.integers(0, 70, 2)
        w, h = rng.integers(4, 25, 2)
        m[y : y + h, x : x + w] = 1
    m[30:34, 30:34] = 0
    polys = mask_to_polygons(m, min_area=0)
    assert (rasterize_polygons(polys, 96, 96) == m).all()
    assert sum(p.area for p in polys) == pytest.approx(m.sum(), abs=2)


def test_regularize_keeps_rectangle():
    from shapely.geometry import Polygon

    noisy = Polygon([(0, 0), (5, 0.4), (10, 0), (10.3, 5), (10, 10), (5, 9.7), (0, 10), (0.2, 5)])
    reg = regularize_polygon(noisy)
    assert len(reg.exterior.coords) - 1 <= 6
    assert reg.symmetric_difference(box(0, 0, 10, 10)).area < 8
