"""Synthetic, CPU-only coverage of the ten benchmark adapters."""

from __future__ import annotations

import csv
import gzip
import json
import pickle
import subprocess
import sys

import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from PIL import Image
from shapely.geometry import LineString, Polygon, box, mapping
from torch.utils.data import DataLoader

from earthvec.core.structures import PIXEL, GraphFeature, VectorCollection
from earthvec.datasets import build_dataset, collate_fn
from earthvec.datasets.line import benchmarks as line_benchmarks  # noqa: F401
from earthvec.datasets.polygon import benchmarks as polygon_benchmarks  # noqa: F401
from earthvec.geo.crs import reproject_coords

NAMES = (
    "whu_building_tiles", "massachusetts_buildings", "xview2", "airs", "loveda", "open_buildings",
    "massachusetts_roads", "global_scale", "spacenet5_roads", "river_centerline",
)
LINES = NAMES[6:]
TRANSFORM = Affine(2, 0, 1000, 0, -2, 2000)


def _image(path, size=32, transform=TRANSFORM, crs="EPSG:3857"):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size, size, 3), 100, np.uint8)
    if path.suffix.lower() == ".png":
        Image.fromarray(arr).save(path)
    else:
        with rasterio.open(
            path, "w", driver="GTiff", width=size, height=size, count=3, dtype="uint8",
            transform=transform, crs=crs,
        ) as dst:
            dst.write(arr.transpose(2, 0, 1))
    return path


def _mask(path, mask=None, size=32):
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask is None:
        mask = np.zeros((size, size), np.uint8)
        mask[8:24, 8:24] = 255
    if path.suffix.lower() == ".png":
        Image.fromarray(mask).save(path)
    else:
        with rasterio.open(
            path, "w", driver="GTiff", width=mask.shape[1], height=mask.shape[0], count=1,
            dtype=str(mask.dtype), transform=TRANSFORM, crs="EPSG:3857",
        ) as dst:
            dst.write(mask, 1)
    return path


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _geojson(path, geometries, properties=None, crs="EPSG:3857", pixel=False):
    props = properties or [{} for _ in geometries]
    data = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": mapping(geom), "properties": prop}
            for geom, prop in zip(geometries, props)
        ],
    }
    if crs is not None:
        data["crs"] = {"type": "name", "properties": {"name": crs}}
    if pixel:
        data["coord_space"] = PIXEL
    return _json(path, data)


def _geo_geometry(geometry, transform=TRANSFORM):
    from shapely import ops

    return ops.transform(lambda x, y: (transform.a * np.asarray(x) + transform.c,
                                      transform.e * np.asarray(y) + transform.f), geometry)


def _build(name, root, **kwargs):
    config = {"type": name, "root": str(root), "split": "val", "tile_size": 32, **kwargs}
    return build_dataset(config, normalize="minmax")


def _case(root, name):
    base = root / "val"
    config = {}
    image_dir, label_dir = "images", "masks"
    if name == "whu_building_tiles":
        image_dir, label_dir = "image", "label"
    elif name in ("massachusetts_buildings", "massachusetts_roads"):
        image_dir, label_dir = "tiff", "tif"
    elif name == "airs":
        image_dir, label_dir = "image", "label"
    elif name == "loveda":
        base = root / "Val" / "Urban"
        image_dir, label_dir = "images_png", "masks_png"
        config["domains"] = "Urban"
    elif name == "xview2":
        label_dir = "labels"
    elif name == "global_scale":
        label_dir = "graphs"
    elif name == "spacenet5_roads":
        image_dir, label_dir = "PS-RGB", "geojson_roads_speed"
    elif name == "river_centerline":
        label_dir = "vectors"
    for index in range(3):
        stem = f"tile_{index}"
        if name == "xview2":
            stem += "_post_disaster"
        suffix = ".png" if name in ("whu_building_tiles", "xview2", "loveda", "global_scale") else ".tif"
        transform = TRANSFORM * Affine.translation(index * 100, 0) if name == "open_buildings" else TRANSFORM
        _image(base / image_dir / (stem + suffix), transform=transform)
        if index == 2 or name == "open_buildings":
            continue
        if name == "xview2":
            features = [{"wkt": box(8, 8, 24, 24).wkt, "properties": {"subtype": "major-damage", "uid": "a"}}]
            _json(base / label_dir / (stem + ".json"), {"features": {"xy": features if index == 0 else []}})
        elif name == "global_scale":
            path = base / label_dir / (stem + ".p")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump({(10, 5): [(10, 25)], (10, 25): [(10, 5)]} if index == 0 else {}, stream)
        elif name in ("spacenet5_roads", "river_centerline"):
            geom = _geo_geometry(LineString([(4.5, 16.5), (27.5, 16.5)]))
            props = {"speed_mph": 35, "lanes": 2, "bridge": "yes"} if name == "spacenet5_roads" else {"river": "local"}
            _geojson(base / label_dir / (stem + ".geojson"), [geom] if index == 0 else [], [props] if index == 0 else [])
        else:
            mask = np.zeros((32, 32), np.uint8)
            if index == 0:
                if name == "massachusetts_roads":
                    mask[14:19, 4:28] = 255
                else:
                    mask[8:24, 8:24] = 2 if name == "loveda" else 255
            label_suffix = ".png" if suffix == ".png" else ".tif"
            _mask(base / label_dir / (stem + label_suffix), mask)
    if name == "open_buildings":
        vector = _geojson(root / "buildings.geojson", [_geo_geometry(box(8, 8, 24, 24))])
        config["vector_file"] = str(vector)
    return _build(name, root, **config)


@pytest.mark.parametrize("name", NAMES)
def test_benchmarks_build_samples_empty_missing_and_collation(tmp_path, name):
    ds = _case(tmp_path, name)
    assert len(ds) == 3
    assert not getattr(ds, "_label_cache", {})
    samples = [ds[i] for i in range(3)]
    assert len(samples[0]["vectors"]) > 0
    assert len(samples[1]["vectors"]) == len(samples[2]["vectors"]) == 0
    for sample in samples:
        assert sample["image"].shape == (3, 32, 32)
        assert sample["image"].dtype == torch.float32
        assert sample["image"].isfinite().all()
        assert isinstance(sample["vectors"], VectorCollection)
        assert sample["vectors"].coord_space == PIXEL
        assert sample["meta"].height == sample["meta"].width == 32
    restored = pickle.loads(pickle.dumps(ds))
    batch = next(iter(DataLoader(restored, batch_size=3, collate_fn=collate_fn)))
    assert batch["image"].shape == (3, 3, 32, 32)
    assert len(batch["vectors"]) == len(batch["meta"]) == 3
    assert [len(vc) for vc in batch["vectors"]] == [len(s["vectors"]) for s in samples]


def test_registry_wiring_in_fresh_process():
    code = "from earthvec.datasets import DATASETS; names = " + repr(NAMES) + "; assert all(n in DATASETS for n in names)"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("name", NAMES[:5] + LINES)
def test_absent_label_directory(tmp_path, name):
    ds = _case(tmp_path, name)
    import shutil

    for directory in tmp_path.rglob("*"):
        if directory.is_dir() and directory.name in ("label", "labels", "masks", "tif", "masks_png", "graphs", "geojson_roads_speed", "vectors"):
            shutil.rmtree(directory)
    ds = _build(name, tmp_path, **({"domains": "Urban"} if name == "loveda" else {}))
    assert all(len(ds[i]["vectors"]) == 0 for i in range(len(ds)))
    assert next(iter(DataLoader(ds, batch_size=3, collate_fn=collate_fn)))["image"].shape[0] == 3


@pytest.mark.parametrize("name", ("massachusetts_buildings", "massachusetts_roads"))
@pytest.mark.parametrize("layout", (("tiff", "tif", ".tiff"), ("images", "masks", ".png")))
def test_massachusetts_layouts_splits_and_windows(tmp_path, name, layout):
    images, masks, ext = layout
    for split in ("train", "valid", "test"):
        _image(tmp_path / split / images / ("scene" + ext), size=64)
        mask = np.zeros((64, 64), np.uint8)
        mask[10:55, 43:48] = 255
        _mask(tmp_path / split / masks / "scene.tif", mask)
    ds = _build(name, tmp_path)
    assert len(ds) == 4
    assert ds[1]["window"] == (32, 0, 32, 32)
    if ext == ".png":
        assert ds[1]["meta"].transform is None
    else:
        assert ds[1]["meta"].transform == TRANSFORM * Affine.translation(32, 0)
    assert len(ds[1]["vectors"]) > 0
    for feature in ds[1]["vectors"]:
        assert 0 <= feature.geometry.bounds[0] <= feature.geometry.bounds[2] <= 32
    train = _build(name, tmp_path, split="train")
    assert len(train) == (1 if name == "massachusetts_roads" else 4)
    test = _build(name, tmp_path, split="test")
    assert len(test) == 4 and "/test/" in test[0]["path"]


@pytest.mark.parametrize("value", (1, 255))
def test_whu_binary_masks_and_min_area(tmp_path, value):
    _image(tmp_path / "val" / "image" / "a.png")
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = value
    mask[1, 1] = value
    _mask(tmp_path / "val" / "label" / "a.png", mask)
    ds = _build("whu_building_tiles", tmp_path, min_mask_area=4)
    assert len(ds[0]["vectors"]) == 1
    assert ds[0]["vectors"][0].category_id == 1


def test_xview2_phase_wkt_damage_and_unclassified(tmp_path):
    for phase in ("pre", "post"):
        stem = f"event_{phase}_disaster"
        _image(tmp_path / "train" / "images" / (stem + ".png"))
        features = []
        subtypes = ("no-damage", "minor-damage", "major-damage", "destroyed", "un-classified", None)
        for index, subtype in enumerate(subtypes):
            props = {"uid": str(index)}
            if subtype is not None:
                props["subtype"] = subtype
            features.append({"wkt": box(2 + index * 3, 4, 4 + index * 3, 9).wkt, "properties": props})
        features += [{"wkt": "POLYGON EMPTY"}, {"properties": {"uid": "no-wkt"}}]
        _json(tmp_path / "train" / "labels" / (stem + ".json"), {"features": {"xy": features}})
    all_ds = _build("xview2", tmp_path, split="train")
    assert len(all_ds) == 2
    for phase in ("pre", "post"):
        ds = _build("xview2", tmp_path, split="train", disaster_phase=phase, damage_classes=True)
        assert len(ds) == 1 and phase in ds[0]["path"]
        assert [f.category_id for f in ds[0]["vectors"]] == [1, 2, 3, 4, 1]
        assert ds[0]["vectors"][3].properties == {"subtype": "destroyed", "uid": "3"}
    ds = _build("xview2", tmp_path, split="train", disaster_phase="post", damage_classes=True, ignore_unclassified=False)
    assert [f.category_id for f in ds[0]["vectors"]] == [1, 2, 3, 4, 5, 1]
    assert {f.category_id for f in all_ds[0]["vectors"]} == {1}
    with pytest.raises(ValueError, match="disaster_phase"):
        _build("xview2", tmp_path, disaster_phase="during")
    loader = DataLoader(ds, batch_size=1, num_workers=1, collate_fn=collate_fn)
    assert len(next(iter(loader))["vectors"][0]) == 6


def test_xview2_multipolygon_and_invalid_polygon(tmp_path):
    _image(tmp_path / "val" / "images" / "a_post_disaster.png")
    _json(tmp_path / "val" / "labels" / "a_post_disaster.json", {"features": {"xy": [
        {"wkt": "MULTIPOLYGON (((2 2, 6 2, 6 6, 2 6, 2 2)), ((10 10, 14 10, 14 14, 10 14, 10 10)))"},
        {"wkt": "POLYGON ((18 18, 24 24, 18 24, 24 18, 18 18))"},
    ]}})
    sample = _build("xview2", tmp_path)[0]
    assert len(sample["vectors"]) >= 2
    assert all(feature.geometry.is_valid for feature in sample["vectors"])


@pytest.mark.parametrize("explicit", (False, True))
def test_airs_coco_multiple_images_and_empty(tmp_path, explicit):
    for index in range(3):
        _image(tmp_path / "val" / "image" / f"tile_{index}.tif")
    coco = _json(tmp_path / "val" / "annotations.json", {
        "images": [{"id": i + 1, "file_name": f"subdir/tile_{i}.png", "height": 32, "width": 32} for i in range(2)],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "segmentation": [[4, 5, 20, 5, 20, 22, 4, 22]], "iscrowd": 0}],
        "categories": [{"id": 3, "name": "roof"}],
    })
    ds = _build("airs", tmp_path, **({"label_type": "coco", "coco_file": str(coco)} if explicit else {}))
    assert ds.label_type == "coco"
    assert ds.label_fn._by_stem is None
    assert ds[0]["vectors"][0].category_id == 3
    assert np.allclose(ds[0]["vectors"][0].geometry.bounds, (4, 5, 20, 22))
    assert len(ds[1]["vectors"]) == len(ds[2]["vectors"]) == 0
    assert next(iter(DataLoader(ds, batch_size=3, collate_fn=collate_fn)))["image"].shape == (3, 3, 32, 32)


@pytest.mark.parametrize("remap", (False, True))
def test_loveda_domains_classes_and_remapping(tmp_path, remap):
    for domain in ("Urban", "Rural"):
        _image(tmp_path / "Train" / domain / "images_png" / "same.png")
        mask = np.zeros((32, 32), np.uint8)
        mask[2:10, 2:10] = 2
        mask[15:27, 15:27] = 4
        mask[2:10, 20:28] = 1
        _mask(tmp_path / "Train" / domain / "masks_png" / "same.png", mask)
    ds = _build("loveda", tmp_path, split="train", target_classes=(4, 2), remap_categories=remap, mode="grid")
    assert len(ds) == 2
    for index in range(2):
        features = ds[index]["vectors"]
        assert [f.category_id for f in features] == ([1, 2] if remap else [4, 2])
        assert [f.properties for f in features] == [
            {"loveda_class": 4, "class_name": "water"}, {"loveda_class": 2, "class_name": "building"},
        ]
    urban = _build("loveda", tmp_path, split="Train", domains="Urban", mode="grid")
    assert len(urban) == 1 and "/Urban/" in urban[0]["path"]
    assert urban[0]["vectors"][0].category_id == 1
    assert next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_fn)))["image"].shape[0] == 2
    with pytest.raises(ValueError, match="target_classes"):
        _build("loveda", tmp_path, target_classes=())


def test_loveda_flat_test_layout_and_nodata(tmp_path):
    _image(tmp_path / "Test" / "images_png" / "a.png")
    _mask(tmp_path / "Test" / "masks_png" / "a.png", np.zeros((32, 32), np.uint8))
    ds = _build("loveda", tmp_path, split="test")
    assert len(ds) == 1 and len(ds[0]["vectors"]) == 0


@pytest.mark.parametrize("compressed", (False, True))
def test_open_buildings_csv_confidence_reprojection_and_windows(tmp_path, compressed):
    transform = Affine(200, 0, 1000000, 0, -200, 2000000)
    _image(tmp_path / "images" / "a.tif", size=64, transform=transform)
    pixel = Polygon([(36.5, 4.5), (50.5, 4.5), (50.5, 18.5), (36.5, 18.5)])
    geo = _geo_geometry(pixel, transform)
    wgs84 = Polygon(reproject_coords(np.asarray(geo.exterior.coords), "EPSG:3857", "EPSG:4326"))
    vector = tmp_path / ("buildings.csv.gz" if compressed else "buildings.csv")
    opener = gzip.open if compressed else open
    with opener(vector, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["geometry", "confidence", "id", "class"])
        writer.writeheader()
        writer.writerows([
            {"geometry": wgs84.wkt, "confidence": 0.9, "id": "high", "class": 7},
            {"geometry": wgs84.wkt, "confidence": 0.3, "id": "low", "class": 8},
            {"geometry": "POLYGON EMPTY", "confidence": 1.0, "id": "empty", "class": 1},
        ])
    ds = _build("open_buildings", tmp_path, split=None, vector_file=vector.name, category_field="class", mode="grid")
    assert len(ds) == 4 and len(ds[0]["vectors"]) == 0
    sample = ds[1]
    assert sample["window"] == (32, 0, 32, 32)
    assert sample["meta"].transform == transform * Affine.translation(32, 0)
    assert len(sample["vectors"]) == 1
    feature = sample["vectors"][0]
    assert feature.category_id == 7 and feature.score == pytest.approx(0.9)
    assert feature.properties["confidence"] == pytest.approx(0.9)
    assert feature.properties["id"] == "high"
    assert np.allclose(feature.geometry.bounds, (4.5, 4.5, 18.5, 18.5), atol=1e-7)
    assert next(iter(DataLoader(ds, batch_size=4, collate_fn=collate_fn)))["image"].shape[0] == 4


@pytest.mark.parametrize("format", ("geojson", "gpkg"))
def test_open_buildings_gis_crs_and_confidence(tmp_path, format):
    _image(tmp_path / "images" / "a.tif")
    geometries = [_geo_geometry(box(5.5, 6.5, 20.5, 22.5))] * 2
    properties = [{"confidence": 0.85, "source": "GIS", "category": 9}, {"confidence": 0.1, "source": "low", "category": 2}]
    path = _geojson(tmp_path / "buildings.geojson", geometries, properties)
    if format == "gpkg":
        gpd = pytest.importorskip("geopandas")
        frame = gpd.read_file(path)
        path = tmp_path / "buildings.gpkg"
        frame.to_file(path, driver="GPKG")
    ds = _build("open_buildings", tmp_path, split=None, vector_file=str(path), category_field="category", mode="grid")
    assert len(ds[0]["vectors"]) == 1
    feature = ds[0]["vectors"][0]
    assert feature.category_id == 9 and feature.properties["source"] == "GIS"
    assert feature.score == pytest.approx(0.85)
    assert np.allclose(feature.geometry.bounds, (5.5, 6.5, 20.5, 22.5))


@pytest.mark.parametrize("format", ("csv", "geojson"))
def test_open_buildings_empty_index(tmp_path, format):
    _image(tmp_path / "images" / "a.tif")
    if format == "csv":
        path = tmp_path / "buildings.csv"
        path.write_text("geometry,confidence\n", encoding="utf-8")
    else:
        path = _geojson(tmp_path / "buildings.geojson", [])
    ds = _build("open_buildings", tmp_path, split=None, vector_file=str(path))
    assert len(ds[0]["vectors"]) == 0
    assert len(next(iter(DataLoader(ds, collate_fn=collate_fn)))["vectors"][0]) == 0


def test_global_scale_pickle_geojson_split_ids_and_laziness(tmp_path):
    for index in (1, 2, 3):
        _image(tmp_path / "images" / f"region_{index}_sat.png")
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    with (graphs / "region_1_refine_gt_graph.p").open("wb") as stream:
        pickle.dump({(10, 5): [(10, 25)], (10, 25): [(10, 5)]}, stream)
    _geojson(graphs / "region_2_graph.geojson", [LineString([(4.5, 8.5), (25.5, 8.5)])], [{"road_id": "r2"}], crs=None, pixel=True)
    _json(graphs / "region_3_graph.json", {"nodes": [[6, 7], [20, 7]], "edges": [[0, 1]]})
    _json(tmp_path / "data_split.json", {"train": ["region_1_sat.png"], "val": [2], "test": ["region_3"]})
    train = _build("global_scale", tmp_path, split="train")
    assert not train._label_cache and isinstance(train._labels[0], str)
    graph = train[0]["vectors"][0]
    assert isinstance(graph, GraphFeature)
    assert {tuple(node) for node in graph.nodes} == {(5, 10), (25, 10)}
    assert len(graph.edges) == 1
    no_swap = _build("global_scale", tmp_path, split="train", swap_xy=False)
    assert {tuple(node) for node in no_swap[0]["vectors"][0].nodes} == {(10, 5), (10, 25)}
    val = _build("global_scale", tmp_path)
    assert val._labels[0].path.endswith(".geojson")
    assert val[0]["vectors"][0].properties["road_id"] == "r2"
    assert np.allclose(val[0]["vectors"][0].geometry.bounds, (4.5, 8.5, 25.5, 8.5))
    test = _build("global_scale", tmp_path, split="test")
    assert np.allclose(test[0]["vectors"][0].nodes, [[6, 7], [20, 7]])
    for ds in (train, val, test):
        assert len(ds) == 1
        assert len(next(iter(DataLoader(ds, collate_fn=collate_fn, num_workers=1)))["vectors"][0]) == 1
    with pytest.raises(ValueError, match="absent"):
        _build("global_scale", tmp_path, split="holdout")


def test_global_scale_official_2048_flat_and_valid_alias(tmp_path):
    _image(tmp_path / "20cities" / "region_7_sat.png", size=2048)
    _image(tmp_path / "20cities" / "region_7_mask.png")
    with (tmp_path / "20cities" / "region_7_refine_gt_graph.pickle").open("wb") as stream:
        pickle.dump({"nodes": [[10, 20], [10, 40]], "edges": [[0, 1]]}, stream)
    _json(tmp_path / "data_split.json", {"train": [], "valid": ["7"], "test": []})
    ds = _build("global_scale", tmp_path, tile_size=512)
    assert len(ds.image_paths) == 1 and len(ds) == 16
    assert ds.metas[0].height == ds.metas[0].width == 2048
    assert np.allclose(ds[0]["vectors"][0].nodes, [[20, 10], [40, 10]])


@pytest.mark.parametrize("name", ("global_scale", "spacenet5_roads", "river_centerline"))
def test_line_geojson_wgs84_reprojection_and_pixel_centers(tmp_path, name):
    _image(tmp_path / "val" / "images" / "a.tif", size=64)
    pixel = LineString([(36.5, 5.5), (52.5, 21.5)])
    geo = _geo_geometry(pixel)
    wgs84 = LineString(reproject_coords(np.asarray(geo.coords), "EPSG:3857", "EPSG:4326"))
    directory = "graphs" if name == "global_scale" else "labels"
    _geojson(tmp_path / "val" / directory / "a.geojson", [wgs84], [{"source": "WGS84"}], crs=None)
    ds = _build(name, tmp_path, label_dir=directory)
    sample = ds[1]
    assert sample["window"] == (32, 0, 32, 32)
    assert sample["meta"].crs.to_epsg() == 3857
    assert np.allclose(np.asarray(sample["vectors"][0].geometry.coords), [[4.5, 5.5], [20.5, 21.5]], atol=1e-7)
    assert sample["vectors"][0].properties["source"] == "WGS84"


def test_spacenet5_official_names_and_properties(tmp_path):
    image = tmp_path / "val" / "PS-RGB" / "PS-RGB_AOI_7_Moscow_img1.tif"
    _image(image, size=64)
    props = [{"speed_mph": 35.0, "lanes": 2, "bridge": "yes"}, {"speed_mph": 15.0, "lanes": 1, "bridge": "no"}]
    lines = [_geo_geometry(LineString([(35.5, 5.5), (55.5, 20.5)])), _geo_geometry(LineString([(37.5, 25.5), (51.5, 25.5)]))]
    _geojson(tmp_path / "val" / "geojson_roads_speed" / "geojson_roads_speed_AOI_7_Moscow_img1.geojson", lines, props)
    ds = _build("spacenet5_roads", tmp_path)
    assert ds._label_cache == {}
    sample = ds[1]
    assert [f.properties for f in sample["vectors"]] == props
    assert np.allclose(sample["vectors"][0].geometry.coords[0], (3.5, 5.5))
    assert len(next(iter(DataLoader(ds, batch_size=4, collate_fn=collate_fn)))["vectors"]) == 4


def test_river_vectors_preserve_per_feature_properties(tmp_path):
    _image(tmp_path / "val" / "img" / "a.tif")
    props = [{"name": "north", "mean_width_px": 6.5}, {"name": "south", "order": 3}]
    lines = [_geo_geometry(LineString([(3.5, 8.5), (28.5, 8.5)])), _geo_geometry(LineString([(3.5, 22.5), (28.5, 22.5)]))]
    _geojson(tmp_path / "val" / "vec" / "a.geojson", lines, props)
    ds = _build("river_centerline", tmp_path, label_type="vector")
    assert [f.properties for f in ds[0]["vectors"]] == props
    assert np.allclose(ds[0]["vectors"][0].geometry.bounds, (3.5, 8.5, 28.5, 8.5))


@pytest.mark.parametrize("value", (1, 255))
def test_river_medial_axis_width_actual_axis_and_windows(tmp_path, monkeypatch, value):
    from skimage import morphology

    captured = []
    original = morphology.medial_axis

    def capture(*args, **kwargs):
        assert kwargs["return_distance"] is True
        skeleton, distance = original(*args, **kwargs)
        captured.append((skeleton.copy(), distance.copy()))
        return skeleton, distance

    monkeypatch.setattr(morphology, "medial_axis", capture)
    _image(tmp_path / "val" / "images" / "a.tif", size=64)
    mask = np.zeros((64, 64), np.uint8)
    mask[10:19, 3:61] = value
    _mask(tmp_path / "val" / "masks" / "a.tif", mask)
    ds = _build("river_centerline", tmp_path, label_type="mask")
    assert ds._label_cache == {} and captured == []
    samples = [ds[0], ds[1]]
    assert len(captured) == 1
    axis, distance = captured[0]
    expected = 2 * distance[axis].mean()
    assert expected > 7 and expected != pytest.approx(2 * distance[mask > 0].mean())
    for sample in samples:
        assert len(sample["vectors"]) > 0
        for feature in sample["vectors"]:
            assert feature.properties["mean_width_px"] == pytest.approx(expected)
            assert feature.geometry.bounds[0] >= 0 and feature.geometry.bounds[2] <= 32
    full = _build("river_centerline", tmp_path, tile_size=None)
    feature = full[0]["vectors"][0]
    assert isinstance(feature, GraphFeature)
    for node in feature.nodes[feature.degrees() == 2]:
        assert axis[int(node[1]), int(node[0])]
        assert np.allclose(node % 1, 0.5)
    assert next(iter(DataLoader(ds, batch_size=4, collate_fn=collate_fn)))["image"].shape == (4, 3, 32, 32)


def test_river_components_have_independent_widths_and_empty_masks(tmp_path):
    _image(tmp_path / "val" / "images" / "a.tif", size=64)
    _image(tmp_path / "val" / "images" / "b.tif", size=64)
    mask = np.zeros((64, 64), np.uint8)
    mask[8:11, 5:59] = 255
    mask[35:46, 5:59] = 255
    _mask(tmp_path / "val" / "masks" / "a.png", mask)
    _mask(tmp_path / "val" / "masks" / "b.png", np.zeros_like(mask))
    ds = _build("river_centerline", tmp_path, tile_size=None)
    widths = sorted(f.properties["mean_width_px"] for f in ds[0]["vectors"])
    assert len(widths) == 2 and widths[0] < 4 < widths[1]
    assert len(ds[1]["vectors"]) == 0
    assert next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_fn)))["image"].shape == (2, 3, 64, 64)


def test_global_scale_geo_graph_json_crs(tmp_path):
    _image(tmp_path / "val" / "images" / "a.tif")
    pixel_nodes = np.array([[4.5, 6.5], [24.5, 20.5]])
    geo_nodes = np.array([TRANSFORM * tuple(node) for node in pixel_nodes])
    nodes = reproject_coords(geo_nodes, "EPSG:3857", "EPSG:4326")
    _json(tmp_path / "val" / "graphs" / "a.json", {
        "nodes": nodes.tolist(), "edges": [[0, 1]], "coord_space": "geo", "crs": "EPSG:4326",
    })
    ds = _build("global_scale", tmp_path)
    assert np.allclose(ds[0]["vectors"][0].nodes, pixel_nodes)


def test_river_gpkg_vector_reprojection(tmp_path):
    gpd = pytest.importorskip("geopandas")
    _image(tmp_path / "val" / "images" / "a.tif")
    line = _geo_geometry(LineString([(3.5, 8.5), (28.5, 8.5)]))
    wgs84 = LineString(reproject_coords(np.asarray(line.coords), "EPSG:3857", "EPSG:4326"))
    directory = tmp_path / "val" / "vectors"
    directory.mkdir()
    frame = gpd.GeoDataFrame({"name": ["river"], "order": [3]}, geometry=[wgs84], crs="EPSG:4326")
    frame.to_file(directory / "a.gpkg", driver="GPKG")
    ds = _build("river_centerline", tmp_path)
    assert ds[0]["vectors"][0].properties == {"name": "river", "order": 3}
    assert np.allclose(ds[0]["vectors"][0].geometry.bounds, (3.5, 8.5, 28.5, 8.5))


def test_river_float_probability_mask_and_line_output(tmp_path):
    _image(tmp_path / "val" / "images" / "a.tif")
    mask = np.zeros((32, 32), np.float32)
    mask[10:17, 3:29] = 0.9
    mask[24:27, 3:29] = 0.4
    _mask(tmp_path / "val" / "water" / "a.tif", mask)
    ds = _build("river_centerline", tmp_path, label_type="mask", as_lines=True, mask_threshold=0.7)
    assert len(ds[0]["vectors"]) > 0
    for feature in ds[0]["vectors"]:
        assert feature.kind == "line" and feature.properties["mean_width_px"] > 4
        assert feature.geometry.bounds[3] < 20
    assert next(iter(DataLoader(ds, collate_fn=collate_fn)))["image"].shape == (1, 3, 32, 32)
