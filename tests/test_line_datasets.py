"""Unit tests for LineVectorDataset, road dataset presets, DataLoader collation, and encoders."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch
from shapely.geometry import LineString
from torch.utils.data import DataLoader

from earthvec.core.registry import DATASETS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.datasets import build_dataset, collate_fn
from earthvec.datasets.line import (
    CityScaleDataset,
    DeepGlobeRoadsDataset,
    LineVectorDataset,
    SpaceNet3RoadsDataset,
    VHRRoadCenterlineDataset,
)
from earthvec.geo import make_geometa, write_raster
from earthvec.models.line.centerline_vec import CenterlineVec
from earthvec.models.line.graph_vec import GraphVec


def _make_road_image_and_mask(h: int = 96, w: int = 96):
    rng = np.random.default_rng(42)
    img = rng.integers(60, 120, size=(h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 2 - 1 : h // 2 + 2, 8 : w - 8] = 255
    mask[8 : h - 8, w // 2 - 1 : w // 2 + 2] = 255
    img[mask > 0] = np.array([210, 210, 210], dtype=np.uint8)
    lines = [
        LineString([(8.5, h // 2 + 0.5), (w // 2 + 0.5, h // 2 + 0.5), (w - 8.5, h // 2 + 0.5)]),
        LineString([(w // 2 + 0.5, 8.5), (w // 2 + 0.5, h // 2 + 0.5), (w // 2 + 0.5, h - 8.5)]),
    ]
    return img, mask, lines


# --------------------------------------------------------------------------- #
# LineVectorDataset formats & cropping modes
# --------------------------------------------------------------------------- #
def test_line_vector_dataset_geotiff_geojson(tmp_path):
    img, _, lines = _make_road_image_and_mask(96, 96)
    meta = make_geometa(96, 96, 500000.0, 3000000.0, 0.5, "EPSG:32650")
    img_dir = tmp_path / "images"
    lab_dir = tmp_path / "labels"
    img_dir.mkdir()
    lab_dir.mkdir()
    write_raster(str(img_dir / "tile_0.tif"), img, meta)
    vc = VectorCollection([LineFeature(l) for l in lines], meta)
    vc.save(str(lab_dir / "tile_0.geojson"))

    # Full-image load
    ds = build_dataset(
        {"type": "line_vector", "root": str(tmp_path), "image_dir": "images", "label_dir": "labels"},
        target_encoder="centerline",
        normalize="minmax",
    )
    assert isinstance(ds, LineVectorDataset)
    assert len(ds) == 1
    s = ds[0]
    assert s["image"].shape == (3, 96, 96) and s["image"].dtype == torch.float32
    assert s["image"].min().item() >= 0.0 and s["image"].max().item() <= 1.0
    assert s["vectors"].coord_space == "pixel" and len(s["vectors"]) == 2
    assert s["meta"].crs is not None and s["meta"].transform is not None
    assert s["centerline"].shape == (1, 96, 96) and s["centerline"].sum() > 100

    # Grid cropping clips & translates vectors to tile bounds
    ds_grid = LineVectorDataset(
        root=str(tmp_path),
        tile_size=64,
        overlap=16,
        crop_mode="grid",
        target_encoder="graph",
    )
    assert len(ds_grid) == 4
    total_nodes = 0
    for i in range(len(ds_grid)):
        sg = ds_grid[i]
        assert sg["image"].shape == (3, 64, 64)
        assert sg["meta"].height == 64 and sg["meta"].width == 64
        for f in sg["vectors"]:
            minx, miny, maxx, maxy = f.geometry.bounds
            assert -1e-6 <= minx and maxx <= 64 + 1e-6
            assert -1e-6 <= miny and maxy <= 64 + 1e-6
        total_nodes += int(sg["num_nodes"])
    assert total_nodes > 0


def test_line_vector_dataset_graph_json_and_mask(tmp_path):
    img, mask, _ = _make_road_image_and_mask(80, 80)
    p_img = write_raster(str(tmp_path / "img.png"), img)
    p_mask = write_raster(str(tmp_path / "mask.png"), mask)
    p_json = str(tmp_path / "graph.json")
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "nodes": [[10.0, 40.0], [40.0, 40.0], [70.0, 40.0], [40.0, 10.0], [40.0, 70.0]],
                "edges": [[0, 1], [1, 2], [3, 1], [1, 4]],
            },
            f,
        )

    # Graph JSON + random crop + transforms
    ds_json = LineVectorDataset(
        items=[(p_img, p_json), (p_img, p_json)],
        tile_size=64,
        crop_mode="random",
        transforms=[{"type": "random_flip"}, {"type": "random_rotate90"}],
        target_encoder="graph",
    )
    s = ds_json[0]
    assert s["image"].shape == (3, 64, 64)
    assert s["node_heatmap"].shape == (1, 64, 64)
    assert int(s["num_nodes"]) > 0

    # Binary road mask -> skeleton graph (both full image and lazy tile crop)
    ds_mask_full = LineVectorDataset(items=[(p_img, p_mask)], target_encoder="centerline")
    sf = ds_mask_full[0]
    assert len(sf["vectors"]) == 1 and isinstance(sf["vectors"][0], GraphFeature)
    assert sf["centerline"].sum() > 80

    ds_mask_crop = LineVectorDataset(
        items=[(p_img, p_mask)],
        tile_size=64,
        crop_mode="center",
        mask_prune_length=3.0,
        mask_simplify_tolerance=1.0,
        target_encoder="centerline",
    )
    sc = ds_mask_crop[0]
    assert sc["image"].shape == (3, 64, 64)
    assert len(sc["vectors"]) == 1 and sc["centerline"].sum() > 50


# --------------------------------------------------------------------------- #
# Benchmark presets
# --------------------------------------------------------------------------- #
def test_spacenet3_roads_preset(tmp_path):
    img, _, lines = _make_road_image_and_mask(96, 96)
    meta = make_geometa(96, 96, 500000.0, 3000000.0, 0.3, "EPSG:32650")
    img_dir = tmp_path / "train" / "RGB-PanSharpen"
    vec_dir = tmp_path / "train" / "geojson_roads"
    img_dir.mkdir(parents=True)
    vec_dir.mkdir(parents=True)
    for k in (1, 2):
        write_raster(str(img_dir / f"RGB-PanSharpen_AOI_2_Vegas_img{k}.tif"), img, meta)
        VectorCollection([LineFeature(l) for l in lines], meta).save(
            str(vec_dir / f"spacenetroads_AOI_2_Vegas_img{k}.geojson")
        )

    assert "spacenet3_roads" in DATASETS
    ds = build_dataset(
        {"type": "spacenet3_roads", "root": str(tmp_path), "split": "train", "tile_size": 64},
        target_encoder="centerline",
    )
    assert isinstance(ds, SpaceNet3RoadsDataset)
    assert len(ds) == 2
    s = ds[0]
    assert s["image"].shape == (3, 64, 64) and s["centerline"].shape == (1, 64, 64)


def test_deepglobe_roads_preset_both_layouts(tmp_path):
    img, mask, _ = _make_road_image_and_mask(96, 96)
    # Official flat layout: <id>_sat.png and <id>_mask.png (3-channel RGB mask)
    flat = tmp_path / "flat" / "train"
    flat.mkdir(parents=True)
    mask_rgb = np.repeat(mask[..., None], 3, axis=2)
    for k in (10, 20):
        write_raster(str(flat / f"{k}_sat.png"), img)
        write_raster(str(flat / f"{k}_mask.png"), mask_rgb)

    ds = build_dataset(
        {"type": "deepglobe_roads", "root": str(tmp_path / "flat"), "split": "train", "tile_size": 64},
        target_encoder="centerline",
    )
    assert isinstance(ds, DeepGlobeRoadsDataset)
    assert len(ds) == 2
    s = ds[0]
    assert s["image"].shape == (3, 64, 64) and s["centerline"].sum() > 0

    # Separate images/ and masks/ layout
    sep = tmp_path / "sep" / "val"
    (sep / "images").mkdir(parents=True)
    (sep / "masks").mkdir(parents=True)
    write_raster(str(sep / "images" / "tile_1.png"), img)
    write_raster(str(sep / "masks" / "tile_1.png"), mask)
    ds_val = DeepGlobeRoadsDataset(root=str(tmp_path / "sep"), split="val", tile_size=64, target_encoder="graph")
    assert ds_val.crop_mode == "grid" and len(ds_val) == 4


def test_cityscale_preset_split_json_and_pickle(tmp_path):
    img, _, _ = _make_road_image_and_mask(96, 96)
    cities = tmp_path / "20cities"
    cities.mkdir()
    # Official CityScale pickle stores (row, col) tuples
    graph_rc = {
        (48, 10): [(48, 48)],
        (48, 48): [(48, 10), (48, 86), (10, 48), (86, 48)],
        (48, 86): [(48, 48)],
        (10, 48): [(48, 48)],
        (86, 48): [(48, 48)],
    }
    for rid in (0, 1, 2):
        write_raster(str(cities / f"region_{rid}_sat.png"), img)
        with open(cities / f"region_{rid}_refine_gt_graph.p", "wb") as f:
            pickle.dump(graph_rc, f)
    with open(tmp_path / "data_split.json", "w", encoding="utf-8") as f:
        json.dump({"train": [0, 1], "valid": [2], "test": []}, f)

    ds_train = build_dataset(
        {"type": "cityscale", "root": str(tmp_path), "split": "train", "tile_size": 64},
        target_encoder="graph",
    )
    assert isinstance(ds_train, CityScaleDataset)
    assert len(ds_train) == 2
    s = ds_train[0]
    assert s["image"].shape == (3, 64, 64) and s["node_heatmap"].shape == (1, 64, 64)

    ds_val = CityScaleDataset(root=str(tmp_path), split="val", tile_size=None)
    assert len(ds_val) == 1
    sv = ds_val[0]
    assert len(sv["vectors"]) == 1
    gf = sv["vectors"][0]
    assert isinstance(gf, GraphFeature) and len(gf.nodes) == 5 and len(gf.edges) == 4


def test_vhr_road_centerline_preset(tmp_path):
    img, mask, lines = _make_road_image_and_mask(128, 128)
    meta = make_geometa(128, 128, 400000.0, 2500000.0, 0.2, "EPSG:32650")

    # Vector mode
    vroot = tmp_path / "vhr_vec"
    (vroot / "train" / "img").mkdir(parents=True)
    (vroot / "train" / "vec").mkdir(parents=True)
    write_raster(str(vroot / "train" / "img" / "scene_1.tif"), img, meta)
    VectorCollection([LineFeature(l) for l in lines], meta).save(str(vroot / "train" / "vec" / "scene_1.geojson"))
    ds_vec = build_dataset(
        {"type": "vhr_road_centerline", "root": str(vroot), "split": "train", "tile_size": 64, "crop_mode": "grid"},
        target_encoder="centerline",
    )
    assert isinstance(ds_vec, VHRRoadCenterlineDataset)
    assert len(ds_vec) == 4
    assert sum(int(ds_vec[i]["centerline"].sum()) for i in range(len(ds_vec))) > 100

    # Mask mode
    mroot = tmp_path / "vhr_mask"
    (mroot / "val" / "img").mkdir(parents=True)
    (mroot / "val" / "mask").mkdir(parents=True)
    write_raster(str(mroot / "val" / "img" / "scene_1.tif"), img, meta)
    write_raster(str(mroot / "val" / "mask" / "scene_1.tif"), mask, meta)
    ds_mask = VHRRoadCenterlineDataset(root=str(mroot), split="val", tile_size=64, target_encoder="graph")
    assert ds_mask.crop_mode == "grid" and len(ds_mask) == 4
    assert sum(int(ds_mask[i]["num_nodes"]) for i in range(len(ds_mask))) > 0


# --------------------------------------------------------------------------- #
# DataLoader + collate_fn + model compute_loss integration
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "encoder_name,model_cls",
    [("centerline", CenterlineVec), ("graph", GraphVec)],
)
def test_dataloader_collate_and_model_step(tmp_path, encoder_name, model_cls):
    img, _, lines = _make_road_image_and_mask(96, 96)
    p_img = write_raster(str(tmp_path / "tile.png"), img)
    vc = VectorCollection([LineFeature(l) for l in lines], GeoMeta(96, 96))
    ds = LineVectorDataset(
        items=[(p_img, vc), (p_img, vc)],
        tile_size=64,
        crop_mode="center",
        target_encoder=encoder_name,
    )
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 64, 64)
    assert isinstance(batch["vectors"], list) and len(batch["vectors"]) == 2
    assert isinstance(batch["meta"], list) and len(batch["meta"]) == 2

    model = model_cls(backbone="resnet18", pretrained=False, decoder_channels=(64, 32, 16), feat_channels=16)
    outputs = model.forward_raw(batch["image"])
    losses = model.compute_loss(outputs, batch)
    assert "loss" in losses and torch.isfinite(losses["loss"])
    losses["loss"].backward()


def test_yaml_configs_build_datasets_via_cli(tmp_path):
    from pathlib import Path

    from earthvec.cli import build_datasets_from_config
    from earthvec.core.config import load_config

    img, _, lines = _make_road_image_and_mask(96, 96)
    meta = make_geometa(96, 96, 500000.0, 3000000.0, 0.5, "EPSG:32650")

    # SpaceNet3 synthetic layout
    sn = tmp_path / "spacenet3"
    for sp in ("train", "val"):
        (sn / sp / "images").mkdir(parents=True)
        (sn / sp / "geojson").mkdir(parents=True)
        write_raster(str(sn / sp / "images" / "t0.tif"), img, meta)
        VectorCollection([LineFeature(l) for l in lines], meta).save(str(sn / sp / "geojson" / "t0.geojson"))
    cfg_root = Path(__file__).resolve().parents[1] / "configs" / "line"
    cfg_sn = load_config(
        str(cfg_root / "centerline_spacenet.yaml"),
        overrides=[f"data.train.root={sn}", f"data.val.root={sn}", "data.tile_size=64"],
    )
    tr_sn, va_sn = build_datasets_from_config(cfg_sn)
    assert isinstance(tr_sn, SpaceNet3RoadsDataset) and isinstance(va_sn, SpaceNet3RoadsDataset)
    assert tr_sn[0]["image"].shape == (3, 64, 64) and "centerline" in tr_sn[0]

    # CityScale synthetic layout
    cs = tmp_path / "cityscale"
    graph_rc = {(48, 10): [(48, 86)], (48, 86): [(48, 10)]}
    for sp in ("train", "val"):
        (cs / sp / "images").mkdir(parents=True)
        (cs / sp / "graphs").mkdir(parents=True)
        write_raster(str(cs / sp / "images" / "region_0_sat.png"), img)
        with open(cs / sp / "graphs" / "region_0_refine_gt_graph.p", "wb") as f:
            pickle.dump(graph_rc, f)
    cfg_cs = load_config(
        str(cfg_root / "graphvec_cityscale.yaml"),
        overrides=[f"data.train.root={cs}", f"data.val.root={cs}", "data.tile_size=64"],
    )
    tr_cs, va_cs = build_datasets_from_config(cfg_cs)
    assert isinstance(tr_cs, CityScaleDataset) and isinstance(va_cs, CityScaleDataset)
    assert tr_cs[0]["image"].shape == (3, 64, 64) and "node_heatmap" in tr_cs[0]

