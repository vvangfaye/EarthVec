"""Regression tests for bugs identified during the deep codebase audit."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
import zipfile

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon
from torch import nn
from torch.utils.data import Dataset

from earthvec.cli import build_datasets_from_config, main
from earthvec.core.config import load_config
from earthvec.core.structures import (
    BoundingBox,
    PolygonFeature,
    VectorCollection,
)
from earthvec.datasets.transforms import Resize
from earthvec.deploy import ORTPredictor, export_onnx
from earthvec.engine import GeoInferencePipeline, Trainer
from earthvec.engine.predictor import _is_empty
from earthvec.geo import load_vectors, make_geometa, normalize_image, reproject_coords, write_raster
from earthvec.geo.tiling import Tile
from earthvec.models import build_model
from earthvec.postprocess.stitching import PolygonStitcher

SEG_MODEL = {"type": "seg_polygon", "backbone": "resnet18", "decoder_channels": [32, 32, 16], "min_area": 4}


def test_server_cleans_up_tempdirs(tmp_path, geo_scene, monkeypatch):
    from fastapi.testclient import TestClient

    from earthvec.deploy import server

    scratch_root = tmp_path / "srv_tmp"
    scratch_root.mkdir()
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(server.tempfile, "mkdtemp", lambda prefix="earthvec_": real_mkdtemp(prefix=prefix, dir=str(scratch_root)))

    pipe = GeoInferencePipeline(build_model(SEG_MODEL), tile_size=64, overlap=16, device="cpu")
    client = TestClient(server.create_app(pipe))

    with open(geo_scene["image_path"], "rb") as f:
        r = client.post("/predict?format=geojson", files={"file": ("x.tif", f, "image/tiff")})
    assert r.status_code == 200 and r.json()["type"] == "FeatureCollection"
    assert list(scratch_root.iterdir()) == []

    with open(geo_scene["image_path"], "rb") as f:
        r = client.post("/predict?format=gpkg", files={"file": ("x.tif", f, "image/tiff")})
    assert r.status_code == 200 and len(r.content) > 0
    assert list(scratch_root.iterdir()) == []

    with open(geo_scene["image_path"], "rb") as f:
        r = client.post("/predict?format=shp", files={"file": ("x.tif", f, "image/tiff")})
    assert r.status_code == 200 and len(r.content) > 0
    zip_path = tmp_path / "resp.zip"
    zip_path.write_bytes(r.content)
    with zipfile.ZipFile(zip_path) as zf:
        assert any(name.endswith(".shp") for name in zf.namelist())
    assert list(scratch_root.iterdir()) == []

    # Invalid payload returns 400 and still cleans up temp directory
    r_err = client.post("/predict?format=geojson", files={"file": ("bad.tif", b"not-a-tiff", "image/tiff")})
    assert r_err.status_code == 400
    assert list(scratch_root.iterdir()) == []


def test_ort_predictor_device_forwarding_and_alignment(tmp_path):
    model = build_model(SEG_MODEL).eval()
    onnx_path = str(tmp_path / "seg.onnx")
    export_onnx(model, onnx_path, tile_size=64)

    seen = {}

    class _SpyPostprocessor(nn.Module):
        task_type = "polygon"

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))
            self.to_calls = []

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return super().to(*args, **kwargs)

        def postprocess(self, outputs, batch=None):
            seen["out_dev"] = next(iter(outputs.values())).device
            seen["img_dev"] = batch["image"].device
            return [VectorCollection()]

    spy = _SpyPostprocessor()
    ort_pred = ORTPredictor(onnx_path, spy)
    assert not spy.training
    assert ort_pred.to("cpu") is ort_pred
    assert len(spy.to_calls) == 1
    spy.train()
    assert ort_pred.eval() is ort_pred and not spy.training

    res = ort_pred.predict(torch.randn(1, 3, 64, 64))
    assert len(res) == 1
    assert seen["out_dev"] == torch.device("cpu")
    assert seen["img_dev"] == torch.device("cpu")


class _TinyDummyDataset(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return {"image": torch.ones(3, 8, 8) * (idx + 1), "target": torch.zeros(1)}


class _TinyDummyModel(nn.Module):
    task_type = "polygon"

    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.tensor(2.0))

    def forward(self, batch):
        return self.forward_raw(batch["image"])

    def forward_raw(self, image: torch.Tensor):
        return {"pred": image.mean(dim=(1, 2, 3), keepdim=False) * self.param}

    def compute_loss(self, outputs, batch):
        loss = (outputs["pred"] ** 2).mean()
        return {"loss": loss}


def test_trainer_accumulate_steps_flushes_tail_without_warning(tmp_path):
    ds = _TinyDummyDataset(5)
    model = _TinyDummyModel()
    trainer = Trainer(
        model,
        ds,
        work_dir=str(tmp_path / "accum"),
        epochs=1,
        batch_size=1,
        lr=1e-2,
        accumulate_steps=2,
        num_workers=0,
        device="cpu",
        amp=False,
        log_interval=1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    # 5 batches with accumulate_steps=2 -> 3 optimizer steps (2 + 2 + 1 tail)
    assert trainer.global_step == 3
    assert model.param.grad is None
    assert not any("requires_grad=True to a scalar" in str(w.message) for w in caught)


def test_trainer_val_interval_preserves_monitor_and_patience(tmp_path):
    train_ds = _TinyDummyDataset(4)
    val_ds = _TinyDummyDataset(2)
    model = _TinyDummyModel()
    scores = iter([0.4, 0.7])

    def evaluator(m, loader, device):
        return {"score": next(scores)}

    trainer = Trainer(
        model,
        train_ds,
        val_ds,
        work_dir=str(tmp_path / "val_int"),
        epochs=4,
        batch_size=2,
        lr=1e-2,
        val_interval=2,
        early_stopping_patience=2,
        monitor="val_score",
        monitor_mode="max",
        evaluator=evaluator,
        num_workers=0,
        device="cpu",
        amp=False,
        log_interval=0,
    )
    trainer.fit()
    # Non-val epochs (1, 3) must not corrupt best with train_loss or trigger early stopping
    assert len(trainer.history) == 4
    assert "val_score" not in trainer.history[0]
    assert trainer.history[1]["val_score"] == pytest.approx(0.4)
    assert trainer.history[3]["val_score"] == pytest.approx(0.7)
    assert trainer.best == pytest.approx(0.7)
    assert trainer.bad_epochs == 0
    assert os.path.exists(tmp_path / "val_int" / "best.pth")


def test_build_datasets_crowdai_resize_and_val_determinism(tmp_path, geo_scene):
    # 1. Synthetic CrowdAI 300x300 chips -> resized to 512x512 on both train & val
    crowdai_root = tmp_path / "crowdai"
    for split in ("train", "val"):
        img_dir = crowdai_root / split / "images"
        img_dir.mkdir(parents=True)
        write_raster(str(img_dir / "0.png"), np.full((300, 300, 3), 120, dtype=np.uint8))
        poly = Polygon([(30, 30), (90, 30), (90, 90), (30, 90)])
        anns = VectorCollection([PolygonFeature(poly, 1)]).to_coco_annotations(image_id=1)
        with open(crowdai_root / split / "annotation.json", "w", encoding="utf-8") as f:
            json.dump(
                {"images": [{"id": 1, "file_name": "0.png", "height": 300, "width": 300}], "annotations": anns, "categories": [{"id": 1, "name": "building"}]},
                f,
            )

    cfg = load_config(
        "configs/polygon/hisup_crowdai.yaml",
        overrides=[f"data.train.root={crowdai_root}", f"data.val.root={crowdai_root}"],
    )
    tr_ds, va_ds = build_datasets_from_config(cfg)
    assert va_ds.random_crop is False
    tr_sample = tr_ds[0]
    va_sample = va_ds[0]
    assert tr_sample["image"].shape == (3, 512, 512)
    assert va_sample["image"].shape == (3, 512, 512)
    assert va_sample["meta"].height == 512 and va_sample["meta"].width == 512
    # Polygon (30..90) scaled by 512/300 -> (51.2..153.6)
    minx, miny, maxx, maxy = va_sample["vectors"][0].geometry.bounds
    assert minx == pytest.approx(30 * 512 / 300, rel=1e-4)
    assert maxx == pytest.approx(90 * 512 / 300, rel=1e-4)

    # 2. LargeSceneDataset & LineVectorDataset val sections default to deterministic grid mode
    ls_cfg = load_config(
        {
            "data": {
                "tile_size": 64,
                "train": {"type": "large_scene", "root": geo_scene["dir"], "split": "", "image_dir": "img", "label_dir": "mask"},
                "val": {"type": "large_scene", "root": geo_scene["dir"], "split": "", "image_dir": "img", "label_dir": "mask"},
            }
        }
    )
    ls_tr, ls_va = build_datasets_from_config(ls_cfg)
    assert ls_tr.mode == "random" and ls_va.mode == "grid"


def test_resize_transform_updates_geometa_transform():
    meta = make_geometa(100, 200, 500000.0, 3300000.0, 0.5, "EPSG:32650")
    poly = Polygon([(20, 10), (60, 10), (60, 50), (20, 50)])
    vc = VectorCollection([PolygonFeature(poly, 1)], meta, "pixel")
    orig_geo = meta.pixel_to_geo(np.asarray(poly.exterior.coords))

    sample = {"image": np.zeros((100, 200, 3), dtype=np.uint8), "vectors": vc, "meta": meta}
    out = Resize(50, 100)(sample)
    assert out["image"].shape == (50, 100, 3)
    assert out["meta"].height == 50 and out["meta"].width == 100
    assert out["vectors"].meta is out["meta"]
    new_geo = out["meta"].pixel_to_geo(np.asarray(out["vectors"][0].geometry.exterior.coords))
    assert np.allclose(new_geo, orig_geo, atol=1e-9)


def test_nan_nodata_normalization_and_empty_tile():
    arr = np.full((16, 16, 3), np.nan, dtype=np.float32)
    assert _is_empty(arr, float("nan")) is True

    arr[4:12, 4:12, :] = np.linspace(10.0, 100.0, 64 * 3, dtype=np.float32).reshape(8, 8, 3)
    assert _is_empty(arr, float("nan")) is False

    for mode in ("percentile", "imagenet", "minmax"):
        norm = normalize_image(arr, mode=mode, nodata=float("nan"))
        assert np.isfinite(norm).all()
        assert np.all(norm[0, 0] == 0.0)


def test_predict_raster_region_clamping_and_out_of_bounds(tmp_path, geo_scene):
    pipe = GeoInferencePipeline(build_model(SEG_MODEL), tile_size=64, overlap=16, device="cpu")
    # Oversized region clamps safely without error
    vc_clamped = pipe.predict_raster(geo_scene["image_path"], region=BoundingBox(-20, -20, 999, 999))
    assert vc_clamped.coord_space == "geo"

    # Completely out-of-bounds region returns empty collection and writes valid empty file
    out_empty = str(tmp_path / "empty_roi.geojson")
    vc_empty = pipe.predict_raster(geo_scene["image_path"], region=BoundingBox(500, 500, 600, 600), output=out_empty)
    assert len(vc_empty) == 0 and vc_empty.coord_space == "geo"
    assert os.path.exists(out_empty)


def test_polygon_stitcher_multiclass_border_not_suppressed_by_other_class():
    t0 = Tile(index=0, row=0, col=0, row_off=0, col_off=0, width=100, height=100, core=BoundingBox(0, 0, 80, 100))
    t1 = Tile(index=1, row=0, col=1, row_off=0, col_off=60, width=100, height=100, core=BoundingBox(80, 0, 160, 100))
    # Complete interior polygon of class 2 in tile 0 covering x=10..90
    big_cat2 = PolygonFeature(Polygon([(10, 10), (90, 10), (90, 90), (10, 90)]), category_id=2, score=0.95)
    # Border-truncated polygon of class 1 in tile 1 touching tile 1's left cut (x=60..80)
    border_cat1 = PolygonFeature(Polygon([(60, 30), (80, 30), (80, 60), (60, 60)]), category_id=1, score=0.9)

    stitched = PolygonStitcher(mode="union")(
        [(t0, VectorCollection([big_cat2])), (t1, VectorCollection([border_cat1]))],
        height=100,
        width=160,
    )
    cats = sorted(f.category_id for f in stitched)
    assert cats == [1, 2]


def test_geojson_category_field_and_zero_score_preserved(tmp_path):
    p = tmp_path / "cats.geojson"
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
                "properties": {"cls": 7, "score": 0.0},
            }
        ],
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    vc = load_vectors(str(p), category_field="cls")
    assert len(vc) == 1
    assert vc[0].category_id == 7
    assert vc[0].score == 0.0


def test_cli_eval_creates_output_parent_dir(tmp_path, geo_scene):
    out_json = tmp_path / "nested" / "sub" / "eval.json"
    rc = main(
        [
            "eval",
            "--pred",
            geo_scene["vector_path"],
            "--gt",
            geo_scene["vector_path"],
            "--raster",
            geo_scene["image_path"],
            "--metrics",
            "iou",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["iou"] == pytest.approx(1.0)


def test_reproject_coords_cache_consistency():
    pts = np.array([[114.3, 30.5], [114.4, 30.6]], dtype=np.float64)
    a = reproject_coords(pts, "EPSG:4326", "EPSG:32650")
    b = reproject_coords(pts, "EPSG:4326", "EPSG:32650")
    back = reproject_coords(a, "EPSG:32650", "EPSG:4326")
    assert np.allclose(a, b, atol=0.0)
    assert np.allclose(back, pts, atol=1e-7)
