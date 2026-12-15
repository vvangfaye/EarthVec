"""End-to-end tests: CLI, ONNX export + ONNXRuntime parity, FastAPI service."""

import json
import os

import pytest
import yaml

from earthvec.cli import main
from earthvec.engine import GeoInferencePipeline
from earthvec.geo import load_vectors
from earthvec.models import build_model

SEG_MODEL = {"type": "seg_polygon", "backbone": "resnet18", "decoder_channels": [32, 32, 16], "min_area": 4}


def _write_cfg(tmp_path, geo_scene, **extra):
    cfg = {
        "model": SEG_MODEL,
        "data": {
            "tile_size": 64,
            "train": {
                "type": "large_scene",
                "root": geo_scene["dir"],
                "split": "",
                "image_dir": "img",
                "label_type": "mask",
                "label_dir": "mask",
                "mode": "random",
                "samples_per_epoch": 8,
            },
            "val": {
                "type": "large_scene",
                "root": geo_scene["dir"],
                "split": "",
                "image_dir": "img",
                "label_type": "vector",
                "label_dir": "vec",
                "mode": "grid",
            },
            "transforms": [{"type": "random_flip"}, {"type": "random_rotate90"}],
        },
        "train": {"epochs": 2, "batch_size": 4, "lr": 1e-3, "num_workers": 0, "amp": False, "log_interval": 0},
        "eval": {"metrics": ["iou", "ap"]},
        "infer": {"tile_size": 64, "overlap": 16, "batch_size": 4},
    }
    cfg.update(extra)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


@pytest.mark.parametrize("platform, workers, error", [
    ("posix", None, None),  # Trainer defaults to four workers.
    ("posix", 8, None),
    ("posix", 0, None),
    ("posix", 8, RuntimeError),
    ("posix", 8, AssertionError),
    ("nt", 8, None),
])
def test_cli_train_tensor_sharing(tmp_path, geo_scene, monkeypatch, platform, workers, error):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.multiprocessing as mp

    cfg = _write_cfg(tmp_path, geo_scene, train={"epochs": 1}, eval={})
    events = []

    def share(strategy):
        events.append(strategy)
        if error:
            raise error("strategy unavailable")

    def trainer(*args, **kwargs):
        events.append(("trainer", kwargs.get("num_workers", 4)))
        return Mock(is_main=False)

    monkeypatch.setattr("earthvec.cli.os", SimpleNamespace(name=platform, path=os.path))
    monkeypatch.setattr(mp, "set_sharing_strategy", share)
    monkeypatch.setattr("earthvec.engine.trainer.Trainer", trainer)
    args = ["train", "-c", cfg, "--device", "cpu"]
    if workers is not None:
        args.extend(["--override", f"train.num_workers={workers}"])
    assert main(args) == 0
    expected = ["file_system"] if platform == "posix" and workers != 0 else []
    assert events == [*expected, ("trainer", 4 if workers is None else workers)]


def test_cli_full_workflow(tmp_path, geo_scene, capsys):
    cfg = _write_cfg(tmp_path, geo_scene)
    work = str(tmp_path / "run")
    assert main(["train", "-c", cfg, "--work-dir", work, "--device", "cpu"]) == 0
    assert os.path.exists(os.path.join(work, "best.pth"))
    log = [json.loads(l) for l in open(os.path.join(work, "log.jsonl"))]
    assert len(log) == 2 and "val_iou" in log[-1] and "val_AP" in log[-1]

    weights = os.path.join(work, "best.pth")
    out = str(tmp_path / "pred.geojson")
    assert main(["predict", "-c", cfg, "-w", weights, "-i", geo_scene["image_path"], "--output", out, "--quiet", "--device", "cpu"]) == 0
    pred = load_vectors(out)
    assert pred.coord_space == "geo"

    capsys.readouterr()
    assert main(["eval", "--pred", geo_scene["vector_path"], "--gt", geo_scene["vector_path"], "--raster", geo_scene["image_path"], "--metrics", "iou,ap,polis"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["iou"] == pytest.approx(1.0) and res["AP"] == pytest.approx(1.0) and res["polis"] == pytest.approx(0.0)

    onnx_path = str(tmp_path / "m.onnx")
    assert main(["export", "-c", cfg, "-w", weights, "--output", onnx_path]) == 0
    assert os.path.exists(onnx_path) and os.path.exists(onnx_path + ".json")
    out2 = str(tmp_path / "pred_onnx.geojson")
    assert main(["predict", "-c", cfg, "-w", weights, "--onnx", onnx_path, "-i", geo_scene["image_path"], "--output", out2, "--quiet", "--device", "cpu"]) == 0
    assert len(load_vectors(out2)) == len(pred)


def test_cli_convert_and_info(tmp_path, geo_scene, capsys):
    coco = str(tmp_path / "labels.coco.json")
    assert main(["convert", "-i", geo_scene["vector_path"], "--raster", geo_scene["image_path"], "--output", coco]) == 0
    vc = load_vectors(coco)
    assert len(vc) == len(geo_scene["polygons"])
    gpkg = str(tmp_path / "from_mask.gpkg")
    assert main(["convert", "-i", geo_scene["mask_path"], "--output", gpkg]) == 0
    assert len(load_vectors(gpkg)) == len(geo_scene["polygons"])
    mask = str(tmp_path / "mask.tif")
    assert main(["convert", "-i", geo_scene["vector_path"], "--raster", geo_scene["image_path"], "--output", mask]) == 0
    from earthvec.geo import load_raster

    m, _ = load_raster(mask, [1])
    assert (m[..., 0] != geo_scene["mask"]).mean() < 0.005
    capsys.readouterr()
    main(["info", geo_scene["image_path"]])
    info = json.loads(capsys.readouterr().out)
    assert info["crs"] == "EPSG:32650" and info["width"] == 260
    main(["info", geo_scene["vector_path"]])
    info = json.loads(capsys.readouterr().out)
    assert info["features"] == len(geo_scene["polygons"])


def test_onnx_parity_seg_and_hisup(tmp_path, building_scene):
    from earthvec.deploy import ORTPredictor, export_onnx

    img = building_scene[0][:128, :128]
    for cfg in (SEG_MODEL, {"type": "hisup", "backbone": "hrnet_tiny", "head_channels": 32}):
        model = build_model(cfg).eval()
        path = str(tmp_path / f"{cfg['type']}.onnx")
        meta = export_onnx(model, path, tile_size=64)
        assert meta["max_abs_error"] < 1e-3
        ort_model = ORTPredictor(path, model)
        a = GeoInferencePipeline(model, tile_size=64, overlap=16, device="cpu").predict_raster(img)
        b = GeoInferencePipeline(ort_model, tile_size=64, overlap=16, device="cpu").predict_raster(img)
        assert len(a) == len(b)


@pytest.mark.parametrize("model_cfg", [
    SEG_MODEL,
    {"type": "polyworld", "backbone": "resnet18", "decoder_channels": [32, 32, 16], "embed_dim": 16, "gnn_layers": 1},
    {"type": "sam_road", "backbone": "resnet18"},
])
def test_onnx_pipeline_retains_decoder_checkpoint(tmp_path, monkeypatch, model_cfg):
    import torch

    from earthvec.deploy.server import build_pipeline_from_config

    model = build_model(model_cfg)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.125)
    weights = str(tmp_path / "decoder.pth")
    torch.save({"model": model.state_dict()}, weights)
    monkeypatch.setattr("earthvec.deploy.ort_predictor.ORTPredictor", lambda path, postprocessor: postprocessor)
    pipe = build_pipeline_from_config({"model": model_cfg}, weights=weights, onnx="raw.onnx", device="cpu")
    for parameter in pipe.model.parameters():
        assert torch.all(parameter == 0.125)


def test_server(tmp_path, geo_scene):
    from fastapi.testclient import TestClient

    from earthvec.deploy.server import create_app

    model = build_model(SEG_MODEL)
    pipe = GeoInferencePipeline(model, tile_size=64, overlap=16, device="cpu")
    client = TestClient(create_app(pipe))
    assert client.get("/health").json()["status"] == "ok"
    with open(geo_scene["image_path"], "rb") as f:
        r = client.post("/predict?format=geojson", files={"file": ("x.tif", f, "image/tiff")})
    assert r.status_code == 200 and r.json()["type"] == "FeatureCollection"
    with open(geo_scene["image_path"], "rb") as f:
        r = client.post("/predict?format=gpkg", files={"file": ("x.tif", f, "image/tiff")})
    assert r.status_code == 200 and len(r.content) > 0
