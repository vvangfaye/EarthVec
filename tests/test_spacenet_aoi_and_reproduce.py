"""CPU integration tests for SpaceNet ingest and paper evaluation."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from shapely.geometry import LineString, box, mapping

from earthvec.core.config import load_config
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.datasets import build_dataset
from earthvec.engine.predictor import GeoInferencePipeline
from earthvec.models import build_model
from tools.reproduce import check_readiness, eval_paper
from tools.reproduce.paper_registry import DATASETS, PAPERS, ROOT


def _image(path, size=64):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size, size, 3), np.uint8)
    arr[8:-8, 8:-8] = 235
    assert cv2.imwrite(str(path), arr)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _chip(root, city, release, kind, product="PS-RGB", split="train", label=True):
    folder = root / split / city
    suffix = "chip0" if release.startswith("SN5") else "img1001"
    prefix = f"{release}_{split}_{city}_"
    path = folder / product / f"{prefix}{product}_{suffix}.tif"
    _image(path)
    geom = box(4, 5, 42, 30) if kind == "buildings" else LineString([(5, 6), (40, 40)])
    if label:
        _write(
            folder / f"geojson_{kind}" / f"{prefix}geojson_{kind}_{suffix}.geojson",
            dict(
                type="FeatureCollection",
                features=[dict(type="Feature", geometry=mapping(geom), properties={"lanes": 3})],
            ),
        )
    return path


@pytest.mark.parametrize(
    "name,release,kind",
    [
        ("spacenet_buildings", "SN2_buildings", "buildings"),
        ("spacenet3_roads", "SN3_roads", "roads"),
        ("spacenet5_roads", "SN5_roads", "roads_speed"),
    ],
)
def test_aws_chips(tmp_path, name, release, kind):
    _chip(tmp_path, "AOI_2_Vegas", release, kind)
    _chip(tmp_path, "AOI_3_Paris", release, kind, "RGB-PanSharpen")
    cfg = dict(type=name, root=str(tmp_path), mode="grid", tile_size=64)
    ds = build_dataset(cfg)
    assert len(ds) == 2
    for i in range(2):
        sample = ds[i]
        assert sample["image"].shape == (3, 64, 64)
        assert len(sample["vectors"]) == 1
        if name == "spacenet5_roads":
            assert sample["vectors"].features[0].properties["lanes"] == 3
    for selection in (["AOI_3_Paris"], ["Paris"], [3]):
        ds = build_dataset(dict(cfg, aois=selection))
        assert len(ds) == 1 and "Paris" in ds.image_paths[0]
    with pytest.raises(FileNotFoundError):
        build_dataset(dict(cfg, aois=["Missing"]))


def test_aws_partial_downloads_and_missing_gt(tmp_path):
    for city in ("Vegas", "Paris", "Khartoum"):
        path = _chip(tmp_path, "AOI_2_" + city, "SN3_roads", "roads", label=city != "Paris")
        if city == "Paris":
            (path.parent.parent / "geojson_roads").mkdir()
        if city == "Vegas":
            Path(str(path) + ".aria2").touch()
    with pytest.warns(UserWarning, match="skipping"):
        ds = build_dataset(dict(type="spacenet3_roads", root=str(tmp_path)))
    assert len(ds) == 1 and "Khartoum" in ds.image_paths[0]


@pytest.mark.parametrize("paper", list(PAPERS))
def test_registry_models(paper):
    assert set(PAPERS) == {"hisup", "holitracer", "ffl", "polyworld", "polybuilding", "sam_road", "sat2graph"}
    meta = PAPERS[paper]
    assert meta.publication.startswith("https://") and meta.configs
    for name, row in meta.benchmarks.items():
        assert name in DATASETS and DATASETS[name].source
        assert not row.targets or row.table or row.note
    for path in meta.configs:
        cfg = load_config(str(ROOT / path), overrides=["model.pretrained=false"])
        assert cfg.model.type == paper
        with torch.device("meta"):
            model = build_model(cfg.model.to_dict())
        assert sum(p.numel() for p in model.parameters()) > 0


def _config(tmp_path, model):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                model=model,
                infer=dict(tile_size=64, overlap=16),
                data=dict(val_transforms=[dict(type="resize", width=64, height=64)]),
            )
        )
    )
    return path


def _coco(folder, filename):
    _write(
        folder / filename,
        dict(
            images=[dict(id=83, file_name="a.png", height=96, width=96)],
            annotations=[
                dict(
                    id=7,
                    image_id=83,
                    category_id=1,
                    area=6400,
                    bbox=[8, 8, 80, 80],
                    segmentation=[[8, 8, 8, 88, 88, 88, 88, 8]],
                    iscrowd=0,
                )
            ],
            categories=[dict(id=1, name="object")],
        ),
    )


def _run(tmp_path, model, dataset, extra):
    config = _config(tmp_path, model)
    args = [
        "--paper",
        model["type"],
        "--dataset",
        dataset,
        "--data-root",
        str(tmp_path),
        "--device",
        "cpu",
        "--config",
        str(config),
        "--max-images",
        "1",
        "--batch-size",
        "2",
        "--output-json",
        str(tmp_path / "metrics.json"),
        *extra,
    ]
    eval_paper.main(args)
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["num_images"] == 1
    return report


def test_holitracer_cli_and_preflight(tmp_path, monkeypatch):
    root = tmp_path / "datasets/WHU_building_dataset/test"
    _image(root / "img/a.png", 96)
    _image(root / "mask/a.png", 96)
    _coco(root, "coco_label_with_inter.json")
    cfg = dict(
        type="holitracer",
        backbone=dict(type="swin_t", embed_dim=32, depths=[1] * 4, num_heads=[2, 4, 8, 16], window_size=4),
        seg=dict(fpn_dim=32),
        multiscale_factors=[1, 3, 6],
        tracer=dict(
            crop_size=64,
            num_points=16,
            num_evolve=1,
            d=8.0,
            state_dim=32,
            offset_layers=1,
            cls_layers=1,
            offset_heads=4,
            cls_heads=4,
            offset_ff=64,
            cls_ff=64,
            corner_threshold=0.0,
        ),
    )
    model = build_model(cfg)
    paths = []
    for stage, submodel in (("seg", model.seg_model), ("vector", model.tracer_model)):
        path = tmp_path / "models/whubuilding" / stage / "best_model.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": submodel.legacy_state_dict()}, path)
        paths.append(str(path))
    monkeypatch.setenv("EARTHVEC_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("EARTHVEC_WEIGHTS_ROOT", str(tmp_path / "models"))
    check_readiness.main(["--output-md", str(tmp_path / "table.md"), "--output-json", str(tmp_path / "table.json")])
    rows = json.loads((tmp_path / "table.json").read_text())
    assert len(rows) == sum(len(meta.benchmarks) for meta in PAPERS.values())
    assert [row["dataset"] for row in rows if row["status"] == "ready_eval"] == ["whu_building"]
    assert "missing_dataset" in (tmp_path / "table.md").read_text()
    calls = []
    original = type(model).forward_raw

    def predict(self, x):
        assert x.shape[1:] == (3, 3, 64, 64)
        calls.append(len(x))
        actual = original(self, x)["seg_logits"]
        assert actual.isfinite().all()
        # Force one object spanning four overlapping windows. Run the real tracer.
        return {"seg_logits": torch.stack([-x[:, 0, 0], x[:, 0, 0]], dim=1)}

    monkeypatch.setattr(type(model), "forward_raw", predict)
    traced = []
    refine = type(model.tracer_model).refine_polygons

    def trace(self, image, polys):
        traced.append((image.shape, len(polys)))
        return refine(self, image, polys)

    monkeypatch.setattr(type(model.tracer_model), "refine_polygons", trace)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)
    report = _run(
        tmp_path,
        cfg,
        "whu_building",
        [
            "--seg-checkpoint",
            paths[0],
            "--tracer-checkpoint",
            paths[1],
            "--save-coco",
            str(tmp_path / "predictions.json"),
        ],
    )
    assert sum(calls) == 9 and max(calls) == 2
    assert traced == [((3, 96, 96), 1)]
    assert report["backend"] == "earthvec.metrics"
    assert report["metrics"]["IoU"] == report["metrics"]["F1"] == 100
    assert {"PoLiS", "CIoU", "AP", "AP50", "AP75", "MTA", "N-ratio"} <= report["metrics"].keys()
    assert json.loads((tmp_path / "predictions.json").read_text())[0]["image_id"] == 83


@pytest.mark.parametrize("name", ["sat2graph", "sam_road"])
def test_road_cli(tmp_path, name, monkeypatch):
    if name == "sat2graph":
        cfg = dict(
            type=name,
            backbone=dict(type="dla_sat2graph", base_channels=2),
            gte_mode="official_19ch",
            vertex_threshold=1.0,
        )
    else:
        cfg = dict(
            type=name,
            architecture="official",
            image_size=64,
            backbone=dict(type="sam_vit_b", embed_dim=32, depth=1, num_heads=4, window_size=4, out_chans=16),
            node_threshold=1.0,
            road_threshold=1.0,
        )
    _image(tmp_path / "cityscale/test/images/a.png", 96)
    _write(tmp_path / "cityscale/test/graphs/a.json", dict(nodes=[[5, 5], [75, 75]], edges=[[0, 1]]))
    path = tmp_path / "road.pth"
    torch.save({"state_dict": build_model(cfg).state_dict()}, path)
    from earthvec.postprocess.stitching import LineStitcher

    original = LineStitcher.__call__
    counts = []

    def stitch(self, preds, h, w):
        counts.append(len(preds))
        return original(self, preds, h, w)

    monkeypatch.setattr(LineStitcher, "__call__", stitch)
    report = _run(tmp_path, cfg, "cityscale", ["--checkpoint", str(path)])
    if name == "sam_road":
        assert counts == []  # The official two-pass path never stitches tile graphs.
        assert report["protocol"]["inference"] == "sam_road_scene"
    else:
        assert counts == [4]
    assert report["metrics"] == {"APLS": 0, "TOPO-F1": 0, "Buffer-F1": 0}


def test_crowd_cli(tmp_path):
    _image(tmp_path / "crowdai/val/images/a.png", 96)
    _coco(tmp_path / "crowdai/val", "annotation.json")
    cfg = dict(
        type="polybuilding",
        backbone="resnet18",
        hidden_dim=32,
        num_queries=4,
        num_vertices=8,
        num_encoder_layers=1,
        num_decoder_layers=1,
        nheads=4,
        score_threshold=1.0,
    )
    path = tmp_path / "earthvec.pth"
    torch.save({"model": build_model(cfg).state_dict()}, path)
    report = _run(tmp_path, cfg, "crowdai", ["--checkpoint", str(path)])
    assert report["protocol"]["bn_mode"] == "eval"
    assert report["metrics"]["AP"] == 0
    rows = check_readiness.inspect(tmp_path, tmp_path / "none")
    assert {r["status"] for r in rows if r["dataset"] == "crowdai"} == {"missing_checkpoint", "needs_training"}


def test_spacenet_1m_training_and_eval_use_the_same_top_origin(tmp_path, monkeypatch):
    base = tmp_path / "RGB_1.0_meter"
    _write(tmp_path / "data_split.json", dict(train=["a"], validation=["b"], test=["c"]))
    for key in "abc":
        _image(base / (key + ("_rgb.png" if key == "b" else "__rgb.png")))
        suffix = "__gt_graph_dense.p" if key == "b" else "__gt_graph.p"
        (base / (key + suffix)).write_bytes(pickle.dumps({(54, 7): [(54, 22)]}))
    # The sparse file wins if both are present.
    (base / "a__gt_graph_dense.p").write_bytes(pickle.dumps({(10, 7): [(10, 22)]}))
    expected = [[7, 10], [22, 10]]
    for split, key in zip(("train", "val", "test"), "abc"):
        dataset = build_dataset(
            dict(type="spacenet3_roads", root=str(tmp_path), split=split, tile_size=32, crop_mode="grid"),
            target_encoder=dict(type="sat2graph", gte_mode="official_19ch", target_stride=1),
        )
        assert len(dataset.image_paths) == 1 and Path(dataset.image_paths[0]).name.startswith(key)
        for _ in range(2):
            np.testing.assert_equal(dataset._full_vectors(0)[0].nodes, expected)
        # Flip in the 64 px parent image before clipping to the top-left 32 px window.
        gte = dataset[0]["gte"]
        assert gte.shape == (19, 32, 32) and gte[0, 10, 7] == 1 and gte[0, 10, 22] == 1

    seen = []
    original = eval_paper.LineMetrics.update

    def capture(self, pred, gt):
        seen.append(gt[0].nodes)
        return original(self, pred, gt)

    monkeypatch.setattr(eval_paper.LineMetrics, "update", capture)
    cfg = dict(type="sat2graph", backbone=dict(type="dla_sat2graph", base_channels=2),
               gte_mode="official_19ch", vertex_threshold=1.0)
    path = tmp_path / "road.pt"
    torch.save({"model": build_model(cfg).state_dict()}, path)
    _run(tmp_path, cfg, "spacenet3_roads", ["--checkpoint", str(path)])
    np.testing.assert_equal(seen, [expected])
    (base / "b__gt_graph_dense.p").unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        check_readiness.scenes(tmp_path, "spacenet3_roads", "val")


def test_spacenet_manifest_vs_raw_train(tmp_path):
    _chip(tmp_path, "AOI_3_Paris", "SN3_roads", "roads")
    with pytest.raises(FileNotFoundError):
        check_readiness.scenes(tmp_path, "spacenet3_roads", "test")
    _write(tmp_path / "data_split.json", dict(test=["AOI_3_Paris_1"]))
    base = tmp_path / "RGB_1.0_meter"
    _image(base / "AOI_3_Paris_1__rgb.png", 400)
    (base / "AOI_3_Paris_1__gt_graph.p").write_bytes(pickle.dumps({(20, 10): [(30, 20)]}))
    records, ds = check_readiness.scenes(tmp_path, "spacenet3_roads", "test")
    assert len(records) == 1 and len(ds._full_vectors(0)) == 1


@pytest.mark.parametrize(
    "cfg",
    [
        dict(type="hisup", backbone="resnet18", head_channels=64, mask_threshold=1.0),
        dict(type="ffl", backbone=dict(type="unet", base_channels=8), polygonize_method="simple", seg_threshold=1.0),
        dict(
            type="polyworld",
            backbone="r2unet_small",
            target_stride=1,
            embed_dim=8,
            gnn_layers=2,
            max_vertices=12,
            sinkhorn_iters=10,
            vertex_threshold=1.0,
        ),
    ],
)
def test_strict_polygon_cli(tmp_path, cfg, monkeypatch):
    _image(tmp_path / "crowdai/val/images/a.png", 96)
    _coco(tmp_path / "crowdai/val", "annotation.json")
    path = tmp_path / "model.pth"
    if cfg["type"] == "ffl":
        forward = eval_paper.FFLVectorizer.forward_raw

        def check_native(model, x):
            # The fixture config requests a resize to 64. FFL keeps the chip's native grid.
            assert x.shape == (1, 3, 96, 96)
            torch.testing.assert_close(x.mean((2, 3)), torch.zeros(1, 3), atol=1e-5, rtol=0)
            torch.testing.assert_close(x.std((2, 3), unbiased=False), torch.ones(1, 3))
            return forward(model, x)

        monkeypatch.setattr(eval_paper.FFLVectorizer, "forward_raw", check_native)
    torch.save({"state_dict": {"module." + k: v for k, v in build_model(cfg).state_dict().items()}}, path)
    report = _run(tmp_path, cfg, "crowdai", ["--checkpoint", str(path)])
    assert report["protocol"]["bn_mode"] == "eval"
    assert {"AP", "AP50", "AP75", "CIoU", "IoU", "PoLiS", "MTA", "N-ratio"} <= report["metrics"].keys()


def test_legacy_scores_closed_ring_and_empty_scene():
    images = [dict(id=1, width=64, height=64), dict(id=2, width=64, height=64)]
    ring = [8, 8, 8, 48, 48, 48, 48, 8]
    truth = [dict(image_id=1, segmentation=[ring + ring[:2]])]
    pred = [dict(image_id=i, segmentation=[ring]) for i in [1, 2]]
    scores = eval_paper._legacy_vector_scores(images, truth, pred, False)
    # Historical C-IoU counts the duplicated closing point, and ignores
    # unannotated images. PoLiS of identical exteriors is zero.
    assert scores["ciou"] == pytest.approx(8 / 9)
    assert scores["polis"] == 0


def test_holi_reflect_padding_and_average_logits():
    from types import SimpleNamespace

    size = 16
    rgb = np.arange(21 * 25 * 3, dtype=np.uint8).reshape(21, 25, 3)
    padded = np.pad(rgb, ((40, 40), (40, 40), (0, 0)), mode="reflect")
    batches = []

    def predict(inputs):
        batches.extend(inputs)
        out = torch.zeros(len(inputs), 2, size, size)
        out[:, 1] = inputs[:, 0, 0]
        return {"seg_logits": out}

    model = SimpleNamespace(
        multiscale_factors=[1, 3, 6], seg_model=SimpleNamespace(score_threshold=0.5), forward_raw=predict
    )
    mask = eval_paper.whole_mask(model, rgb, size, 3, torch.device("cpu"), False)
    assert np.array_equal(mask, rgb[..., 0] > 123.675)
    for k, side in enumerate((16, 48, 96)):
        offset = 48 - side // 2
        crop = cv2.resize(padded[offset : offset + side, offset : offset + side], (16, 16))
        assert torch.equal(batches[0][k], eval_paper._normalize(crop))


@pytest.mark.parametrize("mode,expected,batch", [("auto", "train", 6), ("eval", "eval", 2)])
def test_crowd_small_category_and_polyworld_bn(tmp_path, monkeypatch, mode, expected, batch):
    root = tmp_path / "crowdai/val"
    _image(root / "images/a.png", 96)
    _coco(root, "annotation.json")
    full = json.loads((root / "annotation.json").read_text())
    full["annotations"][0]["category_id"] = 100
    full["categories"][0]["id"] = 100
    _write(root / "annotation.json", full)
    small = {
        "images": [dict(full["images"][0], id=i) for i in range(1, 7)],
        "annotations": [dict(full["annotations"][0], image_id=i, id=i) for i in range(1, 7)],
        "categories": full["categories"],
    }
    _write(root / "annotation-small.json", small)
    assert len(check_readiness.scenes(root.parent, "crowdai", "val")[0]) == 1
    rows = check_readiness.inspect(tmp_path, tmp_path, small=True)
    assert all(r["images"] == 6 and r["split"] == "val-small" for r in rows if r["dataset"] == "crowdai")

    calls = []

    class Release(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm2d(3)

        def forward_raw(self, x):
            assert self.bn.training == (expected == "train")
            assert not torch.is_grad_enabled()
            assert x.shape == (batch, 3, 320, 320)
            assert x.min() == 0 and x.max().item() == pytest.approx(235 / 255)
            calls.append(len(x))
            return {"features": self.bn(x)}

        def postprocess(self, raw, data):
            poly = box(8, 8, 88, 88)
            return [
                VectorCollection([PolygonFeature(poly, category_id=42)], meta).scale(320 / 96, 320 / 96)
                for meta in data["meta"]
            ]

    monkeypatch.setattr(eval_paper.PolyWorldVectorizer, "from_official", lambda *a, **kw: Release())
    if mode == "eval":
        # Also exercise the polygon evaluator when pycocotools is installed.
        monkeypatch.setitem(sys.modules, "pycocotools.coco", None)
    output, saved = tmp_path / "metrics.json", tmp_path / "pred.json"
    args = [
        "--paper",
        "polyworld",
        "--dataset",
        "crowdai",
        "--small",
        "--data-root",
        str(tmp_path),
        "--checkpoint",
        str(tmp_path),
        "--output-json",
        str(output),
        "--save-coco",
        str(saved),
    ]
    if mode != "auto":
        args += ["--bn-mode", mode, "--batch-size", str(batch)]
    eval_paper.main(args)
    report = json.loads(output.read_text())
    assert report["protocol"]["bn_mode"] == expected and report["protocol"]["batch_size"] == batch
    assert report["metrics"]["AP"] == pytest.approx(100)
    assert calls == [batch] * (6 // batch)
    assert {a["category_id"] for a in json.loads(saved.read_text())} == {1}
    assert json.loads((root / "annotation-small.json").read_text()) == small


def test_ffl_distance_blending_and_scene_normalization():
    rgb = np.zeros((8, 16, 3), np.uint8)
    rgb[:, :, 0] = np.arange(16)
    rgb[:, :, 1] = 255
    seen = []

    class Fields(torch.nn.Module):
        def forward_raw(self, x):
            assert not torch.is_grad_enabled()
            seen.extend(x)
            # Give each patch a distinct constant response, including the final partial batch.
            seg = torch.arange(len(seen) - len(x), len(seen)).float()[:, None, None, None] / 2
            seg = seg.expand(-1, 1, 8, 8)
            return {"seg": seg, "crossfield": (2 * seg - 1).expand(-1, 4, -1, -1)}

        def postprocess(self, raw, batch):
            assert len(seen) == 3
            assert raw["seg"].shape == (1, 1, 8, 16)
            return [raw]

    pipeline = GeoInferencePipeline(Fields(), tile_size=8, overlap=4, batch_size=2, device="cpu")
    fused = eval_paper.ffl_scene(pipeline, rgb)
    x = np.arange(16)
    expected = (x - x.mean()) / x.std()
    for i, patch in enumerate(seen):
        np.testing.assert_allclose(patch[0, 0], expected[4 * i : 4 * i + 8], atol=1e-6)
        assert torch.count_nonzero(patch[1:]) == 0
    # At row 3 the two EDT ramps are [4,3,2,1] and [1,2,3,4].
    np.testing.assert_allclose(fused["seg"][0, 0, 3, 4:8], [0.1, 0.2, 0.3, 0.4])
    assert fused["seg"][0, 0, 0, 4] == 0.25
    assert fused["seg"][0, 0, -1, -1] == 1
    torch.testing.assert_close(fused["crossfield"], (2 * fused["seg"] - 1).expand(-1, 4, -1, -1))


def test_ffl_inria_overall_pixel_metrics(tmp_path, monkeypatch):
    # Two scenes with different foreground areas. Score the rasterized polygons
    # against the masks, without averaging per-scene ratios or limiting detections.
    root = tmp_path / "inria/train"
    polys = [box(2 * x, 2 * y, 2 * x + 1, 2 * y + 1) for x in range(11) for y in range(10)]
    for i in [1, 2]:
        _image(root / f"images/austin{i}.tif", 32)
        gt = np.zeros((32, 32), np.uint8)
        if i == 1:
            gt[0:20:2, 0:22:2] = 255
        else:
            gt[:10, :5] = 255
        (root / "gt").mkdir(exist_ok=True)
        assert cv2.imwrite(str(root / f"gt/austin{i}.tif"), gt)

    calls = []

    def fake_scene(pipeline, rgb):
        assert (pipeline.tile_size, pipeline.overlap) == (1024, 200)
        assert pipeline.model.polygonize_method == "simple"
        calls.append(1)
        return VectorCollection(
            [PolygonFeature(p) for p in polys] if len(calls) == 1 else [], eval_paper.GeoMeta(32, 32)
        )

    def load(paper, params, paths):
        return eval_paper.FFLVectorizer(backbone="unet_small", polygonize_method=params["polygonize_method"])

    monkeypatch.setattr(eval_paper, "load_model", load)
    monkeypatch.setattr(eval_paper, "ffl_scene", fake_scene)
    output = tmp_path / "metrics.json"
    eval_paper.main(
        [
            "--paper",
            "ffl",
            "--dataset",
            "inria",
            "--data-root",
            str(tmp_path),
            "--checkpoint",
            "fake",
            "--polygonize-method",
            "simple",
            "--output-json",
            str(output),
        ]
    )
    metrics = json.loads(output.read_text())["metrics"]
    assert metrics["overall_pixel_IoU"] == pytest.approx(100 * 110 / 160)
    assert metrics["overall_pixel_F1"] == pytest.approx(100 * 220 / 270)
    assert metrics["overall_pixel_Acc"] == pytest.approx(100 * (1 - 50 / 2048))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_sam_road_scene_crosses_seam_and_pools_edges(batch_size):
    class Road(torch.nn.Module):
        node_threshold = road_threshold = 0.6
        nms_radius, road_nms_radius = 1, 3
        neighbor_radius, max_neighbors = 12, 2
        edge_threshold, as_lines = 0.55, False

        def __init__(self):
            super().__init__()
            self.encoded = self.queried = 0

        def forward_raw(self, x):
            assert not torch.is_grad_enabled()
            self.encoded += len(x)
            # One cached scalar per window, identifying left and right views.
            logits = x[:, :1].clone()
            # Only the left view sees this false peak in the overlap.
            logits[x[:, 0, 12, 8] > 0, 0, 12, 23] = 20
            return dict(keypoint_logits=logits, road_logits=x[:, 1:2], image_embed=x[:, 2:, :1, :1])

        def bilinear_sampler(self, features, points):
            assert self.encoded == 2  # Both windows were encoded before topology inference.
            self.queried += len(points)
            return features.flatten(2).transpose(1, 2).expand(-1, points.shape[1], -1)

        def topo_net(self, points, features, pairs, valid):
            assert points.min() >= 0 and points.max() <= 32
            assert pairs.shape == (*valid.shape, 2)
            assert valid.sum() == 4 * len(points)
            # Distinct scores from opposite directions and overlapping views.
            prob = features[:, :, :1] + torch.where(pairs[..., 0] < pairs[..., 1], 0.05, -0.05)
            return None, prob.unsqueeze(-1)

    image = np.full((32, 48, 3), -10, np.float32)
    image[12, [8, 18, 38], 0] = 10
    image[12, [19, 28], 1] = 10  # Suppress 19 in favor of the keypoint at 18.
    image[:, :16, 2], image[:, 16:, 2] = 0.6, 0.9
    model = Road()
    pipeline = GeoInferencePipeline(
        model, device="cpu", batch_size=batch_size, tile_size=32, overlap=16, normalize="scale"
    )
    graph = eval_paper.sam_road_scene(pipeline, image, patches_per_edge=2)[0]
    assert model.queried == model.encoded == 2
    edges = {tuple(sorted(graph.nodes[pair, 0])): score for pair, score in zip(graph.edges, graph.edge_scores)}
    assert edges == pytest.approx({(8, 18): 0.6, (18, 28): 0.75, (28, 38): 0.9})
    assert len(graph.nodes) == 4 and len(graph.edges) == 3


def test_sam_road_release_sampling():
    assert eval_paper.patch_origins(400, 400, 256, 2, 0) == [(0, 0), (0, 144), (144, 0), (144, 144)]
    grid = eval_paper.patch_origins(2048, 2048, 512, 16, 64)
    assert len(grid) == 256 and grid[0] == (64, 64) and grid[-1] == (1472, 1472)
    assert grid[1] == (64, 158)
    with pytest.raises(ValueError, match="cover"):
        eval_paper.patch_origins(2048, 2048, 512, 2, 64)
