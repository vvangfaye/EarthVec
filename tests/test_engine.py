"""Tests for stitching, the large-raster inference pipeline and the trainer."""

import numpy as np
import pytest
import torch
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from earthvec.core import GEO, GraphFeature, PolygonFeature, VectorCollection
from earthvec.engine import GeoInferencePipeline, Trainer
from earthvec.geo import load_vectors, make_geometa, write_raster
from earthvec.models import build_model
from earthvec.models.base import BaseVectorizer


class OracleModel(BaseVectorizer):
    """Returns the ground truth clipped to each tile window (perfect but truncated predictions)."""

    def __init__(self, gt_geo: VectorCollection, task_type: str = "polygon", multiscale=False):
        super().__init__()
        self.gt = gt_geo
        self.task_type = task_type
        self.requires_multiscale_context = multiscale
        self.multiscale_factors = (1, 3) if multiscale else (1,)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward_raw(self, image):
        return {"x": image.mean(dim=tuple(range(1, image.ndim)))}

    def compute_loss(self, outputs, batch):
        return {"loss": outputs["x"].sum() * 0}

    def postprocess(self, outputs, batch=None):
        out = []
        for meta in batch["meta"]:
            win = VectorCollection(self.gt.features, meta, GEO).clip(meta.bounds)
            out.append(win.to_pixel(meta))
        return out


def _scene_meta(h=700, w=900):
    return make_geometa(h, w, 300000.0, 4000000.0, 0.5, "EPSG:32650")


def test_polygon_stitcher_with_oracle():
    meta = _scene_meta()
    rng = np.random.default_rng(0)
    polys = []
    while len(polys) < 40:
        x, y = rng.uniform(0, 850), rng.uniform(0, 650)
        w, h = rng.uniform(15, 140, 2)
        p = box(x, y, min(x + w, 900), min(y + h, 700))
        if not any(p.buffer(2).intersects(q) for q in polys):
            polys.append(p)
    gt_px = VectorCollection([PolygonFeature(p) for p in polys], meta)
    model = OracleModel(gt_px.to_geo())
    img = np.full((700, 900, 3), 50, np.uint8)
    pipe = GeoInferencePipeline(model, tile_size=256, overlap=64, batch_size=3, device="cpu", skip_empty=False)
    out = pipe.predict_raster(img, meta=meta)
    assert out.coord_space == GEO
    px = out.to_pixel(meta)
    assert len(px) == len(polys)
    got = unary_union(px.geometries)
    ref = unary_union(polys)
    assert got.symmetric_difference(ref).area < 1e-3 * ref.area
    # each polygon simple: union of seams removed redundant vertices
    for f in px:
        assert len(f.geometry.exterior.coords) - 1 <= 8


def test_line_stitcher_with_oracle():
    meta = _scene_meta(600, 600)
    roads = [LineString([(0, 300.25), (600, 300.25)]), LineString([(150.5, 0), (150.5, 600)]), LineString([(20, 20), (580, 560)])]
    gt = VectorCollection([GraphFeature.from_lines(roads)], meta)
    model = OracleModel(gt.to_geo(), task_type="line")
    pipe = GeoInferencePipeline(model, tile_size=200, overlap=50, device="cpu", skip_empty=False)
    out = pipe.predict_raster(np.ones((600, 600, 3), np.uint8), meta=meta).to_pixel(meta)
    assert len(out) == 1 and isinstance(out[0], GraphFeature)
    total = out[0].geometry.length
    assert total == pytest.approx(sum(r.length for r in roads), rel=1e-3)
    # topology: graph is connected (crossing roads share nodes)
    import networkx as nx

    g = out[0].to_networkx()
    assert nx.number_connected_components(g) == 1


def test_pipeline_on_geotiff_matches_labels(tmp_path, geo_scene):
    gt = load_vectors(geo_scene["vector_path"])
    model = OracleModel(gt)
    pipe = GeoInferencePipeline(model, tile_size=96, overlap=32, device="cpu")
    out_path = str(tmp_path / "pred.gpkg")
    out = pipe.predict_raster(geo_scene["image_path"], output=out_path)
    loaded = load_vectors(out_path)
    assert len(loaded) == len(gt) == len(out)
    a, b = unary_union(loaded.geometries), unary_union(gt.geometries)
    assert a.symmetric_difference(b).area < 1e-3 * b.area


def test_pipeline_multiscale_input_shape(geo_scene):
    gt = load_vectors(geo_scene["vector_path"])
    model = OracleModel(gt, multiscale=True)
    seen = {}
    orig = model.forward_raw

    def spy(x):
        seen["shape"] = tuple(x.shape)
        return orig(x)

    model.forward_raw = spy
    GeoInferencePipeline(model, tile_size=64, overlap=16, batch_size=2, device="cpu").predict_raster(geo_scene["image_path"])
    assert seen["shape"][1:] == (2, 3, 64, 64)


def test_seg_baseline_train_and_predict(tmp_path, building_scene):
    from earthvec.datasets import VectorPatchDataset

    img, mask, polys = building_scene
    p = write_raster(str(tmp_path / "a.png"), img)
    vc = VectorCollection([PolygonFeature(q) for q in polys])
    ds = VectorPatchDataset([(p, vc)] * 8, tile_size=64, target_encoder="mask")
    model = build_model({"type": "seg_polygon", "backbone": "resnet18", "decoder_channels": (32, 32, 16)})
    trainer = Trainer(
        model, ds, ds, work_dir=str(tmp_path / "run"), epochs=3, batch_size=4, lr=1e-3, num_workers=0, amp=False, device="cpu", log_interval=0
    )
    rec = trainer.fit()
    assert (tmp_path / "run" / "best.pth").exists() and (tmp_path / "run" / "last.pth").exists()
    assert rec["epoch"] == 3 and np.isfinite(rec["train_loss"])
    assert trainer.history[-1]["train_loss"] < trainer.history[0]["train_loss"]
    # resume + reload checkpoint through the model zoo
    m2 = build_model(
        {"type": "seg_polygon", "backbone": "resnet18", "decoder_channels": (32, 32, 16)}, checkpoint=str(tmp_path / "run" / "best.pth")
    )
    out = GeoInferencePipeline(m2, tile_size=64, overlap=16, device="cpu").predict_raster(img)
    assert isinstance(out, VectorCollection)
    for f in out:
        assert f.geometry.is_valid
    t2 = Trainer(model, ds, None, work_dir=str(tmp_path / "run2"), epochs=4, batch_size=4, num_workers=0, device="cpu",
                 resume=str(tmp_path / "run" / "last.pth"), log_interval=0)
    assert t2.epoch == 3
    t2.fit()
    assert len(t2.history) == 1
