"""Cross-method end-to-end integration tests through GeoInferencePipeline & MetricEvaluator."""

import pytest

import earthvec as ev
from earthvec.geo import load_vectors


@pytest.mark.parametrize(
    "model_cfg",
    [
        {"type": "seg_polygon", "backbone": "resnet18", "decoder_channels": (32, 32, 16)},
        {"type": "holitracer_seg", "backbone": "resnet18", "fpn_dim": 32, "multiscale_factors": (1, 2, 3)},
        {"type": "holitracer", "backbone": "resnet18", "seg": {"fpn_dim": 32}, "multiscale_factors": (1, 2, 3), "use_tracer": False},
        {
            "type": "holitracer",
            "backbone": "resnet18",
            "seg": {"fpn_dim": 32},
            "tracer": {
                "state_dim": 32,
                "offset_layers": 1,
                "offset_heads": 2,
                "offset_ff": 64,
                "cls_layers": 1,
                "cls_heads": 2,
                "cls_ff": 64,
                "num_evolve": 1,
                "num_points": 16,
                "crop_size": 64,
            },
            "multiscale_factors": (1, 2, 3),
            "use_tracer": True,
            "share_backbone": True,
        },
        {"type": "hisup", "backbone": "hrnet_tiny", "head_channels": 32},
        {"type": "ffl", "backbone": "unet_small", "polygonize_method": "simple"},
        {"type": "centerline_vec", "backbone": "resnet18", "decoder_channels": (32, 32, 16)},
        {"type": "graph_vec", "backbone": "resnet18", "decoder_channels": (32, 32, 16), "embed_dim": 16, "max_nodes": 16},
    ],
)
def test_all_models_geotiff_pipeline_roundtrip(tmp_path, geo_scene, model_cfg):
    model = ev.build_model(model_cfg)
    pipe = ev.GeoInferencePipeline(model, tile_size=64, overlap=16, batch_size=2, device="cpu")
    out_path = str(tmp_path / f"{model_cfg['type']}.geojson")
    vc = pipe.predict_raster(geo_scene["image_path"], output=out_path)
    assert vc.coord_space == "geo"
    assert vc.meta is not None and vc.meta.crs_string() == "EPSG:32650"
    loaded = load_vectors(out_path)
    assert len(loaded) == len(vc)
    for feat in vc:
        assert feat.geometry.is_valid


def test_top_level_lazy_exports_and_registry():
    assert ev.__version__ == "0.2.0"
    models = set(ev.list_models())
    expected = {"seg_polygon", "holitracer", "holitracer_seg", "holitracer_tracer", "hisup", "ffl", "centerline_vec", "graph_vec"}
    assert expected.issubset(models)
    assert callable(ev.predict_raster)
    assert callable(ev.evaluate_vectors)
    assert callable(ev.build_dataset)
