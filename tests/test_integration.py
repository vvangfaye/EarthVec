"""Cross-method end-to-end integration tests through GeoInferencePipeline & MetricEvaluator."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

import earthvec as ev
from earthvec.core.registry import DATASETS
from earthvec.datasets import build_dataset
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
        {"type": "polyworld", "backbone": "resnet18", "decoder_channels": (32, 32, 16), "embed_dim": 16, "gnn_layers": 1, "max_vertices": 16},
        {"type": "polybuilding", "backbone": "resnet18"},
        {"type": "sat2graph", "backbone": "resnet18", "decoder_channels": (32, 32, 16), "feat_channels": 16},
        {"type": "sam_road", "backbone": "resnet18"},
    ],
    ids=lambda cfg: cfg["type"],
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
    expected = {
        "seg_polygon", "holitracer", "holitracer_seg", "holitracer_tracer", "hisup", "ffl",
        "centerline_vec", "graph_vec", "polyworld", "polybuilding", "sat2graph", "sam_road",
    }
    assert models == expected
    assert len(models) == 12
    expected_datasets = {
        "coco_polygon", "crowdai", "inria", "spacenet_buildings", "whu_building", "glh_water",
        "vhr_road", "large_scene", "holitracer_h5", "line_vector", "spacenet3_roads",
        "deepglobe_roads", "cityscale", "vhr_road_centerline", "whu_building_tiles",
        "massachusetts_buildings", "xview2", "airs", "loveda", "open_buildings",
        "massachusetts_roads", "global_scale", "spacenet5_roads", "river_centerline",
    }
    assert set(DATASETS.keys()) == expected_datasets
    assert len(DATASETS.keys()) == 24
    assert callable(ev.predict_raster)
    assert callable(ev.evaluate_vectors)
    assert ev.build_dataset is build_dataset


@pytest.mark.parametrize("filename", ["README.md", "README_zh-CN.md", "docs/GUIDE.md", "docs/BENCHMARKS.md"])
def test_documentation_relative_links_and_anchors(filename):
    root = Path(__file__).resolve().parents[1]
    path = root / filename
    text = path.read_text(encoding="utf-8")
    links = re.findall(r'\]\(([^)]+)\)|(?:href|src|srcset)=["\']([^"\']+)["\']', text)
    for markdown_link, html_link in links:
        link = urlsplit(markdown_link or html_link)
        if link.scheme or link.netloc:
            continue
        target = path.parent / unquote(link.path) if link.path else path
        assert target.is_file(), f"{filename}: missing target {target}"
        if link.fragment:
            content = target.read_text(encoding="utf-8")
            anchors = set(re.findall(r'\bid=["\']([^"\']+)["\']', content))
            for heading in re.findall(r"^#{1,6}\s+(.+)$", content, re.MULTILINE):
                slug = re.sub(r"[^\w\-\s]", "", heading.lower()).replace(" ", "-")
                anchors.add(slug)
            assert unquote(link.fragment) in anchors, f"{filename}: missing anchor {link.fragment}"


@pytest.mark.parametrize("filename", ["docs/GUIDE.md", "docs/source/datasets.md"])
def test_documentation_lists_all_registered_datasets(filename):
    text = (Path(__file__).resolve().parents[1] / filename).read_text(encoding="utf-8")
    names = set(re.findall(r"`([a-z0-9_]+)`", text))
    assert set(DATASETS.keys()) <= names
