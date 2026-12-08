import json

import numpy as np
import pytest
from shapely.geometry import LineString, box

from earthvec.core import (
    GEO,
    BoundingBox,
    GraphFeature,
    LineFeature,
    PolygonFeature,
    Registry,
    VectorCollection,
    load_config,
    save_config,
)
from earthvec.geo import make_geometa


def test_bounding_box_ops():
    a, b = BoundingBox(0, 0, 10, 10), BoundingBox(5, 5, 20, 20)
    assert a.intersects(b)
    assert tuple(a & b) == (5, 5, 10, 10)
    assert tuple(a | b) == (0, 0, 20, 20)
    assert not a.intersects(BoundingBox(11, 11, 12, 12))
    assert a.contains(BoundingBox(1, 1, 2, 2))
    with pytest.raises(ValueError):
        BoundingBox(1, 0, 0, 1)


def test_geometa_roundtrip_and_window():
    meta = make_geometa(100, 200, 500000.0, 3000000.0, 0.5)
    pts = np.array([[0, 0], [200, 100], [12.5, 33.25]])
    geo = meta.pixel_to_geo(pts)
    assert np.allclose(geo[0], [500000.0, 3000000.0])
    assert np.allclose(geo[1], [500100.0, 2999950.0])
    assert np.allclose(meta.geo_to_pixel(geo), pts)
    win = meta.window(10, 20, 30, 40)
    assert np.allclose(win.pixel_to_geo(np.array([[0, 0]])), meta.pixel_to_geo(np.array([[10, 20]])))
    assert meta.gsd == 0.5
    assert meta.crs_string() == "EPSG:32650"
    b = meta.bounds
    assert np.allclose(tuple(b), (500000.0, 2999950.0, 500100.0, 3000000.0))


def test_vector_collection_conversions(tmp_path):
    meta = make_geometa(64, 64, 1000.0, 2000.0, 2.0)
    vc = VectorCollection(
        [
            PolygonFeature(box(1, 1, 10, 10), 2, 0.9, {"name": "a"}),
            LineFeature(LineString([(0, 0), (5, 5)])),
            GraphFeature(np.array([[0, 0], [10, 0], [10, 10]]), np.array([[0, 1], [1, 2]])),
        ],
        meta,
    )
    assert len(vc.polygons()) == 1 and len(vc.lines()) == 1 and len(vc.graphs()) == 1
    g = vc.to_geo()
    assert g.coord_space == GEO
    assert np.allclose(g[0].geometry.bounds, (1002, 1980, 1020, 1998))
    back = g.to_pixel()
    assert back[0].geometry.equals_exact(vc[0].geometry, 1e-9)
    assert np.allclose(back[2].nodes, vc[2].nodes)
    gj = vc.to_geojson_dict()
    json.dumps(gj)
    assert gj["features"][0]["properties"]["category_id"] == 2
    anns = vc.to_coco_annotations(image_id=3)
    assert len(anns) == 1 and anns[0]["image_id"] == 3 and anns[0]["area"] == pytest.approx(81)
    rt = VectorCollection.from_coco_annotations(anns)
    assert rt[0].geometry.equals(vc[0].geometry)
    gdf = g.to_geodataframe()
    assert len(gdf) == 3 and gdf.crs is not None


def test_clip_translate_graph():
    vc = VectorCollection(
        [
            PolygonFeature(box(-5, -5, 5, 5)),
            GraphFeature(np.array([[-10, 2], [10, 2], [10, 20]]), np.array([[0, 1], [1, 2]])),
        ]
    )
    c = vc.clip(BoundingBox(0, 0, 8, 8)).translate(1, 1)
    assert c[0].geometry.area == pytest.approx(25)
    assert c[0].geometry.bounds == (1, 1, 6, 6)
    assert isinstance(c[1], GraphFeature)
    assert c[1].geometry.length == pytest.approx(8)


def test_graph_networkx_roundtrip():
    g = GraphFeature(np.array([[0, 0], [1, 0], [1, 1]]), np.array([[0, 1], [1, 2]]))
    nxg = g.to_networkx()
    g2 = GraphFeature.from_networkx(nxg)
    assert len(g2.nodes) == 3 and len(g2.edges) == 2
    assert list(g.degrees()) == [1, 2, 1]
    g3 = GraphFeature.from_lines([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])])
    assert len(g3.nodes) == 3 and len(g3.edges) == 2


def test_registry():
    r = Registry("t")

    @r.register("Foo")
    class Foo:
        def __init__(self, a=1):
            self.a = a

    assert "foo" in r and r.build({"type": "foo", "a": 3}).a == 3
    assert r.build("foo").a == 1
    with pytest.raises(KeyError):
        r.get("bar")
    with pytest.raises(KeyError):
        r.register("foo", obj=lambda: None)


def test_config_inheritance(tmp_path):
    base = tmp_path / "base.yaml"
    save_config({"model": {"type": "x", "depth": 18}, "train": {"lr": 0.1, "epochs": 2}}, str(base))
    child = tmp_path / "child.yaml"
    child.write_text("_base_: base.yaml\nmodel:\n  depth: 50\ntrain:\n  _delete_: true\n  lr: 0.01\n")
    cfg = load_config(str(child), overrides=["model.extra=[1, 2]", "train.epochs=5"])
    assert cfg.model.type == "x" and cfg.model.depth == 50 and cfg.model.extra == [1, 2]
    assert cfg.train.lr == 0.01 and cfg.train.epochs == 5
    assert cfg.get_path("model.depth") == 50 and cfg.get_path("a.b", 7) == 7
