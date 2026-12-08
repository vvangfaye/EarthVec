"""Tests for visualization overlays."""

import os

import numpy as np
import torch
from shapely.geometry import LineString, Polygon

from earthvec.core import GraphFeature, LineFeature, PolygonFeature, VectorCollection
from earthvec.geo import make_geometa
from earthvec.viz import draw_frame_field, draw_lines, draw_polygons, draw_vectors, save_overlay


def test_draw_polygons_lines_graphs(tmp_path):
    img = np.full((64, 64, 3), 40, dtype=np.uint8)
    meta = make_geometa(64, 64, 500000.0, 3000000.0, 1.0)
    poly = Polygon([(10, 10), (40, 10), (40, 40), (10, 40)], [[(18, 18), (28, 18), (28, 28), (18, 28)]])
    vc = VectorCollection(
        [
            PolygonFeature(poly, category_id=1),
            LineFeature(LineString([(2, 55), (60, 55)]), category_id=2),
            GraphFeature(np.array([[5, 5], [50, 5], [50, 50], [58, 5]]), np.array([[0, 1], [1, 2], [1, 3]])),
        ],
        meta,
    )
    out = draw_vectors(img, vc.to_geo(), meta=meta)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    # grayscale float input also works
    gray = np.zeros((64, 64), dtype=np.float32)
    out2 = draw_polygons(gray, vc.polygons())
    assert out2.shape == (64, 64, 3) and out2.max() > 0
    out3 = draw_lines(gray, vc.lines())
    assert out3.shape == (64, 64, 3) and out3.max() > 0
    p = save_overlay(str(tmp_path / "vis.png"), out)
    assert os.path.exists(p) and os.path.getsize(p) > 0


def test_draw_frame_field():
    from earthvec.models.polygon.ffl.frame_field import angles_to_c0c2

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ang = torch.zeros((1, 64, 64), dtype=torch.float32)
    cf = angles_to_c0c2(ang)[0].numpy()  # (4, 64, 64)
    out = draw_frame_field(img, cf, step=16, scale=4.0)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8 and out.max() > 0
