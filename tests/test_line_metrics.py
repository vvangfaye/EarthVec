"""Unit tests for line / road-network metrics (buffer F1, TOPO, APLS, Chamfer, Hausdorff)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString

from earthvec.core.registry import METRICS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.metrics.evaluator import evaluate_vectors
from earthvec.metrics.line import (
    LineMetrics,
    apls,
    buffer_f1,
    chamfer_distance,
    hausdorff_distance,
    topo_metric,
)


def _grid_road_graph() -> VectorCollection:
    """A 2x2 planar road grid (9 nodes, 12 edges, 40 px spacing)."""
    xs = [10.0, 50.0, 90.0]
    ys = [10.0, 50.0, 90.0]
    nodes = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)
    edges = np.array(
        [
            # horizontal
            [0, 1], [1, 2],
            [3, 4], [4, 5],
            [6, 7], [7, 8],
            # vertical
            [0, 3], [3, 6],
            [1, 4], [4, 7],
            [2, 5], [5, 8],
        ],
        dtype=np.int64,
    )
    return VectorCollection([GraphFeature(nodes, edges)], meta=GeoMeta(height=100, width=100))


def _line_cross() -> VectorCollection:
    return VectorCollection(
        [
            LineFeature(LineString([(10.0, 50.0), (50.0, 50.0), (90.0, 50.0)])),
            LineFeature(LineString([(50.0, 10.0), (50.0, 50.0), (50.0, 90.0)])),
        ],
        meta=GeoMeta(height=100, width=100),
    )


def test_identical_graphs_score_perfect():
    gt = _grid_road_graph()
    bf = buffer_f1(gt, gt, tolerance=3.0)
    assert bf["precision"] == pytest.approx(1.0)
    assert bf["recall"] == pytest.approx(1.0)
    assert bf["f1"] == pytest.approx(1.0)
    assert bf["iou"] == pytest.approx(1.0)

    tp = topo_metric(gt, gt, interval=5.0, match_radius=6.0, propagation_distance=100.0, n_seeds=40)
    assert tp["precision"] == pytest.approx(1.0)
    assert tp["recall"] == pytest.approx(1.0)
    assert tp["f1"] == pytest.approx(1.0)

    ap = apls(gt, gt, control_spacing=20.0, snap_radius=5.0)
    assert ap["apls"] == pytest.approx(1.0)
    assert ap["apls_gt_onto_pred"] == pytest.approx(1.0)
    assert ap["apls_pred_onto_gt"] == pytest.approx(1.0)

    assert chamfer_distance(gt, gt, spacing=2.0) == pytest.approx(0.0)
    assert hausdorff_distance(gt, gt, spacing=2.0) == pytest.approx(0.0)

    # Non-planar overpass (un-noded crossing) also scores 1.0 against itself
    overpass = VectorCollection(
        [
            LineFeature(LineString([(5.0, 32.0), (59.0, 32.0)])),
            LineFeature(LineString([(32.0, 5.0), (32.0, 59.0)])),
        ]
    )
    res_ov = evaluate_vectors(overpass, overpass, task="line")
    assert res_ov["apls"] == pytest.approx(1.0)
    assert res_ov["buffer_f1"] == pytest.approx(1.0)
    assert res_ov["chamfer"] == pytest.approx(0.0)


def test_shifted_graph_degrades_distances_and_buffer():
    gt = _line_cross()
    shifted_small = gt.translate(1.5, 0.0)
    shifted_large = gt.translate(10.0, 10.0)

    assert chamfer_distance(shifted_small, gt) > 0.5
    assert hausdorff_distance(shifted_small, gt) == pytest.approx(1.5, abs=0.2)
    assert chamfer_distance(shifted_large, gt) > chamfer_distance(shifted_small, gt)
    assert hausdorff_distance(shifted_large, gt) > hausdorff_distance(shifted_small, gt)

    bf_small = buffer_f1(shifted_small, gt, tolerance=3.0)
    bf_large = buffer_f1(shifted_large, gt, tolerance=3.0)
    assert bf_small["iou"] < 1.0
    assert bf_large["f1"] < bf_small["f1"]
    assert bf_large["f1"] < 0.5
    assert apls(shifted_large, gt, control_spacing=20.0, snap_radius=5.0)["apls"] < 0.5


def test_broken_and_missing_segment_degrade_topo_and_apls():
    gt = _line_cross()

    # Broken horizontal road: remove 16 px in the middle so left & right arms disconnect
    broken = VectorCollection(
        [
            LineFeature(LineString([(10.0, 50.0), (42.0, 50.0)])),
            LineFeature(LineString([(58.0, 50.0), (90.0, 50.0)])),
            LineFeature(LineString([(50.0, 10.0), (50.0, 42.0)])),
            LineFeature(LineString([(50.0, 58.0), (50.0, 90.0)])),
        ],
        meta=gt.meta,
    )
    ap_broken = apls(broken, gt, control_spacing=15.0, snap_radius=4.0)
    tp_broken = topo_metric(broken, gt, interval=4.0, match_radius=5.0, propagation_distance=80.0, n_seeds=40)
    assert ap_broken["apls"] < 0.7
    assert tp_broken["f1"] < 0.9

    # Missing half of the cross (only horizontal road predicted)
    missing = VectorCollection([LineFeature(LineString([(10.0, 50.0), (90.0, 50.0)]))], meta=gt.meta)
    bf_miss = buffer_f1(missing, gt, tolerance=3.0)
    tp_miss = topo_metric(missing, gt, interval=4.0, match_radius=5.0, propagation_distance=80.0, n_seeds=40)
    ap_miss = apls(missing, gt, control_spacing=15.0, snap_radius=4.0)
    assert bf_miss["precision"] == pytest.approx(1.0)
    assert bf_miss["recall"] < 0.6
    assert tp_miss["f1"] < 0.85
    assert ap_miss["apls"] < 0.85


def test_empty_edge_cases():
    gt = _line_cross()
    empty = VectorCollection([], meta=gt.meta)

    # Empty pred vs non-empty gt
    for p, g in [(empty, gt), (gt, empty)]:
        bf = buffer_f1(p, g, tolerance=3.0)
        assert bf["f1"] == 0.0 and bf["iou"] == 0.0
        tp = topo_metric(p, g)
        assert tp["f1"] == 0.0
        ap = apls(p, g)
        assert ap["apls"] == 0.0
        assert math.isinf(chamfer_distance(p, g))
        assert math.isinf(hausdorff_distance(p, g))

    # Empty pred vs empty gt
    bf0 = buffer_f1(empty, empty)
    assert bf0["f1"] == 1.0 and bf0["iou"] == 1.0
    tp0 = topo_metric(empty, empty)
    assert tp0["f1"] == 1.0
    ap0 = apls(empty, empty)
    assert ap0["apls"] == 1.0
    assert chamfer_distance(empty, empty) == 0.0
    assert hausdorff_distance(empty, empty) == 0.0

    # Evaluator on empty/empty and empty/gt does not crash
    ev_both_empty = evaluate_vectors(empty, empty, task="line")
    assert ev_both_empty["buffer_f1"] == 1.0 and ev_both_empty["apls"] == 1.0
    ev_pred_empty = evaluate_vectors(empty, gt, task="line")
    assert ev_pred_empty["buffer_f1"] == 0.0 and ev_pred_empty["apls"] == 0.0


def test_line_metrics_registry_and_evaluate_vectors():
    assert "line" in METRICS
    metric = METRICS.build({"type": "line", "buffer_tolerance": 3.0})
    assert isinstance(metric, LineMetrics)

    gt1 = _grid_road_graph()
    gt2 = _line_cross()
    pred2 = VectorCollection([LineFeature(LineString([(10.0, 50.0), (90.0, 50.0)]))], meta=gt2.meta)

    metric.update(gt1, gt1)
    metric.update(pred2, gt2)
    agg = metric.compute()
    for key in ("buffer_precision", "buffer_recall", "buffer_f1", "buffer_iou", "topo_f1", "apls", "chamfer", "hausdorff"):
        assert key in agg and math.isfinite(agg[key])
    assert 0.5 < agg["buffer_f1"] < 1.0
    assert 0.5 < agg["apls"] < 1.0

    # Mapping evaluation + metric subset filtering via evaluate_vectors
    sub = evaluate_vectors({"a": gt1, "b": pred2}, {"a": gt1, "b": gt2}, task="line", metrics=["buffer", "apls"])
    assert "buffer_f1" in sub and "apls" in sub
    assert "topo_f1" not in sub and "chamfer" not in sub
