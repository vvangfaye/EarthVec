"""Tests for ``earthvec.metrics.polygon`` (pure-Python polygon metrics)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

from earthvec.core.registry import METRICS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.metrics import polygon
from earthvec.metrics.polygon import (
    ConfusionMatrix,
    PolygonMetrics,
    boundary_iou,
    ciou,
    coco_ap,
    count_vertices,
    junction_metrics,
    mask_metrics,
    max_tangent_angle_error,
    n_ratio,
    pixel_metrics,
    polis,
    polis_distance,
    polygon_iou_matrix,
)

AP_KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


def vc(polys, scores=None, cats=None, crowd=None) -> VectorCollection:
    feats = []
    for i, p in enumerate(polys):
        props = {"iscrowd": bool(crowd[i])} if crowd is not None else {}
        feats.append(
            PolygonFeature(
                p,
                category_id=1 if cats is None else cats[i],
                score=1.0 if scores is None else scores[i],
                properties=props,
            )
        )
    return VectorCollection(feats)


def scene(seed: int = 0, n: int = 6, size: int = 128):
    """Non-overlapping random axis-aligned / rotated buildings."""
    rng = np.random.default_rng(seed)
    polys = []
    for k in range(n):
        cx = 12 + (k % 3) * 40 + rng.uniform(0, 6)
        cy = 12 + (k // 3) * 40 + rng.uniform(0, 6)
        w, h = rng.uniform(10, 25, 2)
        p = box(cx, cy, cx + w, cy + h)
        if k % 2:
            p = affinity.rotate(p, rng.uniform(-30, 30), origin="center")
        polys.append(p)
    return polys


# --------------------------------------------------------------------------- #
# Identical sets
# --------------------------------------------------------------------------- #
def test_identical_sets_are_perfect():
    polys = scene()
    gt = vc(polys)
    pred = vc(polys, scores=np.linspace(0.9, 0.5, len(polys)))
    assert pixel_metrics(pred, gt, 128, 128)["iou"] == pytest.approx(1.0)
    ap = coco_ap([pred], [gt])
    assert ap["AP"] == pytest.approx(1.0)
    assert ap["AP50"] == pytest.approx(1.0)
    assert ap["AR100"] == pytest.approx(1.0)
    assert coco_ap([pred], [gt], iou_type="bbox")["AP"] == pytest.approx(1.0)
    c = ciou(pred, gt, 128, 128)
    assert c["ciou"] == pytest.approx(1.0) and c["iou"] == pytest.approx(1.0) and c["n_ratio"] == 1.0
    assert polis(pred, gt) == pytest.approx(0.0, abs=1e-9)
    assert max_tangent_angle_error(pred, gt) == pytest.approx(0.0, abs=0.5)
    j = junction_metrics(pred, gt, thresholds=(1.0, 5.0))
    assert j["junction_f1@1"] == pytest.approx(1.0) and j["junction_f1@5"] == pytest.approx(1.0)


def test_polygon_metrics_class_identical_and_registry():
    m = METRICS.build({"type": "polygon"})
    assert isinstance(m, PolygonMetrics)
    for s in range(3):
        polys = scene(seed=s)
        m.update(vc(polys), vc(polys), image_id=f"img{s}", height=128, width=128)
    out = m.compute()
    assert all(isinstance(v, float) for v in out.values())
    for k in ("iou", "iou_global", "f1", "ciou", "AP", "AP50", "junction_f1"):
        assert out[k] == pytest.approx(1.0), k
    assert out["polis"] == pytest.approx(0.0, abs=1e-9)
    assert out["mta"] == pytest.approx(0.0, abs=0.5)
    assert out["n_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m.update(vc([]), vc([]), image_id="img0")
    with pytest.raises(ValueError):
        m.compute(["nope"])


# --------------------------------------------------------------------------- #
# Pixel metrics
# --------------------------------------------------------------------------- #
def test_pixel_metrics_shift():
    gt = [box(0, 0, 10, 10)]
    pred = [box(2, 0, 12, 10)]
    r = pixel_metrics(pred, gt, 20, 20)
    assert r["iou"] == pytest.approx(80 / 120)
    assert r["f1"] == pytest.approx(160 / 200)
    assert r["precision"] == pytest.approx(0.8) and r["recall"] == pytest.approx(0.8)
    assert r["accuracy"] == pytest.approx((400 - 40) / 400)


def test_mask_metrics_and_boundary_iou_edge_cases():
    z = np.zeros((8, 8), np.uint8)
    r = mask_metrics(z, z)
    assert r["iou"] == 1.0 and r["f1"] == 1.0 and r["accuracy"] == 1.0
    o = np.ones((8, 8), np.uint8)
    r = mask_metrics(z, o)
    assert r["iou"] == 0.0 and r["recall"] == 0.0 and r["precision"] == 0.0
    assert boundary_iou(z, z) == 1.0
    assert boundary_iou(o, o) == pytest.approx(1.0)


def test_confusion_matrix():
    cm = ConfusionMatrix(num_classes=3, ignore_index=255)
    gt = np.array([[0, 0, 1, 1], [2, 2, 255, 1]])
    pr = np.array([[0, 1, 1, 1], [2, 0, 2, 1]])
    cm.update(pr, gt)
    cm2 = ConfusionMatrix(3, 255).update(pr, gt)
    cm += cm2
    expected = 2 * np.array([[1, 1, 0], [0, 3, 0], [1, 0, 1]])
    np.testing.assert_array_equal(cm.matrix, expected)
    r = cm.compute()
    np.testing.assert_allclose(r["iou"], [1 / 3, 3 / 4, 1 / 2])
    assert r["miou"] == pytest.approx(np.mean([1 / 3, 3 / 4, 1 / 2]))
    assert r["oa"] == pytest.approx(5 / 7)


# --------------------------------------------------------------------------- #
# COCO AP
# --------------------------------------------------------------------------- #
def _toy():
    gts = vc([box(0, 0, 10, 10), box(20, 0, 30, 10)])
    preds = vc(
        [box(0, 0, 10, 10), box(50, 50, 60, 60), box(20, 0, 30, 8.2)],  # IoU 1.0, 0 (FP), 0.82
        scores=[0.9, 0.8, 0.7],
    )
    return preds, gts


def test_coco_ap_hand_computed():
    preds, gts = _toy()
    # thresholds 0.50..0.80 (7): TP, FP, TP -> P envelope 1 for R<=0.5 (51 pts), 2/3 above (50 pts)
    ap_lo = (51 * 1.0 + 50 * 2 / 3) / 101
    # thresholds 0.85..0.95 (3): TP, FP, FP -> 1 for R<=0.5, 0 above
    ap_hi = 51 / 101
    for iou_type in ("segm", "bbox"):
        r = coco_ap({"a": preds}, {"a": gts}, iou_type=iou_type)
        assert r["AP"] == pytest.approx((7 * ap_lo + 3 * ap_hi) / 10)
        assert r["AP50"] == pytest.approx(ap_lo)
        assert r["AP75"] == pytest.approx(ap_lo)
        assert r["APs"] == pytest.approx(r["AP"])
        assert r["APm"] == -1 and r["APl"] == -1
        assert r["AR1"] == pytest.approx(0.5)
        assert r["AR10"] == pytest.approx((7 * 1.0 + 3 * 0.5) / 10)
        assert r["AR100"] == pytest.approx(r["AR10"]) and r["ARs"] == pytest.approx(r["AR10"])
        assert r["ARm"] == -1 and r["ARl"] == -1


def test_coco_ap_crowd_and_duplicates():
    preds, gts = _toy()
    gts.append(PolygonFeature(box(45, 45, 65, 65), properties={"iscrowd": True}))
    r = coco_ap([preds], [gts])
    # the FP now falls inside a crowd region -> ignored
    assert r["AP"] == pytest.approx((7 * 1.0 + 3 * 51 / 101) / 10)
    # duplicate detection of one GT is a false positive ranked after the TP -> AP still 1
    g = vc([box(0, 0, 40, 40)])
    p = vc([box(0, 0, 40, 40), box(0, 0, 40, 40)], scores=[0.9, 0.8])
    r = coco_ap([p], [g])
    assert r["AP"] == pytest.approx(1.0) and r["APm"] == pytest.approx(1.0) and r["APs"] == -1
    # same duplicate but ranked *first* with a worse IoU at high thresholds
    p = vc([box(0, 0, 40, 36), box(0, 0, 40, 40)], scores=[0.9, 0.8])  # IoU 0.9 / 1.0
    r = coco_ap([p], [g], iou_thresholds=[0.95])
    # first det FP (0.9 < 0.95), second TP: rc=[0, 1], pr=[0, .5] -> envelope 0.5 everywhere
    assert r["AP"] == pytest.approx(0.5)


def test_coco_ap_multi_category_and_area():
    big = box(0, 0, 100, 100)  # large
    small = box(200, 200, 210, 210)  # small
    gts = vc([big, small], cats=[1, 2])
    preds = vc([big, small], cats=[1, 1], scores=[0.9, 0.8])  # small predicted with wrong class
    r = coco_ap([preds], [gts])
    # cat 1: TP then FP -> AP 1 ; cat 2: no detection -> AP 0
    assert r["AP"] == pytest.approx(0.5)
    assert r["APl"] == pytest.approx(1.0) and r["APs"] == pytest.approx(0.0)
    r = coco_ap([preds], [gts], use_cats=False)
    assert r["AP"] == pytest.approx(1.0)


def test_coco_ap_empty_cases():
    gts = vc([box(0, 0, 10, 10)])
    r = coco_ap([vc([])], [gts])
    assert r["AP"] == 0.0 and r["AR100"] == 0.0 and r["APm"] == -1
    r = coco_ap([vc([box(0, 0, 10, 10)], scores=[0.5])], [vc([])])
    assert all(r[k] == -1 for k in AP_KEYS)
    r = coco_ap([], [])
    assert all(r[k] == -1 for k in AP_KEYS)
    # empty list for predictions with several GT images
    r = coco_ap([], [gts, gts])
    assert r["AP"] == 0.0


def test_polygon_iou_matrix_invalid_and_crowd():
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])  # self-intersecting
    ious = polygon_iou_matrix([bowtie, box(0, 0, 10, 10)], [box(0, 0, 10, 10)])
    assert ious[0, 0] == pytest.approx(0.5) and ious[1, 0] == pytest.approx(1.0)
    ious = polygon_iou_matrix([box(0, 0, 2, 2)], [box(0, 0, 10, 10)], iscrowd=[True])
    assert ious[0, 0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# C-IoU / PoLiS / MTA / junctions
# --------------------------------------------------------------------------- #
def test_ciou_vertex_penalty():
    gt = [box(0, 0, 10, 10)]
    pred = [Polygon([(0, 0), (5, 0), (10, 0), (10, 10), (0, 10)])]  # extra collinear vertex
    assert count_vertices(pred[0]) == 5
    r = ciou(pred, gt, 16, 16)
    assert r["iou"] == pytest.approx(1.0)
    assert r["ciou"] == pytest.approx(1 - 1 / 9, abs=1e-6)
    assert r["n_ratio"] == pytest.approx(5 / 4)
    assert n_ratio([pred, pred], [gt, gt]) == pytest.approx(5 / 4)
    # empty image: IoU and C-IoU are 1 by convention
    r = ciou([[], pred], [[], gt], height=16, width=16)
    assert r["iou"] == pytest.approx(1.0) and r["ciou"] == pytest.approx((1 + 8 / 9) / 2, abs=1e-6)


def test_polis_shift_and_missing():
    gt = [box(0, 0, 10, 10)]
    pred = [box(2, 0, 12, 10)]
    assert polis_distance(gt[0], pred[0]) == pytest.approx(0.8)
    assert polis(pred, gt) == pytest.approx(0.8)
    assert math.isnan(polis([], gt))
    assert math.isnan(polis([box(50, 50, 60, 60)], gt))  # no match
    # missing polygon does not change PoLiS of the matched ones
    assert polis([gt[0]], [gt[0], box(30, 30, 40, 40)]) == pytest.approx(0.0)


def test_mta_local_intersections_equal_full_union():
    # A prediction spanning two buildings needs both hits to pass 50% precision.
    gt = [box(x, 0, x + 10, 10) for x in range(0, 240, 12)]
    gt.append(Polygon(box(0, 30, 40, 70).exterior, [box(10, 40, 30, 60).exterior]))
    pred = [
        box(0, 0, 22, 10),
        affinity.rotate(gt[5], 13),
        box(15, 45, 25, 55),  # in a hole
        box(90, 9, 93, 15),  # low precision
        box(300, 0, 310, 10),  # no hits
    ]
    # Reference the previous image-wide precision filter before projecting contours.
    fixed = polygon._fix_polygons(gt, buffer=0.0001)
    union = polygon.shapely.unary_union(fixed)
    contours = np.array([polygon.LineString(r.coords) for p in fixed for r in (p.exterior, *p.interiors)])
    tree = polygon.STRtree(contours)
    expected = [
        polygon._contour_max_angle(dp, contours, tree, 2.0, 2.0)
        for dp in polygon._fix_polygons(pred)
        if dp.intersection(union).area / dp.area > 0.5
    ]
    assert len(expected) == 2 and max(expected) > 0
    assert polygon._mta_image(polygon._to_instances(pred), polygon._to_instances(gt)) == expected


def test_mta_rotation():
    gt = [box(20, 20, 60, 60)]
    assert max_tangent_angle_error(gt, gt) == pytest.approx(0.0, abs=0.1)
    for angle in (10.0, 20.0):
        rot = affinity.rotate(gt[0], angle, origin="center")
        assert max_tangent_angle_error([rot], gt) == pytest.approx(angle, abs=0.5)
    assert math.isnan(max_tangent_angle_error([], gt))
    assert math.isnan(max_tangent_angle_error([box(100, 100, 120, 120)], gt))  # precision 0


def test_junction_metrics():
    gt = vc([box(0, 0, 10, 10), box(30, 0, 40, 10)])
    j = junction_metrics(vc([box(0, 0, 10, 10)]), gt, thresholds=2.0)  # missing polygon
    assert j["junction_precision"] == 1.0 and j["junction_recall"] == 0.5
    j = junction_metrics(vc([*gt.geometries, box(80, 80, 90, 90)]), gt, thresholds=2.0)  # extra
    assert j["junction_precision"] == pytest.approx(8 / 12) and j["junction_recall"] == 1.0
    # greedy (nearest-only) vs optimal assignment
    g = np.array([[0.0, 0.0], [4.0, 0.0]])
    p = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert junction_metrics(p, g, 5.0)["junction_recall"] == 0.5
    assert junction_metrics(p, g, 5.0, method="hungarian")["junction_recall"] == 1.0
    # multiple images as list of arrays + empty cases
    j = junction_metrics([p, np.zeros((0, 2))], [g, g], 5.0)
    assert j["junction_recall"] == 0.25
    j = junction_metrics(np.zeros((0, 2)), np.zeros((0, 2)), 5.0)
    assert j["junction_f1"] == 1.0


# --------------------------------------------------------------------------- #
# Accumulator behaviour
# --------------------------------------------------------------------------- #
def test_polygon_metrics_shift_extra_missing_and_workers():
    polys = scene(seed=3)
    preds = [
        vc([affinity.translate(p, 1.5, 0) for p in polys], scores=[0.9] * len(polys)),  # shifted
        vc([*polys, box(100, 100, 120, 120)], scores=[0.9] * len(polys) + [0.1]),  # extra FP
        vc(polys[:3]),  # missing
    ]
    gts = [vc(polys), vc(polys), vc(polys)]
    serial = PolygonMetrics(metrics=("iou", "f1", "ap", "ap_bbox", "ciou", "polis", "mta", "junction", "biou"))
    for p, g in zip(preds, gts):
        serial.update(p, g, height=128, width=128)
    out = serial.compute()
    assert 0 < out["iou"] < 1 and 0 < out["AP"] < 1 and 0 < out["bbox_AP"] < 1
    assert out["AR100"] < 1  # missing polygons are never recalled
    assert out["polis"] > 0 and 0 < out["junction_recall"] < 1 and 0 < out["biou"] < 1
    assert 0 < out["ciou"] <= out["iou"]

    par = PolygonMetrics(metrics=serial.metrics, num_workers=2)
    par.update(preds, gts, height=[128] * 3, width=[128] * 3)  # batched update
    out2 = par.compute()
    assert out2.keys() == out.keys()
    for k in out:
        assert out2[k] == pytest.approx(out[k], nan_ok=True), k


def test_polygon_metrics_empty_inputs():
    m = PolygonMetrics()
    out = m.compute()  # nothing added
    assert out["AP"] == -1 and math.isnan(out["iou"])
    m.update(vc([]), vc([]), height=32, width=32)
    m.update(vc([]), vc([box(0, 0, 10, 10)]), height=32, width=32)
    m.update(vc([box(0, 0, 10, 10)]), vc([]), height=32, width=32)
    out = m.compute()
    assert out["AP"] == 0.0 and out["APm"] == -1
    assert out["iou"] == pytest.approx(1 / 3)
    assert math.isnan(out["polis"]) and math.isnan(out["mta"])
    assert out["junction_recall"] == 0.0 and out["junction_precision"] == 0.0


def test_conftest_scene_roundtrip(building_scene):
    """Rasterising the fixture polygons reproduces a perfect score against themselves."""
    _, mask, polys = building_scene
    polys = [p for p in polys if isinstance(p, Polygon)] if not isinstance(polys, VectorCollection) else polys
    r = coco_ap([polys], [polys])
    assert r["AP"] == pytest.approx(1.0)
    assert ciou(polys, polys, mask.shape[0], mask.shape[1])["ciou"] == pytest.approx(1.0)
