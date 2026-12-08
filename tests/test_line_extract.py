"""Unit tests for skeleton extraction, graph clean-up, gap bridging, and CenterlineExtractor."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString

from earthvec.core.registry import POSTPROCESSORS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.postprocess.line_extract import (
    CenterlineExtractor,
    bridge_gaps,
    connected_components,
    densify_graph,
    direction_consistency,
    graph_length,
    graph_to_collection,
    graph_to_polylines,
    merge_degree2,
    node_degrees,
    prune_spurs,
    remove_small_components,
    simplify_graph,
    skeleton_to_graph,
    snap_endpoints,
    snap_nodes_to_heatmap,
    vectors_to_graph,
)


def _degree_counts(nodes: np.ndarray, edges: np.ndarray) -> dict[int, int]:
    deg = node_degrees(len(nodes), edges)
    return {int(k): int((deg == k).sum()) for k in np.unique(deg)}


# --------------------------------------------------------------------------- #
# skeleton_to_graph
# --------------------------------------------------------------------------- #
def test_skeleton_to_graph_cross_junction():
    sk = np.zeros((25, 25), dtype=bool)
    sk[12, 2:23] = True
    sk[2:23, 12] = True
    nodes, edges = skeleton_to_graph(sk)
    counts = _degree_counts(nodes, edges)
    assert counts.get(4, 0) == 1
    assert counts.get(1, 0) == 4
    assert set(counts).issubset({1, 2, 4})
    junc = nodes[node_degrees(len(nodes), edges) == 4][0]
    np.testing.assert_allclose(junc, [12.5, 12.5], atol=0.5)


def test_skeleton_to_graph_t_junction():
    sk = np.zeros((25, 25), dtype=bool)
    sk[10, 2:23] = True
    sk[10:23, 12] = True
    nodes, edges = skeleton_to_graph(sk)
    counts = _degree_counts(nodes, edges)
    assert counts.get(3, 0) == 1
    assert counts.get(1, 0) == 3
    assert set(counts).issubset({1, 2, 3})
    junc = nodes[node_degrees(len(nodes), edges) == 3][0]
    np.testing.assert_allclose(junc, [12.5, 10.5], atol=1.0)


def test_skeleton_to_graph_l_corner_and_cycle():
    # 4-connected L-corner must not produce a spurious degree-3 junction or spur.
    sk_l = np.zeros((21, 21), dtype=bool)
    sk_l[2:11, 10] = True
    sk_l[10, 10:19] = True
    n_l, e_l = skeleton_to_graph(sk_l)
    counts_l = _degree_counts(n_l, e_l)
    assert counts_l.get(1, 0) == 2
    assert all(k <= 2 for k in counts_l)

    # 4-connected square ring must produce a pure degree-2 cycle.
    sk_sq = np.zeros((21, 21), dtype=bool)
    sk_sq[5, 5:16] = True
    sk_sq[15, 5:16] = True
    sk_sq[5:16, 5] = True
    sk_sq[5:16, 15] = True
    n_sq, e_sq = skeleton_to_graph(sk_sq)
    counts_sq = _degree_counts(n_sq, e_sq)
    assert list(counts_sq.keys()) == [2]
    assert len(e_sq) == len(n_sq)


# --------------------------------------------------------------------------- #
# graph_to_polylines
# --------------------------------------------------------------------------- #
def test_graph_to_polylines_branches_and_cycles():
    # T-junction (3 branches) + separate 4-node cycle
    nodes = np.array(
        [
            [0.0, 10.0],
            [5.0, 10.0],
            [10.0, 10.0],  # degree-3 junction
            [15.0, 10.0],
            [20.0, 10.0],
            [10.0, 15.0],
            [10.0, 20.0],
            # cycle
            [30.0, 0.0],
            [40.0, 0.0],
            [40.0, 10.0],
            [30.0, 10.0],
        ]
    )
    edges = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [2, 5],
            [5, 6],
            [7, 8],
            [8, 9],
            [9, 10],
            [10, 7],
        ]
    )
    polylines = graph_to_polylines(nodes, edges)
    assert len(polylines) == 4
    closed = [p for p in polylines if np.allclose(p[0], p[-1])]
    open_pl = [p for p in polylines if not np.allclose(p[0], p[-1])]
    assert len(closed) == 1 and len(closed[0]) == 5
    assert len(open_pl) == 3
    total_len = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in polylines)
    assert total_len == pytest.approx(graph_length(nodes, edges), rel=1e-6)


# --------------------------------------------------------------------------- #
# prune_spurs, remove_small_components, merge_degree2, snap_endpoints
# --------------------------------------------------------------------------- #
def test_prune_spurs_removes_short_and_keeps_main():
    # Horizontal main road (length 40) with a short spur (length 4) and a long branch (length 20)
    nodes = np.array(
        [
            [0.0, 20.0],
            [20.0, 20.0],  # junction
            [40.0, 20.0],
            [20.0, 16.0],  # short spur (len 4)
            [20.0, 40.0],  # long branch (len 20)
        ]
    )
    edges = np.array([[0, 1], [1, 2], [1, 3], [1, 4]])
    n2, e2 = prune_spurs(nodes, edges, min_length=8.0)
    counts = _degree_counts(n2, e2)
    assert counts == {1: 3, 3: 1}
    assert graph_length(n2, e2) == pytest.approx(60.0)
    # Short spur tip (20, 16) is gone; long branch tip (20, 40) remains
    assert not any(np.allclose(p, [20.0, 16.0]) for p in n2)
    assert any(np.allclose(p, [20.0, 40.0]) for p in n2)


def test_remove_small_components_and_snap_endpoints():
    # Main road (len 30) + small floating speck (len 3) + two close endpoints (1.2 px apart)
    nodes = np.array(
        [
            [0.0, 10.0],
            [15.0, 10.0],
            [16.2, 10.0],
            [30.0, 10.0],
            [50.0, 50.0],
            [53.0, 50.0],
        ]
    )
    edges = np.array([[0, 1], [2, 3], [4, 5]])
    n1, e1 = remove_small_components(nodes, edges, min_length=5.0)
    n_comp, _ = connected_components(len(n1), e1)
    assert n_comp == 2  # tiny component dropped; two halves of main road remain

    n2, e2 = snap_endpoints(n1, e1, tolerance=2.0)
    n_comp2, _ = connected_components(len(n2), e2)
    assert n_comp2 == 1
    assert _degree_counts(n2, e2) == {1: 2, 2: 1}


# --------------------------------------------------------------------------- #
# bridge_gaps
# --------------------------------------------------------------------------- #
def test_bridge_gaps_reconnects_and_respects_direction_field():
    # Two collinear horizontal segments separated by a 10 px gap: [5..25] and [35..55] at y=30.5
    nodes = np.array(
        [
            [5.0, 30.5],
            [15.0, 30.5],
            [25.0, 30.5],
            [35.0, 30.5],
            [45.0, 30.5],
            [55.0, 30.5],
        ]
    )
    edges = np.array([[0, 1], [1, 2], [3, 4], [4, 5]])

    # Without direction field -> bridged into 1 component
    nb, eb = bridge_gaps(nodes, edges, direction_field=None, max_gap=15.0, max_angle_deg=25.0)
    assert connected_components(len(nb), eb)[0] == 1

    # Aligned horizontal direction field: theta = 0 -> (cos 2theta, sin 2theta) = (1, 0)
    df_aligned = np.zeros((2, 64, 64), dtype=np.float32)
    df_aligned[0] = 1.0
    assert direction_consistency(df_aligned, nodes[2], nodes[3]) == pytest.approx(1.0)
    na, ea = bridge_gaps(nodes, edges, direction_field=df_aligned, max_gap=15.0, max_angle_deg=25.0)
    assert connected_components(len(na), ea)[0] == 1

    # Perpendicular vertical direction field: theta = pi/2 -> (cos 2theta, sin 2theta) = (-1, 0)
    df_perp = np.zeros((2, 64, 64), dtype=np.float32)
    df_perp[0] = -1.0
    assert direction_consistency(df_perp, nodes[2], nodes[3]) == pytest.approx(-1.0)
    np_, ep_ = bridge_gaps(nodes, edges, direction_field=df_perp, max_gap=15.0, max_angle_deg=25.0)
    assert connected_components(len(np_), ep_)[0] == 2


def test_bridge_gaps_t_junction_edge_split():
    # Vertical road x=30, y=5..55 and horizontal road approaching from x=5..22 at y=30
    nodes = np.array(
        [
            [30.0, 5.0],
            [30.0, 55.0],
            [5.0, 30.0],
            [22.0, 30.0],
        ]
    )
    edges = np.array([[0, 1], [2, 3]])
    nb, eb = bridge_gaps(nodes, edges, max_gap=12.0, max_angle_deg=20.0, connect_to_edges=True)
    assert connected_components(len(nb), eb)[0] == 1
    assert _degree_counts(nb, eb) == {1: 3, 2: 1, 3: 1}


# --------------------------------------------------------------------------- #
# simplify_graph & merge_degree2 & densify_graph
# --------------------------------------------------------------------------- #
def test_simplify_graph_preserves_junctions_and_endpoints():
    # T-junction with dense intermediate degree-2 vertices on each arm
    arm_l = np.column_stack([np.linspace(0.0, 20.0, 11), np.full(11, 20.0) + np.sin(np.linspace(0, np.pi, 11)) * 0.2])
    arm_r = np.column_stack([np.linspace(20.0, 40.0, 11)[1:], np.full(10, 20.0)])
    arm_d = np.column_stack([np.full(10, 20.0), np.linspace(20.0, 40.0, 11)[1:]])
    # Exact junction at (20, 20)
    arm_l[-1] = [20.0, 20.0]
    nodes = np.vstack([arm_l, arm_r, arm_d])
    e_l = np.column_stack([np.arange(0, 10), np.arange(1, 11)])
    e_r = np.column_stack([[10, *range(11, 20)], range(11, 21)])
    e_d = np.column_stack([[10, *range(21, 30)], range(21, 31)])
    edges = np.vstack([e_l, e_r, e_d])

    ns, es = simplify_graph(nodes, edges, tolerance=0.5)
    assert len(ns) < len(nodes)
    assert _degree_counts(ns, es) == {1: 3, 3: 1}
    # Junction and all 3 endpoints did not move
    expected_key_pts = np.array([[0.0, 20.0], [20.0, 20.0], [40.0, 20.0], [20.0, 40.0]])
    for pt in expected_key_pts:
        assert np.min(np.linalg.norm(ns - pt, axis=1)) == pytest.approx(0.0, abs=1e-9)

    nm, em = merge_degree2(nodes, edges)
    assert len(nm) == 4 and len(em) == 3

    nd, ed = densify_graph(nm, em, spacing=5.0)
    assert len(nd) > len(nm)
    assert graph_length(nd, ed) == pytest.approx(graph_length(nm, em), rel=1e-6)


def test_snap_nodes_to_heatmap_and_vectors_to_graph():
    nodes = np.array([[5.0, 10.0], [10.2, 10.2], [20.0, 10.0], [10.2, 20.0]])
    edges = np.array([[0, 1], [1, 2], [1, 3]])
    hm = np.zeros((32, 32), dtype=np.float32)
    hm[11, 12] = 0.95  # peak at pixel centre (12.5, 11.5)
    snapped = snap_nodes_to_heatmap(nodes, edges, hm, radius=3, threshold=0.5)
    np.testing.assert_allclose(snapped[1], [12.5, 11.5])
    np.testing.assert_allclose(snapped[0], nodes[0])  # degree-1 untouched

    # Un-noded T-junction in LineFeatures connected via endpoint_tol
    vc = VectorCollection(
        [
            LineFeature(LineString([(0.0, 10.0), (20.0, 10.0)])),
            LineFeature(LineString([(10.0, 10.0), (10.0, 20.0)])),
        ]
    )
    gn, ge = vectors_to_graph(vc, endpoint_tol=0.1)
    assert _degree_counts(gn, ge) == {1: 3, 3: 1}


# --------------------------------------------------------------------------- #
# CenterlineExtractor end-to-end
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("as_lines", [False, True])
def test_centerline_extractor_end_to_end(as_lines):
    prob = np.zeros((64, 64), dtype=np.float32)
    # Cross road with width 3 px
    prob[30:33, 6:58] = 0.9
    prob[6:58, 30:33] = 0.9
    # Add a small 4 px gap on the right arm and provide aligned direction field
    prob[30:33, 42:46] = 0.1
    direction = np.zeros((2, 64, 64), dtype=np.float32)
    direction[0, 28:35, :] = 1.0  # horizontal (cos 0 = 1)
    direction[0, :, 28:35] = -1.0  # vertical (cos pi = -1)
    junction = np.zeros((64, 64), dtype=np.float32)
    junction[31, 31] = 1.0

    extractor = POSTPROCESSORS.build(
        {
            "type": "centerline_extractor",
            "threshold": 0.5,
            "min_area": 8,
            "prune_length": 5.0,
            "bridge_max_gap": 12.0,
            "simplify_tolerance": 1.0,
            "as_lines": as_lines,
        }
    )
    assert isinstance(extractor, CenterlineExtractor)
    meta = GeoMeta(height=64, width=64)
    vc = extractor(prob, direction=direction, junction=junction, meta=meta)
    assert isinstance(vc, VectorCollection)
    assert len(vc) >= 1
    if not as_lines:
        assert len(vc) == 1
        gf = vc[0]
        assert isinstance(gf, GraphFeature)
        assert len(gf.nodes) >= 5 and len(gf.edges) >= 4
        assert gf.edge_scores is not None and len(gf.edge_scores) == len(gf.edges)
        assert gf.geometry.is_valid and gf.geometry.length > 80.0
    else:
        assert all(isinstance(f, LineFeature) for f in vc)
        assert all(f.geometry.is_valid and f.geometry.length > 0 for f in vc)
        assert sum(f.geometry.length for f in vc) > 80.0

    # Empty probability map yields empty collection cleanly
    empty_vc = extractor(np.zeros((64, 64), dtype=np.float32), meta=meta)
    assert len(empty_vc) == 0


def test_graph_to_collection_unsorted_edge_scores():
    nodes = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [10.0, 10.0]])
    # Intentionally unsorted edges with distinct scores
    edges = np.array([[1, 3], [2, 1], [1, 0]])
    scores = np.array([0.9, 0.5, 0.2])
    vc = graph_to_collection(nodes, edges, edge_scores=scores, as_lines=True)
    assert len(vc) == 3
    by_mid = {tuple(np.round(np.asarray(f.geometry.coords).mean(axis=0), 1)): f.score for f in vc}
    assert by_mid[(10.0, 5.0)] == pytest.approx(0.9)
    assert by_mid[(15.0, 0.0)] == pytest.approx(0.5)
    assert by_mid[(5.0, 0.0)] == pytest.approx(0.2)
