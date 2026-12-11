import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union

from earthvec.core.structures import LineFeature, VectorCollection
from earthvec.geo.tiling import TileGrid
from earthvec.postprocess.stitching import LineStitcher


def test_finite_seams_and_four_tile_corner_match_union_distance():
    seams = [LineString(endpoints) for endpoints in [
        [(4, 0), (4, 4)], [(4, 4), (4, 7)], [(0, 4), (4, 4)], [(4, 4), (9, 4)],
        [(4, 4), (9, 4)], [(4, 12), (4, 16)], [(12, 4), (16, 4)]]]
    union = unary_union(seams)
    radius = 0.500001
    probes = [(4, 4), (4.2, 4.2), (8, 4 + radius), (8, 4 + radius + 1e-7),
              (4.3, 7.4), (4.36, 7.36), (4, 9), (11.6, 4.1), (0, 4)]
    # Give every probe a nearby partner. Only pairs whose two endpoints are
    # eligible may move. Other line ends are remote from every seam.
    stitcher = LineStitcher(snap_distance=0.02)
    for x, y in probes:
        pair = [(x, y), (x + 0.01, y)]
        lines = [LineString([p, (30 + i, 30)]) for i, p in enumerate(pair)]
        expected = pair
        if all(union.distance(shapely.Point(p)) <= radius for p in pair):
            expected = [np.mean(pair, axis=0)] * 2
        actual = stitcher._snap(lines, shapely.STRtree(seams))
        np.testing.assert_array_equal([line.coords[0] for line in actual], expected)


def test_large_grid_preserves_each_rows_continuous_road():
    n, side = 32, 16
    preds = []
    for tile in TileGrid(n * side, n * side, side, 0):
        y = tile.row_off + 8 + (tile.col % 2) * 0.25
        road = LineFeature(LineString([(tile.col_off, y), (tile.col_off + side, y)]))
        preds.append((tile, VectorCollection([road])))
    graph, = LineStitcher()(preds, n * side, n * side)
    assert len(graph.nodes) == n * (n + 1)
    assert len(graph.edges) == n * n
    for u, v in graph.edges:
        left, right = sorted([graph.nodes[u], graph.nodes[v]], key=lambda p: p[0])
        assert right[0] - left[0] == side
        assert int(left[1] // side) == int(right[1] // side)
