"""Geometry post-processing: polygonization, line/graph extraction and tile stitching."""

from .polygonize import (
    MaskPolygonizer,
    dominant_orientation,
    instance_polygons_from_mask,
    make_valid_polygons,
    mask_to_polygons,
    rasterize_boundaries,
    rasterize_polygons,
    regularize_polygon,
    remove_collinear,
    simplify_polygon,
)
from .stitching import LineStitcher, PolygonStitcher, build_stitcher

try:
    from .line_extract import (
        CenterlineExtractor,
        bridge_gaps,
        graph_to_polylines,
        merge_degree2,
        prune_spurs,
        simplify_graph,
        skeleton_to_graph,
        snap_endpoints,
    )
except ImportError:  # pragma: no cover
    pass

__all__ = [
    "MaskPolygonizer",
    "dominant_orientation",
    "instance_polygons_from_mask",
    "make_valid_polygons",
    "mask_to_polygons",
    "rasterize_boundaries",
    "rasterize_polygons",
    "regularize_polygon",
    "remove_collinear",
    "simplify_polygon",
    "PolygonStitcher",
    "LineStitcher",
    "build_stitcher",
    "CenterlineExtractor",
    "bridge_gaps",
    "graph_to_polylines",
    "merge_degree2",
    "prune_spurs",
    "simplify_graph",
    "skeleton_to_graph",
    "snap_endpoints",
]
