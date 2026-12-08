"""HoliTracer: holistic-to-local polygon vectorization (stage-1 context UPerNet + stage-2 VLRAs tracer).

Importing this package registers:

* Models (``MODELS``): ``holitracer_seg``, ``holitracer_tracer``, ``holitracer``.
* Encoders (``ENCODERS``): ``holitracer_seg``, ``holitracer_tracer``, ``holitracer``.
* Backbones (``BACKBONES``): ``resnet50_dilated``, ``resnet101_dilated``, ``resnet152_dilated``.
"""

from .context_seg import (
    ContextUPerNet,
    DilatedResNetBackbone,
    GlobalContextModule,
    build_seg_backbone,
)
from .contour_tracer import (
    PolygonSequenceTracer,
    PositionalEncoding,
    VLRCls,
    VLROffset,
    canonical_points,
    polygon_angles,
    sample_point_features,
)
from .losses import SegmentationLoss, TracerLoss, dice_loss
from .model import (
    HoliTracerEncoder,
    HoliTracerSeg,
    HoliTracerSegEncoder,
    HoliTracerTracer,
    HoliTracerTracerEncoder,
    HoliTracerVectorizer,
    convert_legacy_seg_state_dict,
    convert_legacy_tracer_state_dict,
    crop_and_resize,
    load_legacy_holitracer_checkpoint,
    to_legacy_seg_state_dict,
    to_legacy_tracer_state_dict,
)
from .polygonize import (
    LEGACY_OFFSET,
    group_points,
    interpolate_polygon_by_distance,
    interpolate_ring,
    make_training_windows,
    mask_contour_reconstruction,
    match_polygon_points,
    match_polygons,
    perturb_polygon_mask,
    polygon_iou,
    polygon_rings,
    prepare_tracing_rings,
    restore_group_points,
    ring_angles,
    window_crop_box,
)

__all__ = [
    # Models
    "HoliTracerSeg",
    "HoliTracerTracer",
    "HoliTracerVectorizer",
    # Target encoders
    "HoliTracerSegEncoder",
    "HoliTracerTracerEncoder",
    "HoliTracerEncoder",
    # Stage-1 & Stage-2 building blocks
    "ContextUPerNet",
    "GlobalContextModule",
    "DilatedResNetBackbone",
    "build_seg_backbone",
    "PolygonSequenceTracer",
    "PositionalEncoding",
    "VLROffset",
    "VLRCls",
    "sample_point_features",
    "canonical_points",
    "polygon_angles",
    # Losses
    "SegmentationLoss",
    "TracerLoss",
    "dice_loss",
    # Geometry / polygonization utilities
    "LEGACY_OFFSET",
    "mask_contour_reconstruction",
    "interpolate_ring",
    "interpolate_polygon_by_distance",
    "polygon_rings",
    "prepare_tracing_rings",
    "group_points",
    "restore_group_points",
    "ring_angles",
    "window_crop_box",
    "polygon_iou",
    "match_polygons",
    "match_polygon_points",
    "make_training_windows",
    "perturb_polygon_mask",
    # Helpers & legacy checkpoint loading
    "crop_and_resize",
    "load_legacy_holitracer_checkpoint",
    "convert_legacy_seg_state_dict",
    "convert_legacy_tracer_state_dict",
    "to_legacy_seg_state_dict",
    "to_legacy_tracer_state_dict",
]
