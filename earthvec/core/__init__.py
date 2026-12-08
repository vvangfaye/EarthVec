"""Core primitives: configuration, registries and geo/vector data structures."""

from .config import Config, apply_overrides, load_config, merge_dict, save_config
from .registry import (
    BACKBONES,
    DATASETS,
    ENCODERS,
    METRICS,
    MODELS,
    POSTPROCESSORS,
    TRANSFORMS,
    Registry,
)
from .structures import (
    GEO,
    PIXEL,
    BoundingBox,
    GeoMeta,
    GraphFeature,
    LineFeature,
    PolygonFeature,
    VectorCollection,
    VectorFeature,
    feature_from_geometry,
)

__all__ = [
    "Config",
    "load_config",
    "save_config",
    "merge_dict",
    "apply_overrides",
    "Registry",
    "BACKBONES",
    "MODELS",
    "DATASETS",
    "ENCODERS",
    "POSTPROCESSORS",
    "METRICS",
    "TRANSFORMS",
    "PIXEL",
    "GEO",
    "BoundingBox",
    "GeoMeta",
    "VectorFeature",
    "PolygonFeature",
    "LineFeature",
    "GraphFeature",
    "VectorCollection",
    "feature_from_geometry",
]
