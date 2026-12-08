"""EarthVec: a PyTorch-native foundation library for remote sensing image vectorization.

Quick start::

    import earthvec as ev

    model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup.pth")
    pipeline = ev.GeoInferencePipeline(model, tile_size=512, overlap=128)
    vectors = pipeline.predict_raster("city.tif")
    vectors.save("buildings.gpkg")
"""

from __future__ import annotations

__version__ = "0.2.0"

from .core import (
    BoundingBox,
    Config,
    GeoMeta,
    GraphFeature,
    LineFeature,
    PolygonFeature,
    VectorCollection,
    load_config,
)
from .geo import RasterReader, TileGrid, load_raster, load_vectors, save_vectors

_LAZY = {
    "build_model": ("earthvec.models", "build_model"),
    "list_models": ("earthvec.models", "list_models"),
    "load_checkpoint": ("earthvec.models", "load_checkpoint"),
    "build_backbone": ("earthvec.models.backbones", "build_backbone"),
    "GeoInferencePipeline": ("earthvec.engine.predictor", "GeoInferencePipeline"),
    "predict_raster": ("earthvec.engine.predictor", "predict_raster"),
    "Trainer": ("earthvec.engine.trainer", "Trainer"),
    "evaluate_vectors": ("earthvec.metrics.evaluator", "evaluate_vectors"),
    "MetricEvaluator": ("earthvec.metrics.evaluator", "MetricEvaluator"),
    "build_dataset": ("earthvec.datasets", "build_dataset"),
}


def __getattr__(name: str):  # PEP 562 lazy imports keep `import earthvec` light.
    if name in _LAZY:
        import importlib

        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module 'earthvec' has no attribute {name!r}")


__all__ = [
    "__version__",
    "BoundingBox",
    "Config",
    "GeoMeta",
    "GraphFeature",
    "LineFeature",
    "PolygonFeature",
    "VectorCollection",
    "load_config",
    "RasterReader",
    "TileGrid",
    "load_raster",
    "load_vectors",
    "save_vectors",
    *_LAZY.keys(),
]
