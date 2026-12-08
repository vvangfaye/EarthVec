"""Evaluation metrics for polygon and line / graph vectorization.

* :mod:`earthvec.metrics.polygon` – pixel IoU/F1, COCO AP/AR, C-IoU, N-ratio, PoLiS, MTA,
  junction P/R/F1 (registered as ``METRICS["polygon"]``).
* :mod:`earthvec.metrics.line` – buffer P/R/F1, TOPO, APLS, Chamfer / Hausdorff
  (registered as ``METRICS["line"]``).
* :mod:`earthvec.metrics.evaluator` – unified :class:`MetricEvaluator` and helpers.
"""

from . import polygon  # noqa: F401
from .polygon import (
    ConfusionMatrix,
    PolygonMetrics,
    ciou,
    coco_ap,
    junction_metrics,
    mask_metrics,
    max_tangent_angle_error,
    n_ratio,
    pixel_metrics,
    polis,
)

try:
    from . import line  # noqa: F401
    from .line import (
        LineMetrics,
        apls,
        buffer_f1,
        chamfer_distance,
        hausdorff_distance,
        topo_metric,
    )
except ModuleNotFoundError as _e:  # pragma: no cover
    if _e.name != f"{__name__}.line":
        raise

from .evaluator import MetricEvaluator, evaluate_files, evaluate_model, evaluate_vectors, make_model_evaluator  # noqa: E402

__all__ = [
    "PolygonMetrics",
    "LineMetrics",
    "ConfusionMatrix",
    "pixel_metrics",
    "mask_metrics",
    "coco_ap",
    "ciou",
    "n_ratio",
    "polis",
    "max_tangent_angle_error",
    "junction_metrics",
    "buffer_f1",
    "topo_metric",
    "apls",
    "chamfer_distance",
    "hausdorff_distance",
    "MetricEvaluator",
    "evaluate_vectors",
    "evaluate_files",
    "evaluate_model",
    "make_model_evaluator",
]
