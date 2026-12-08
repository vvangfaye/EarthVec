"""Unified evaluation entry points for polygon and line vectorization.

* :func:`evaluate_vectors` – compare predicted and ground-truth collections (single image or
  ``{image_id: collection}`` mappings).
* :func:`evaluate_files` – the same from vector files (GeoJSON / Shapefile / GPKG / COCO).
* :func:`evaluate_model` / :func:`make_model_evaluator` – run a model on a validation loader
  and compute vector metrics (used by :class:`~earthvec.engine.Trainer`).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import torch

from earthvec.core.registry import METRICS
from earthvec.core.structures import GEO, GeoMeta, VectorCollection

DEFAULT_METRICS = {
    "polygon": ("iou", "f1", "ap", "ciou", "polis", "mta"),
    "line": None,  # LineMetrics defaults
}


def _metric_cls(task: str):
    import earthvec.metrics  # noqa: F401  (registers implementations)

    if task not in METRICS:
        raise KeyError(f"No metrics registered for task {task!r}; available: {METRICS.keys()}")
    return METRICS.get(task)


class MetricEvaluator:
    """Accumulate per-image results and compute task metrics.

    >>> ev = MetricEvaluator("polygon", metrics=["iou", "ap"])
    >>> ev.update(pred_vc, gt_vc)
    >>> ev.compute()
    """

    def __init__(self, task: str = "polygon", metrics: Optional[Sequence[str]] = None, **kwargs: Any) -> None:
        self.task = task
        self.metrics = list(metrics) if metrics else DEFAULT_METRICS.get(task)
        cls = _metric_cls(task)
        try:
            self.impl = cls(metrics=self.metrics, **kwargs) if self.metrics is not None else cls(**kwargs)
        except TypeError:
            self.impl = cls(**kwargs)
        self._n = 0

    def update(
        self,
        pred: VectorCollection,
        gt: VectorCollection,
        image_id: Any = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> None:
        if pred.coord_space == GEO and gt.coord_space != GEO and gt.meta is not None:
            pred = VectorCollection(pred.features, gt.meta, GEO).to_pixel(gt.meta)
        if gt.coord_space == GEO and pred.coord_space != GEO and pred.meta is not None:
            gt = VectorCollection(gt.features, pred.meta, GEO).to_pixel(pred.meta)
        meta = gt.meta or pred.meta
        if height is None and meta is not None and meta.height:
            height, width = meta.height, meta.width
        image_id = self._n if image_id is None else image_id
        self._n += 1
        if self.task == "polygon":
            self.impl.update(pred, gt, image_id=image_id, height=height, width=width)
        else:
            try:
                self.impl.update(pred, gt, image_id=image_id)
            except TypeError:
                self.impl.update(pred, gt)

    def compute(self) -> Dict[str, float]:
        if self.task == "polygon" and self.metrics is not None:
            return dict(self.impl.compute(self.metrics))
        try:
            return dict(self.impl.compute(self.metrics)) if self.metrics else dict(self.impl.compute())
        except TypeError:
            return dict(self.impl.compute())

    def reset(self) -> None:
        if hasattr(self.impl, "reset"):
            self.impl.reset()
        self._n = 0


def evaluate_vectors(
    pred: Union[VectorCollection, Mapping[Any, VectorCollection]],
    gt: Union[VectorCollection, Mapping[Any, VectorCollection]],
    task: str = "polygon",
    metrics: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> Dict[str, float]:
    """Evaluate one pair of collections or two ``{image_id: collection}`` mappings."""
    ev = MetricEvaluator(task, metrics, **kwargs)
    if isinstance(pred, VectorCollection) and isinstance(gt, VectorCollection):
        ev.update(pred, gt)
    else:
        pred_map = dict(pred) if not isinstance(pred, VectorCollection) else {0: pred}
        gt_map = dict(gt) if not isinstance(gt, VectorCollection) else {0: gt}
        for k in sorted(set(gt_map) | set(pred_map), key=str):
            g = gt_map.get(k, VectorCollection([], getattr(pred_map.get(k), "meta", None)))
            p = pred_map.get(k, VectorCollection([], g.meta))
            ev.update(p, g, image_id=k)
    return ev.compute()


def _load_any(path: str, meta: Optional[GeoMeta]) -> Dict[Any, VectorCollection]:
    from earthvec.geo.vector_io import load_coco, load_vectors

    low = path.lower()
    if low.endswith(".json"):
        import json

        with open(path, "r", encoding="utf-8") as f:
            head = json.load(f)
        if isinstance(head, dict) and "annotations" in head:
            per, images = load_coco(path)
            return per
        if isinstance(head, list) and head and "segmentation" in head[0]:
            # bare COCO result list
            by: Dict[Any, List[dict]] = {}
            for a in head:
                by.setdefault(a["image_id"], []).append(a)
            return {k: VectorCollection.from_coco_annotations(v) for k, v in by.items()}
    vc = load_vectors(path, meta=meta, to_pixel=meta is not None and meta.transform is not None)
    return {0: vc}


def evaluate_files(
    pred_path: str,
    gt_path: str,
    task: str = "polygon",
    metrics: Optional[Sequence[str]] = None,
    raster: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, float]:
    """Evaluate prediction / ground-truth files.

    Geo-referenced vectors are converted into the pixel grid of ``raster`` when given (needed
    for pixel-based metrics such as IoU / C-IoU and for meaningful pixel tolerances).
    """
    meta = None
    if raster:
        from earthvec.geo.raster import RasterReader

        with RasterReader(raster) as r:
            meta = r.meta
    pred = _load_any(pred_path, meta)
    gt = _load_any(gt_path, meta)
    if set(pred) == {0} and set(gt) == {0}:
        return evaluate_vectors(pred[0], gt[0], task, metrics, **kwargs)
    return evaluate_vectors(pred, gt, task, metrics, **kwargs)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: Iterable[Dict[str, Any]],
    device: Union[str, torch.device] = "cpu",
    task: Optional[str] = None,
    metrics: Optional[Sequence[str]] = None,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run ``model`` on a loader of EarthVec batches and compute vector metrics vs ``batch['vectors']``."""
    task = task or getattr(model, "task_type", "polygon")
    ev = MetricEvaluator(task, metrics)
    was_training = model.training
    model.eval()
    idx = 0
    try:
        for b, batch in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            image = batch["image"].to(device)
            outputs = model.forward_raw(image)
            preds = model.postprocess(outputs, {"image": image, "meta": batch.get("meta")})
            for p, g in zip(preds, batch["vectors"]):
                h, w = image.shape[-2], image.shape[-1]
                ev.update(VectorCollection(p.features, g.meta, "pixel"), g, image_id=idx, height=h, width=w)
                idx += 1
    finally:
        model.train(was_training)
    return ev.compute()


def make_model_evaluator(task: str, metrics: Optional[Sequence[str]] = None, max_batches: Optional[int] = None) -> Callable:
    """Return ``fn(model, loader, device) -> dict`` for :class:`~earthvec.engine.Trainer`."""

    def _fn(model, loader, device):
        return evaluate_model(model, loader, device, task=task, metrics=metrics, max_batches=max_batches)

    return _fn


__all__ = ["MetricEvaluator", "evaluate_vectors", "evaluate_files", "evaluate_model", "make_model_evaluator"]
