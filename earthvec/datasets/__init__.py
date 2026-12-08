"""Datasets, samplers, synchronised transforms and target encoders.

Build any registered dataset from a config::

    from earthvec.datasets import build_dataset
    ds = build_dataset({"type": "crowdai", "root": "data/crowdai", "split": "train"},
                       target_encoder="hisup")
"""

from __future__ import annotations

import importlib
from typing import Any

from earthvec.core.registry import DATASETS

from . import polygon  # noqa: E402,F401  (registers polygon datasets)
from .base import (
    GeoDataset,
    GeoRasterDataset,
    GeoSampleDataset,
    GeoVectorDataset,
    IntersectionDataset,
    TiledRasterVectorDataset,
    UnionDataset,
    VectorPatchDataset,
    collate_fn,
    list_images,
    mask_to_vectors,
    match_label,
)
from .encoders import MaskEncoder, NoEncoder, TargetEncoder, build_encoder
from .samplers import GridGeoSampler, RandomGeoSampler
from .transforms import (
    CenterCropPad,
    ColorJitter,
    Compose,
    RandomCrop,
    RandomFlip,
    RandomRotate,
    RandomRotate90,
    RandomScale,
    Resize,
    ToTensor,
    build_transforms,
    default_train_transforms,
)

try:
    importlib.import_module(f"{__name__}.line")
except ModuleNotFoundError as _e:
    if _e.name != f"{__name__}.line":
        raise


def build_dataset(cfg: Any, **kwargs: Any):
    """Build a dataset from ``{"type": name, ...}``; extra kwargs (e.g. ``target_encoder``) override."""
    return DATASETS.build(cfg, **kwargs)


__all__ = [
    "build_dataset",
    "collate_fn",
    "VectorPatchDataset",
    "TiledRasterVectorDataset",
    "mask_to_vectors",
    "GeoDataset",
    "GeoRasterDataset",
    "GeoVectorDataset",
    "IntersectionDataset",
    "UnionDataset",
    "GeoSampleDataset",
    "RandomGeoSampler",
    "GridGeoSampler",
    "TargetEncoder",
    "MaskEncoder",
    "NoEncoder",
    "build_encoder",
    "Compose",
    "RandomFlip",
    "RandomRotate90",
    "RandomRotate",
    "RandomScale",
    "RandomCrop",
    "CenterCropPad",
    "Resize",
    "ColorJitter",
    "ToTensor",
    "build_transforms",
    "default_train_transforms",
    "list_images",
    "match_label",
    "DATASETS",
]
