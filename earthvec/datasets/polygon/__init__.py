"""Polygon datasets, benchmark adapters and large scenes."""

import importlib as _importlib

from .benchmarks import (
    AIRSDataset,
    LoveDADataset,
    MassachusettsBuildingsDataset,
    OpenBuildingsDataset,
    WHUBuildingTilesDataset,
    XView2Dataset,
)
from .coco import COCOPolygonDataset, CrowdAIDataset
from .large_scene import (
    GLHWaterDataset,
    InriaDataset,
    LargeSceneDataset,
    SpaceNetBuildingDataset,
    VHRRoadDataset,
    WHUBuildingDataset,
    make_label_fn,
)

try:  # HoliTracer H5 cache reader (optional, needs h5py)
    _importlib.import_module(f"{__name__}.holitracer_h5")
except ModuleNotFoundError as _e:
    if _e.name not in (f"{__name__}.holitracer_h5", "h5py"):
        raise

__all__ = [
    "WHUBuildingTilesDataset",
    "MassachusettsBuildingsDataset",
    "XView2Dataset",
    "AIRSDataset",
    "LoveDADataset",
    "OpenBuildingsDataset",
    "COCOPolygonDataset",
    "CrowdAIDataset",
    "LargeSceneDataset",
    "WHUBuildingDataset",
    "GLHWaterDataset",
    "VHRRoadDataset",
    "InriaDataset",
    "SpaceNetBuildingDataset",
    "make_label_fn",
]
