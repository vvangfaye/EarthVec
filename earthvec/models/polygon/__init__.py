"""Polygon vectorization methods (segmentation baseline, HoliTracer, HiSup, FFL)."""

import importlib as _importlib

for _m in ("seg_baseline", "holitracer", "hisup", "ffl"):
    try:
        _importlib.import_module(f"{__name__}.{_m}")
    except ModuleNotFoundError as _e:
        if _e.name != f"{__name__}.{_m}":
            raise
