"""Polygon vectorization methods and automatic model registration."""

import importlib as _importlib

for _m in ("seg_baseline", "holitracer", "hisup", "ffl", "polyworld", "polybuilding"):
    try:
        _importlib.import_module(f"{__name__}.{_m}")
    except ModuleNotFoundError as _e:
        if _e.name != f"{__name__}.{_m}":
            raise
