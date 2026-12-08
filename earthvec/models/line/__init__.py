"""Line / graph vectorization methods (CenterlineVec, GraphVec)."""

import importlib as _importlib

for _m in ("centerline_vec", "graph_vec"):
    try:
        _importlib.import_module(f"{__name__}.{_m}")
    except ModuleNotFoundError as _e:
        if _e.name != f"{__name__}.{_m}":
            raise
