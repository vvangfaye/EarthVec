"""Backbone zoo. Use :func:`build_backbone` with a name or config dict."""

from __future__ import annotations

import importlib
from typing import Any

from earthvec.core.registry import BACKBONES

from .base import Backbone, load_backbone_weights

for _mod in ("resnet", "timm_wrapper", "swin", "hrnet", "unet", "r2unet", "dla", "sam_vit"):
    try:
        importlib.import_module(f"{__name__}.{_mod}")
    except ModuleNotFoundError as _e:  # module not implemented yet / optional dependency
        if _e.name != f"{__name__}.{_mod}":
            raise


def build_backbone(cfg: Any, **kwargs: Any) -> Backbone:
    """``build_backbone("resnet50", pretrained=True)`` or ``build_backbone({"type": "hrnet48"})``."""
    return BACKBONES.build(cfg, **kwargs)


__all__ = ["Backbone", "build_backbone", "load_backbone_weights", "BACKBONES"]
