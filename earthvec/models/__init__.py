"""Model zoo: backbones, polygon and line vectorizers.

>>> import earthvec as ev
>>> model = ev.build_model("hisup", backbone="hrnet48")
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import torch

from earthvec.core.registry import MODELS

from . import backbones  # noqa: F401  (registers backbones)
from .base import BaseLineVectorizer, BasePolygonVectorizer, BaseVectorizer

for _pkg in ("polygon", "line"):
    try:
        importlib.import_module(f"{__name__}.{_pkg}")
    except ModuleNotFoundError as _e:
        if _e.name != f"{__name__}.{_pkg}":
            raise


def build_model(cfg: Any, checkpoint: Optional[str] = None, strict: bool = True, **kwargs: Any) -> BaseVectorizer:
    """Build a registered model from a name or config dict and optionally load weights.

    ``checkpoint`` may be an EarthVec checkpoint (``{"model": state_dict, ...}``) or a raw
    state dict.
    """
    model = MODELS.build(cfg, **kwargs)
    if checkpoint:
        load_checkpoint(model, checkpoint, strict=strict)
    return model


def load_checkpoint(model: torch.nn.Module, path: str, strict: bool = True) -> torch.nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for key in ("model", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    if hasattr(model, "load_legacy_state_dict") and not _matches(model, state):
        model.load_legacy_state_dict(state)
    else:
        model.load_state_dict(state, strict=strict)
    return model


def _matches(model: torch.nn.Module, state: dict) -> bool:
    keys = set(model.state_dict().keys())
    return len(keys & set(state.keys())) >= 0.5 * max(len(keys), 1)


def list_models() -> list:
    return MODELS.keys()


__all__ = [
    "BaseVectorizer",
    "BasePolygonVectorizer",
    "BaseLineVectorizer",
    "build_model",
    "load_checkpoint",
    "list_models",
    "MODELS",
]
