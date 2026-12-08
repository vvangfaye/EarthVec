"""Backbone contract.

Every backbone is an ``nn.Module`` returning a list of feature maps (fine -> coarse) and
exposing ``out_channels`` and ``strides`` lists of the same length.
"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor, nn


class Backbone(nn.Module):
    out_channels: List[int]
    strides: List[int]

    def forward(self, x: Tensor) -> List[Tensor]:  # pragma: no cover - abstract
        raise NotImplementedError


def load_backbone_weights(module: nn.Module, path: str, prefix: str = "", strict: bool = False) -> None:
    """Load a checkpoint (optionally a sub-dict under ``prefix``) into ``module``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "net"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if prefix:
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    module.load_state_dict(state, strict=strict)
