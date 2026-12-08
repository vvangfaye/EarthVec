"""Base classes defining the contract every EarthVec vectorization model follows.

Data contract
-------------
A *batch* is a ``dict`` produced by :func:`earthvec.datasets.collate_fn`:

* ``"image"`` – ``FloatTensor[B, C, H, W]`` normalised image. Multi-scale context models
  (``requires_multiscale_context = True``) receive ``FloatTensor[B, S, C, H, W]`` where ``S``
  indexes the scale factors (all resized to the tile size, scale ``0`` = finest).
* ``"meta"`` – ``list[GeoMeta]`` (optional).
* ``"vectors"`` – ``list[VectorCollection]`` ground truth in pixel coordinates (optional).
* any target tensors produced by the model's target encoder (``"mask"``, ``"afm"`` ...).

Model contract
--------------
* :meth:`forward_raw` – pure tensor computation ``image -> dict[str, Tensor]`` (ONNX friendly).
* :meth:`compute_loss` – ``(outputs, batch) -> dict`` that must contain the scalar ``"loss"``.
* :meth:`postprocess` – ``(outputs, batch) -> list[VectorCollection]`` in *pixel* coordinates
  of the network input.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor, nn

from earthvec.core.structures import GeoMeta, VectorCollection


class BaseVectorizer(nn.Module, ABC):
    """Abstract base class for every vectorization model."""

    #: ``"polygon"`` or ``"line"``
    task_type: str = "polygon"
    #: Name of the target encoder (in :data:`earthvec.core.registry.ENCODERS`) used for training.
    default_encoder: str = "mask"
    #: Whether the model consumes multi-scale context stacks ``[B, S, C, H, W]``.
    requires_multiscale_context: bool = False
    #: Scale factors used when ``requires_multiscale_context`` is True.
    multiscale_factors: Sequence[int] = (1,)
    #: Number of input channels.
    in_channels: int = 3

    # ------------------------------------------------------------------ #
    def forward(self, batch: Any) -> Dict[str, Tensor]:
        """Accept either a batch dict or a raw image tensor."""
        image = batch["image"] if isinstance(batch, dict) else batch
        return self.forward_raw(image)

    @abstractmethod
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        """Run the network on a normalised image tensor."""

    @abstractmethod
    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Return a dict of losses containing the total scalar under ``"loss"``."""

    @abstractmethod
    def postprocess(
        self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None
    ) -> List[VectorCollection]:
        """Decode raw outputs into one pixel-space :class:`VectorCollection` per image."""

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, image: Tensor, metas: Optional[List[GeoMeta]] = None) -> List[VectorCollection]:
        """Convenience: ``forward_raw`` + ``postprocess`` in eval mode."""
        was_training = self.training
        self.eval()
        try:
            outputs = self.forward_raw(image)
            batch: Dict[str, Any] = {"image": image}
            if metas is not None:
                batch["meta"] = metas
            return self.postprocess(outputs, batch)
        finally:
            self.train(was_training)

    def onnx_output_names(self) -> List[str]:
        """Names of ``forward_raw`` outputs in a stable order (used for ONNX export)."""
        dummy = torch.zeros(self.example_input_shape(1, 64))
        self.eval()
        with torch.no_grad():
            return list(self.forward_raw(dummy).keys())

    def example_input_shape(self, batch_size: int = 1, size: int = 512) -> tuple:
        if self.requires_multiscale_context:
            return (batch_size, len(self.multiscale_factors), self.in_channels, size, size)
        return (batch_size, self.in_channels, size, size)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


class BasePolygonVectorizer(BaseVectorizer):
    task_type = "polygon"


class BaseLineVectorizer(BaseVectorizer):
    task_type = "line"


def batch_metas(batch: Optional[Dict[str, Any]], n: int, height: int, width: int) -> List[GeoMeta]:
    """Return per-image metas from a batch, creating plain ones when missing."""
    metas = None if batch is None else batch.get("meta")
    if metas is None:
        return [GeoMeta(height=height, width=width) for _ in range(n)]
    return list(metas)


__all__ = ["BaseVectorizer", "BasePolygonVectorizer", "BaseLineVectorizer", "batch_metas"]
