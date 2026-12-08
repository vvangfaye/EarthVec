"""Target encoders: turn vector ground truth into the dense tensors each method trains on.

An encoder is a callable ``encoder(sample) -> sample`` that reads ``sample["vectors"]``
(a pixel-space :class:`VectorCollection` aligned with ``sample["image"]``) and adds target
tensors. Method-specific encoders (HiSup AFM, FFL frame field, HoliTracer, line/graph) are
registered by their model packages under :data:`earthvec.core.registry.ENCODERS`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.postprocess.polygonize import rasterize_boundaries, rasterize_polygons


class TargetEncoder:
    """Base class. Subclasses implement :meth:`encode` returning a dict of tensors."""

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample["image"]
        h, w = int(image.shape[-2]), int(image.shape[-1])
        vectors: VectorCollection = sample.get("vectors") or VectorCollection()
        sample.update(self.encode(vectors, h, w))
        return sample

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:  # pragma: no cover
        raise NotImplementedError


@ENCODERS.register("none")
class NoEncoder(TargetEncoder):
    def encode(self, vectors, height, width):
        return {}


@ENCODERS.register("mask")
class MaskEncoder(TargetEncoder):
    """Rasterise polygons into a semantic ``mask`` (``long[H, W]``) and optional ``boundary``.

    ``binary=True`` maps every category to 1, otherwise the category id is used.
    """

    def __init__(self, binary: bool = True, with_boundary: bool = False, boundary_width: int = 2) -> None:
        self.binary = binary
        self.with_boundary = with_boundary
        self.boundary_width = boundary_width

    def encode(self, vectors, height, width):
        polys = vectors.polygons()
        geoms = polys.geometries
        values = None if self.binary else [f.category_id for f in polys]
        mask = rasterize_polygons(geoms, height, width, values)
        out = {"mask": torch.from_numpy(mask.astype(np.int64))}
        if self.with_boundary:
            b = rasterize_boundaries(geoms, height, width, self.boundary_width)
            out["boundary"] = torch.from_numpy(b.astype(np.float32))
        return out


def build_encoder(cfg: Any) -> Optional[TargetEncoder]:
    """Build an encoder from a name, config dict or callable (``None`` -> no encoding)."""
    if cfg is None:
        return None
    if callable(cfg) and not isinstance(cfg, (str, dict)):
        return cfg
    # Model packages register their encoders on import.
    import earthvec.models  # noqa: F401

    return ENCODERS.build(cfg)


__all__ = ["TargetEncoder", "NoEncoder", "MaskEncoder", "build_encoder"]
