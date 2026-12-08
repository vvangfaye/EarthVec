"""Frame Field Learning (Girard et al., "Polygonal Building Extraction by Frame Field
Learning", CVPR 2021) – native, pure PyTorch / NumPy re-implementation.

Public API:

* :class:`FFLVectorizer` (``MODELS["ffl"]``) – model following the EarthVec contract.
* :class:`FFLEncoder` (``ENCODERS["ffl"]``) – polygon → ``gt_seg`` / ``gt_crossfield_angle``.
* :class:`FFLLoss` and the individual loss terms.
* :class:`FFLPolygonizer` (``POSTPROCESSORS["ffl_polygonizer"]``) with the ``simple``,
  ``acm`` and ``asm`` methods.
* :mod:`.frame_field` – ``(c0, c2)`` complex frame-field math.
"""

from . import frame_field
from .encoder import FFLEncoder
from .frame_field import angles_to_c0c2, c0c2_to_uv, framefield_align_error, uv_to_c0c2
from .heads import CrossfieldHead, FFLHeads, SegHead
from .losses import (
    DEFAULT_LOSS_WEIGHTS,
    CrossfieldAlign90Loss,
    CrossfieldAlignLoss,
    CrossfieldSmoothLoss,
    FFLLoss,
    SegCrossfieldLoss,
    SegEdgeInteriorLoss,
    SegLoss,
)
from .model import FFLVectorizer
from .polygonize import FFLPolygonizer, polygonize, polygonize_acm, polygonize_asm, polygonize_simple

__all__ = [
    "frame_field",
    "FFLVectorizer",
    "FFLEncoder",
    "FFLLoss",
    "SegLoss",
    "CrossfieldAlignLoss",
    "CrossfieldAlign90Loss",
    "CrossfieldSmoothLoss",
    "SegCrossfieldLoss",
    "SegEdgeInteriorLoss",
    "DEFAULT_LOSS_WEIGHTS",
    "SegHead",
    "CrossfieldHead",
    "FFLHeads",
    "FFLPolygonizer",
    "polygonize",
    "polygonize_simple",
    "polygonize_acm",
    "polygonize_asm",
    "angles_to_c0c2",
    "uv_to_c0c2",
    "c0c2_to_uv",
    "framefield_align_error",
]
