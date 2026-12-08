"""PolyWorld: polygonal building extraction with Graph Neural Networks (CVPR 2022).

Importing this package registers the ``polyworld`` model (``MODELS``) and target encoder
(``ENCODERS``).
"""

from .encoder import PolyWorldEncoder
from .gnn import AttentionalGNN
from .losses import DEFAULT_LOSS_WEIGHTS, PolyWorldLoss, vertex_focal_loss
from .model import PolyWorldVectorizer
from .polygonize import extract_vertices_nms, permutation_to_polygons
from .sinkhorn import log_sinkhorn, sinkhorn

__all__ = [
    "log_sinkhorn",
    "sinkhorn",
    "AttentionalGNN",
    "extract_vertices_nms",
    "permutation_to_polygons",
    "PolyWorldEncoder",
    "DEFAULT_LOSS_WEIGHTS",
    "PolyWorldLoss",
    "vertex_focal_loss",
    "PolyWorldVectorizer",
]
