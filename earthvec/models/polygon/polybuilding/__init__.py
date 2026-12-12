"""PolyBuilding-style polygon query vectorization."""

from .deformable import DeformableTransformer, MultiScaleDeformableAttention
from .encoder import PolyBuildingEncoder
from .losses import PolyBuildingLoss
from .matcher import PolygonHungarianMatcher
from .model import PolyBuildingVectorizer, corner_nms_1d
from .transformer import PolygonQueryTransformer, PositionEmbeddingSine2D

__all__ = [
    "MultiScaleDeformableAttention", "DeformableTransformer", "corner_nms_1d",
    "PolyBuildingEncoder", "PolyBuildingLoss", "PolygonHungarianMatcher", "PolyBuildingVectorizer",
    "PolygonQueryTransformer", "PositionEmbeddingSine2D",
]
