"""DETR-style polygon queries with cyclic matching and corner-aware decoding."""

from __future__ import annotations

import numpy as np
import torch
from shapely.geometry import Polygon
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.postprocess.polygonize import make_valid_polygons

from .losses import PolyBuildingLoss
from .transformer import PolygonQueryTransformer


@MODELS.register("polybuilding")
class PolyBuildingVectorizer(BasePolygonVectorizer):
    default_encoder = "polybuilding"

    def __init__(self, backbone: str | dict = "resnet34", pretrained: bool = False, in_channels: int = 3,
                 hidden_dim: int = 128, num_queries: int = 100, num_vertices: int = 64,
                 nheads: int = 8, num_encoder_layers: int = 2, num_decoder_layers: int = 3,
                 dim_feedforward: int = 512, dropout: float = 0.1, score_threshold: float = 0.5,
                 corner_threshold: float = 0.5, min_area: float = 4.0, category_id: int = 1,
                 background_weight: float = 0.1, loss_weights: dict[str, float] | None = None) -> None:
        super().__init__()
        if num_vertices < 3:
            raise ValueError("num_vertices must be at least three")
        self.in_channels = int(in_channels)
        self.num_vertices = int(num_vertices)
        self.num_queries = int(num_queries)
        cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        cfg.setdefault("pretrained", pretrained)
        cfg.setdefault("in_channels", in_channels)
        self.backbone = build_backbone(cfg)
        self.input_proj = nn.Conv2d(self.backbone.out_channels[-1], hidden_dim, 1)
        self.transformer = PolygonQueryTransformer(hidden_dim, num_queries, nheads, num_encoder_layers,
                                                   num_decoder_layers, dim_feedforward, dropout)
        self.class_head = nn.Linear(hidden_dim, 2)
        self.coord_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                        nn.Linear(hidden_dim, num_vertices * 2))
        self.corner_head = nn.Linear(hidden_dim, num_vertices)
        self.criterion = PolyBuildingLoss(background_weight=background_weight, loss_weights=loss_weights)
        self.score_threshold = float(score_threshold)
        self.corner_threshold = float(corner_threshold)
        self.min_area = float(min_area)
        self.category_id = int(category_id)

    def forward_raw(self, image: Tensor) -> dict[str, Tensor]:
        features = self.input_proj(self.backbone(image)[-1])
        queries = self.transformer(features)
        if torch.onnx.is_in_onnx_export() or torch.jit.is_tracing():
            # Keep dynamic H/W in the data graph. Exporting Shape -> Cast
            # makes CPU shape metadata a floating-point CUDA input.
            height = torch.ones_like(image[:, 0, :, 0], dtype=torch.int64).sum(1)
            width = torch.ones_like(image[:, 0, 0, :], dtype=torch.int64).sum(1)
            size = torch.stack((height, width), dim=1).to(image.dtype)
        else:
            size = image.new_tensor(image.shape[-2:]).expand(image.shape[0], -1)
        return {
            "class_logits": self.class_head(queries),
            "poly_coords": self.coord_head(queries).reshape(image.shape[0], self.num_queries,
                                                          self.num_vertices, 2).sigmoid(),
            "corner_logits": self.corner_head(queries),
            "image_size": size,
        }

    def compute_loss(self, outputs: dict[str, Tensor], batch: dict) -> dict[str, Tensor]:
        return self.criterion(outputs, batch)

    @torch.no_grad()
    def postprocess(self, outputs: dict[str, Tensor], batch: dict | None = None) -> list[VectorCollection]:
        bsize = outputs["class_logits"].shape[0]
        if batch is not None and "image" in batch:
            height, width = batch["image"].shape[-2:]
        else:
            height, width = (int(value) for value in outputs["image_size"][0])
        metas = batch_metas(batch, bsize, height, width)
        scores = outputs["class_logits"].float().softmax(-1)[..., 1].cpu().numpy()
        corners = outputs["corner_logits"].float().sigmoid().cpu().numpy()
        coords = outputs["poly_coords"].float().cpu().numpy()
        collections = []
        for index in range(bsize):
            features = []
            for query in np.flatnonzero(scores[index] > self.score_threshold):
                selected = corners[index, query] > self.corner_threshold
                if selected.sum() < 3:
                    continue
                points = coords[index, query, selected] * np.array([width, height])
                confidence = corners[index, query, selected]
                for polygon in make_valid_polygons(Polygon(points)):
                    if polygon.area < self.min_area:
                        continue
                    exterior = np.asarray(polygon.exterior.coords)[:-1, :2]
                    nearest = np.linalg.norm(exterior[:, None] - points[None], axis=-1).argmin(1)
                    features.append(PolygonFeature(polygon, category_id=self.category_id,
                                                   score=float(scores[index, query]),
                                                   corner_scores=confidence[nearest]))
            collections.append(VectorCollection(features, metas[index]))
        return collections


__all__ = ["PolyBuildingVectorizer"]
