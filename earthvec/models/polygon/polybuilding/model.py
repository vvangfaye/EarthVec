"""DETR-style polygon queries with cyclic matching and corner-aware decoding."""

from __future__ import annotations

import math

import numpy as np
import torch
from shapely.geometry import Polygon
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.postprocess.polygonize import make_valid_polygons

from .deformable import DeformableTransformer, FeaturePyramid
from .losses import PolyBuildingLoss
from .transformer import PolygonQueryTransformer


def corner_nms_1d(scores: np.ndarray) -> np.ndarray:
    """Local peaks on a closed ring, breaking adjacent ties in traversal order."""
    return (scores > np.roll(scores, 1)) & (scores >= np.roll(scores, -1))


def _prediction_head(dim, output):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, output))


@MODELS.register("polybuilding")
class PolyBuildingVectorizer(BasePolygonVectorizer):
    default_encoder = "polybuilding"

    def __init__(self, backbone: str | dict | None = None, pretrained: bool = False, in_channels: int = 3,
                 hidden_dim: int | None = None, num_queries: int | None = None, num_vertices: int | None = None,
                 nheads: int = 8, num_encoder_layers: int | None = None, num_decoder_layers: int | None = None,
                 dim_feedforward: int | None = None, dropout: float = 0.1, score_threshold: float = 0.5,
                 corner_threshold: float = 0.5, min_area: float = 4.0, category_id: int = 1,
                 background_weight: float = 0.1, loss_weights: dict[str, float] | None = None,
                 architecture: str = "standard", num_sampling_points: int = 4, aux_loss: bool = True,
                 corner_nms: bool = True, training_phase: int = 2, nhead: int | None = None) -> None:
        super().__init__()
        if architecture not in ("standard", "deformable"):
            raise ValueError("architecture must be standard or deformable")
        self.architecture = architecture
        if nhead is not None:
            nheads = nhead
        paper = architecture == "deformable"
        self.aux_loss = paper and aux_loss
        self.corner_nms = paper and corner_nms

        def default(value, standard, deformable):
            return value if value is not None else (deformable if paper else standard)

        backbone = default(backbone, "resnet34", "resnet50")
        hidden_dim = default(hidden_dim, 128, 256)
        num_queries = default(num_queries, 100, 300)
        num_vertices = default(num_vertices, 64, 96)
        num_encoder_layers = default(num_encoder_layers, 2, 6)
        num_decoder_layers = default(num_decoder_layers, 3, 6)
        dim_feedforward = default(dim_feedforward, 512, 1024)
        if num_vertices < 3:
            raise ValueError("num_vertices must be at least three")
        self.in_channels = int(in_channels)
        self.num_vertices = int(num_vertices)
        self.num_queries = int(num_queries)
        cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        cfg.setdefault("pretrained", pretrained)
        cfg.setdefault("in_channels", in_channels)
        self.backbone = build_backbone(cfg)
        args = hidden_dim, num_queries, nheads, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout
        if paper:
            if list(self.backbone.strides[-3:]) != [8, 16, 32]:
                raise ValueError("Deformable PolyBuilding requires backbone strides 8, 16 and 32")
            self.input_proj = FeaturePyramid(self.backbone.out_channels, hidden_dim)
            self.transformer = DeformableTransformer(*args, num_sampling_points)
            self.class_head = nn.Linear(hidden_dim, 2)
            self.coord_head = _prediction_head(hidden_dim, num_vertices * 2)
            self.corner_head = _prediction_head(hidden_dim, num_vertices)
            self.bbox_head = _prediction_head(hidden_dim, 4)
            # A constant logit difference makes the prior exact for every query.
            nn.init.zeros_(self.class_head.weight)
            prior = 0.01
            with torch.no_grad():
                self.class_head.bias[0] = 0
                self.class_head.bias[1] = -math.log((1 - prior) / prior)
            for head in (self.bbox_head, self.coord_head):
                nn.init.xavier_uniform_(head[-1].weight, gain=0.01)
                nn.init.zeros_(head[-1].bias)
        else:
            self.input_proj = nn.Conv2d(self.backbone.out_channels[-1], hidden_dim, 1)
            self.transformer = PolygonQueryTransformer(*args)
            self.class_head = nn.Linear(hidden_dim, 2)
            self.coord_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                            nn.Linear(hidden_dim, num_vertices * 2))
            self.corner_head = nn.Linear(hidden_dim, num_vertices)
        self.criterion = PolyBuildingLoss(background_weight=background_weight, loss_weights=loss_weights,
                                         deformable=paper, training_phase=training_phase)
        self.score_threshold = float(score_threshold)
        self.corner_threshold = float(corner_threshold)
        self.min_area = float(min_area)
        self.category_id = int(category_id)

    @property
    def training_phase(self) -> int:
        return self.criterion.training_phase

    def set_training_phase(self, phase: int) -> None:
        """Switch from dense boundary supervision to actual corner targets."""
        if phase not in (1, 2):
            raise ValueError("training_phase must be 1 or 2")
        self.criterion.training_phase = phase

    def _predict(self, queries, inv_ref=None):
        coords = self.coord_head(queries).reshape(queries.size(0), self.num_queries, self.num_vertices, 2)
        if inv_ref is not None:
            coords = coords + inv_ref[:, :, None, :]
        result = {
            "class_logits": self.class_head(queries),
            "poly_coords": coords.sigmoid(),
            "corner_logits": self.corner_head(queries),
        }
        if self.architecture == "deformable":
            boxes = self.bbox_head(queries)
            if inv_ref is not None:
                boxes = torch.cat((boxes[..., :2] + inv_ref, boxes[..., 2:]), dim=-1)
            result["pred_boxes"] = boxes.sigmoid()
        return result

    def forward_raw(self, image: Tensor) -> dict:
        features = self.backbone(image)
        if self.architecture == "deformable":
            layers, reference = self.transformer(self.input_proj(features), return_reference=True)
            # In FP16/BF16 the upper clamp can round to 1, making log-odds infinite.
            ref = reference.float().clamp(1e-4, 1.0 - 1e-4)
            inv_ref = torch.log(ref / (1.0 - ref)).to(reference.dtype)
            outputs = self._predict(layers[-1], inv_ref)
            if self.aux_loss and self.training:
                outputs["aux_outputs"] = [self._predict(q, inv_ref) for q in layers[:-1]]
        else:
            outputs = self._predict(self.transformer(self.input_proj(features[-1])))
        if torch.onnx.is_in_onnx_export() or torch.jit.is_tracing():
            # Keep dynamic H/W in the data graph. Exporting Shape -> Cast
            # makes CPU shape metadata a floating-point CUDA input.
            height = torch.ones_like(image[:, 0, :, 0], dtype=torch.int64).sum(1)
            width = torch.ones_like(image[:, 0, 0, :], dtype=torch.int64).sum(1)
            size = torch.stack((height, width), dim=1).to(image.dtype)
        else:
            size = image.new_tensor(image.shape[-2:]).expand(image.shape[0], -1)
        outputs["image_size"] = size
        return outputs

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
                if self.corner_nms:
                    selected &= corner_nms_1d(corners[index, query])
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
