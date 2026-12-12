"""PolyWorld vectorizer (Zorzi et al., CVPR 2022) as an EarthVec BasePolygonVectorizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.backbones.r2unet import R2UNet
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.models.necks import UNetDecoder, conv_bn_relu
from earthvec.models.polygon._checkpoint import read_weights

from .gnn import AttentionalGNN
from .losses import PolyWorldLoss
from .matching import OptimalMatching
from .polygonize import extract_vertices_nms, permutation_to_polygons
from .sinkhorn import log_sinkhorn


@MODELS.register("polyworld")
class PolyWorldVectorizer(BasePolygonVectorizer):
    """PolyWorld: vertex detection + Attentional GNN + Sinkhorn permutation polygonization.

    ``forward_raw`` executes purely dense convolutional operations so ONNX export is
    straightforward without dynamic-K graph tracing. Vertex matching via
    :meth:`match_vertices` runs on ground-truth/jittered vertices during training and on
    NMS-extracted vertices during :meth:`postprocess`.

    Args:
        backbone: Backbone name or config dict (e.g. ``"resnet34"``, ``"resnet18"``,
            ``"hrnet_tiny"``, ``"unet"``).
        pretrained: Load ImageNet-pretrained backbone weights.
        in_channels: Number of input image channels.
        decoder_channels: Channel widths for :class:`UNetDecoder` skip stages.
        embed_dim: Feature dimension for dense vertex embeddings and :class:`AttentionalGNN`.
        target_stride: Spatial stride of the vertex heatmap / offset / embedding maps.
        gnn_layers: Number of self-attention message passing layers in :class:`AttentionalGNN`.
        gnn_heads: Number of attention heads in :class:`AttentionalGNN`.
        gnn_dropout: Dropout inside :class:`AttentionalGNN`.
        sinkhorn_iters: Number of log-Sinkhorn normalization iterations.
        max_vertices: Maximum number of candidate vertices extracted per image.
        vertex_threshold: Minimum NMS vertex probability threshold.
        nms_kernel: Max-pool kernel size for vertex NMS.
        min_cycle_len: Minimum directed cycle length to form a polygon.
        min_area: Minimum polygon area (in pixels^2) to keep.
        perm_threshold: Minimum transition probability to keep a directed edge.
        train_vertex_jitter: Uniform pixel jitter amplitude added to GT vertices during training
            so the GNN offset head learns active refinement.
        loss_weights: Optional override for :data:`~earthvec.models.polygon.polyworld.losses.DEFAULT_LOSS_WEIGHTS`.
        decode_mode: Globally optimal assignment ("hungarian") or legacy row-wise "argmax".
        category_id: Category id assigned to predicted :class:`PolygonFeature` instances.
    """

    default_encoder = "polyworld"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "resnet34",
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64),
        embed_dim: int = 64,
        target_stride: int = 4,
        gnn_layers: int = 4,
        gnn_heads: int = 4,
        gnn_dropout: float = 0.0,
        sinkhorn_iters: int = 20,
        max_vertices: int = 64,
        vertex_threshold: float = 0.2,
        nms_kernel: int = 3,
        min_cycle_len: int = 3,
        min_area: float = 4.0,
        perm_threshold: float = 0.1,
        train_vertex_jitter: float = 1.0,
        loss_weights: Optional[Mapping[str, float]] = None,
        category_id: int = 1,
        decode_mode: str = "hungarian",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.target_stride = int(target_stride)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.max_vertices = int(max_vertices)
        self.vertex_threshold = float(vertex_threshold)
        self.nms_kernel = int(nms_kernel)
        self.min_cycle_len = int(min_cycle_len)
        self.min_area = float(min_area)
        self.perm_threshold = float(perm_threshold)
        self.train_vertex_jitter = float(train_vertex_jitter)
        self.category_id = int(category_id)
        if decode_mode not in ("hungarian", "argmax"):
            raise ValueError("decode_mode must be hungarian or argmax")
        self.decode_mode = decode_mode

        cfg = {"type": backbone} if isinstance(backbone, str) else dict(backbone)
        cfg.setdefault("pretrained", pretrained)
        cfg.setdefault("in_channels", in_channels)
        self.backbone = build_backbone(cfg)

        self.criterion = PolyWorldLoss(loss_weights=loss_weights, target_stride=self.target_stride)
        self.paper = isinstance(self.backbone, R2UNet)
        if self.paper:
            if self.target_stride != 1:
                raise ValueError("R2U-Net requires target_stride=1")
            width = self.backbone.out_channels[0]
            self.embed_head = nn.Identity() if width == embed_dim else nn.Conv2d(width, embed_dim, 1)
            self.vertex_head = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 1), nn.BatchNorm2d(embed_dim),
                nn.ReLU(), nn.Conv2d(embed_dim, 1, 1),
            )
            self.matching = OptimalMatching(embed_dim, gnn_layers, gnn_heads)
            return

        self.decoder = UNetDecoder(
            self.backbone.out_channels,
            self.backbone.strides,
            decoder_channels=decoder_channels,
            out_channels=self.embed_dim,
            final_stride=self.target_stride,
        )
        self.vertex_head = nn.Sequential(
            conv_bn_relu(self.embed_dim, self.embed_dim),
            nn.Conv2d(self.embed_dim, 1, 1),
        )
        self.offset_head = nn.Sequential(
            conv_bn_relu(self.embed_dim, self.embed_dim),
            nn.Conv2d(self.embed_dim, 2, 1),
        )
        seg_mid = max(16, self.embed_dim // 2)
        self.seg_head = nn.Sequential(
            conv_bn_relu(self.embed_dim, seg_mid),
            nn.Conv2d(seg_mid, 2, 1),
        )
        self.embed_head = nn.Sequential(
            conv_bn_relu(self.embed_dim, self.embed_dim),
            nn.Conv2d(self.embed_dim, self.embed_dim, 1),
        )

        self.gnn = AttentionalGNN(
            embed_dim=self.embed_dim,
            num_layers=gnn_layers,
            num_heads=gnn_heads,
            dropout=gnn_dropout,
        )

    @classmethod
    def from_official(cls, checkpoint_path, **kwargs):
        """Load the release directory, or a bundle of its three state dictionaries.

        The release calls the *vertex detector* polyworld_seg_head. It has
        no extra dense segmentation or cell-offset parameters.
        """
        parts = {"polyworld_backbone": "backbone", "polyworld_seg_head": "vertex_head",
                 "polyworld_matching": "matching"}
        if not isinstance(checkpoint_path, Mapping):
            checkpoint_path = Path(checkpoint_path)
            if checkpoint_path.name in parts and checkpoint_path.is_file():
                checkpoint_path = checkpoint_path.parent
        if isinstance(checkpoint_path, Path) and checkpoint_path.is_dir():
            directory = checkpoint_path
            if (directory / "trained_weights").is_dir():
                directory /= "trained_weights"
            bundle = {name: read_weights(directory / name) for name in parts}
        else:
            bundle = read_weights(checkpoint_path)
        state = {}
        aliases = {**parts, "model": "backbone", "seg_head": "vertex_head", "head_ver": "vertex_head"}
        for key, item in bundle.items():
            prefix, _, tail = key.partition(".")
            root = aliases.get(prefix, prefix)
            tensors = read_weights(item) if isinstance(item, Mapping) else {tail: item}
            for path, weight in tensors.items():
                if root == "vertex_head":
                    path = path.removeprefix("conv.")
                state[f"{root}.{path}"] = weight
        config = dict(backbone="r2unet", target_stride=1, embed_dim=64, max_vertices=256,
                      sinkhorn_iters=100, perm_threshold=0.0, vertex_threshold=0.0)
        config.update(kwargs)
        model = cls(**config)
        model.load_state_dict(state, strict=True)
        return model.eval()

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        """Pure dense forward pass (100% ONNX exportable).

        Returns:
            R2U-Net returns only logits and descriptors. The lightweight model
            returns a dict with keys ``vertex_logits`` (``[B, 1, H_s, W_s]``), ``vertex_offset``
            (``[B, 2, H_s, W_s]`` in ``[-0.5, 0.5]``), ``seg_logits`` (``[B, 2, H, W]``),
            and ``vertex_embed`` (``[B, D, H_s, W_s]``).
        """
        img_h, img_w = image.shape[-2], image.shape[-1]
        feats = self.backbone(image)
        if self.paper:
            embed = self.embed_head(feats[0])
            return {"vertex_logits": self.vertex_head(embed), "vertex_embed": embed}
        feat = self.decoder(feats)

        s = self.target_stride
        target_size = ((img_h + s - 1) // s, (img_w + s - 1) // s)
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)

        vertex_logits = self.vertex_head(feat)
        vertex_offset = 0.5 * torch.tanh(self.offset_head(feat))
        seg_logits = self.seg_head(feat)
        seg_logits = F.interpolate(seg_logits, size=(img_h, img_w), mode="bilinear", align_corners=False)
        vertex_embed = self.embed_head(feat)

        return {
            "vertex_logits": vertex_logits,
            "vertex_offset": vertex_offset,
            "seg_logits": seg_logits,
            "vertex_embed": vertex_embed,
        }

    # ------------------------------------------------------------------ #
    def match_vertices(
        self,
        vertex_embed: Tensor,
        coords: Tensor,
        valid_mask: Optional[Tensor] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Tensor]:
        """Sample vertex embeddings, run :class:`AttentionalGNN`, and normalize via Sinkhorn.

        Args:
            vertex_embed: Dense feature map ``[B, D, H_s, W_s]``.
            coords: Vertex pixel coordinates ``[B, K, 2]`` in EarthVec corner convention.
            valid_mask: Optional validity mask ``[B, K]`` (``1`` valid, ``0`` padded).
            image_size: Optional ``(H, W)`` of the input image; defaults to
                ``(H_s * target_stride, W_s * target_stride)``.

        Returns:
            Dict with keys ``refined_coords`` (``[B, K, 2]``), ``log_perm`` (``[B, K, K]``),
            and ``perm`` (``[B, K, K]``).
        """
        bsz, num_v, _ = coords.shape
        if num_v == 0:
            return {
                "refined_coords": coords.new_zeros((bsz, 0, 2)),
                "log_perm": coords.new_zeros((bsz, 0, 0)),
                "perm": coords.new_zeros((bsz, 0, 0)),
            }

        if self.paper:
            refined, scores = self.matching(vertex_embed, coords, valid_mask)
            log_perm = log_sinkhorn(scores, n_iters=self.sinkhorn_iters, mask=valid_mask)
            return {"refined_coords": refined, "log_perm": log_perm, "perm": log_perm.exp()}

        if image_size is None:
            img_h = int(vertex_embed.shape[-2]) * self.target_stride
            img_w = int(vertex_embed.shape[-1]) * self.target_stride
        else:
            img_h, img_w = int(image_size[0]), int(image_size[1])

        norm_x = 2.0 * (coords[..., 0] / max(float(img_w), 1.0)) - 1.0
        norm_y = 2.0 * (coords[..., 1] / max(float(img_h), 1.0)) - 1.0
        norm_coords = torch.stack([norm_x, norm_y], dim=-1)

        # Partial last cells retain their stride rather than stretching to image_size.
        sample_x = 2.0 * coords[..., 0] / (vertex_embed.shape[-1] * self.target_stride) - 1.0
        sample_y = 2.0 * coords[..., 1] / (vertex_embed.shape[-2] * self.target_stride) - 1.0
        grid = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(2)
        sampled = F.grid_sample(
            vertex_embed,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        vertex_feat = sampled.squeeze(-1).transpose(1, 2)  # [B, K, D]

        gnn_out = self.gnn(vertex_feat, norm_coords, valid_mask=valid_mask)
        refined_coords = coords + gnn_out["delta_xy"]
        log_perm = log_sinkhorn(gnn_out["scores"], n_iters=self.sinkhorn_iters, mask=valid_mask)
        perm = log_perm.exp()
        return {
            "refined_coords": refined_coords,
            "log_perm": log_perm,
            "perm": perm,
        }

    # ------------------------------------------------------------------ #
    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Compute PolyWorld dense detection + GNN matching/refinement losses."""
        vertex_embed = outputs["vertex_embed"]
        device = vertex_embed.device
        dtype = vertex_embed.dtype
        img_h, img_w = outputs.get("seg_logits", vertex_embed).shape[-2:]

        gt_vertices = batch["gt_vertices"].to(device=device, dtype=dtype)
        gt_valid = batch["gt_valid"].to(device=device, dtype=dtype)

        if self.training and self.train_vertex_jitter > 0.0:
            jitter = (torch.rand_like(gt_vertices) * 2.0 - 1.0) * self.train_vertex_jitter
            in_coords = gt_vertices + jitter * gt_valid.unsqueeze(-1)
            in_coords = torch.stack(
                [
                    in_coords[..., 0].clamp(0.0, float(img_w)),
                    in_coords[..., 1].clamp(0.0, float(img_h)),
                ],
                dim=-1,
            )
        else:
            in_coords = gt_vertices

        match_out = self.match_vertices(vertex_embed, in_coords, gt_valid, image_size=(img_h, img_w))
        return self.criterion(outputs, match_out, batch)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def postprocess(
        self,
        outputs: Dict[str, Tensor],
        batch: Optional[Dict[str, Any]] = None,
    ) -> List[VectorCollection]:
        """Extract candidate vertices via NMS, match via GNN+Sinkhorn, and decode cycles."""
        v_probs = outputs["vertex_logits"].float().sigmoid()
        # Released graph indexes descriptors at integer column/row coordinates.
        if self.paper:
            v_offsets = v_probs.new_full((len(v_probs), 2, *v_probs.shape[-2:]), -0.5)
        else:
            v_offsets = outputs["vertex_offset"].float()
        v_embed = outputs["vertex_embed"].float()

        bsz, _, hs, ws = v_probs.shape
        if batch is not None and "image" in batch:
            img_h, img_w = int(batch["image"].shape[-2]), int(batch["image"].shape[-1])
        elif "seg_logits" in outputs:
            img_h, img_w = outputs["seg_logits"].shape[-2:]
        else:
            img_h, img_w = hs * self.target_stride, ws * self.target_stride

        metas = batch_metas(batch, bsz, img_h, img_w)

        results: List[VectorCollection] = []
        for b in range(bsz):
            coords_g, scores = extract_vertices_nms(
                v_probs[b, 0],
                v_offsets[b],
                max_vertices=self.max_vertices,
                threshold=self.vertex_threshold,
                nms_kernel=self.nms_kernel,
                stride=1.0,
            )
            if len(coords_g) < self.min_cycle_len:
                results.append(VectorCollection([], metas[b]))
                continue

            coords_px = coords_g.copy()
            coords_px *= float(self.target_stride)

            coords_t = torch.from_numpy(coords_px).to(device=v_embed.device, dtype=v_embed.dtype).unsqueeze(0)
            valid_t = torch.ones((1, len(coords_px)), device=v_embed.device, dtype=v_embed.dtype)
            match_out = self.match_vertices(
                v_embed[b : b + 1],
                coords_t,
                valid_t,
                image_size=(img_h, img_w),
            )
            refined = match_out["refined_coords"][0].cpu().numpy()
            refined[:, 0] = np.clip(refined[:, 0], 0.0, float(img_w))
            refined[:, 1] = np.clip(refined[:, 1], 0.0, float(img_h))
            perm = match_out["perm"][0].cpu().numpy()

            polys = permutation_to_polygons(
                refined,
                perm,
                vertex_scores=scores,
                min_cycle_len=self.min_cycle_len,
                min_area=self.min_area,
                prob_threshold=self.perm_threshold,
                decode_mode=self.decode_mode,
            )
            feats = [
                PolygonFeature(poly, category_id=self.category_id, score=score, corner_scores=c_scores)
                for poly, score, c_scores in polys
            ]
            results.append(VectorCollection(feats, metas[b]))
        return results


__all__ = ["PolyWorldVectorizer"]
