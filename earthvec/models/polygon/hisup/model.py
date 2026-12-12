"""HiSup vectorizer (Xu et al., ISPRS J. 2023) as an EarthVec :class:`BasePolygonVectorizer`."""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from earthvec.core.registry import MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.backbones import build_backbone
from earthvec.models.backbones.hrnet import HRNetV2Neck
from earthvec.models.base import BasePolygonVectorizer, batch_metas
from earthvec.models.necks import FPNFuse

from .heads import HiSupHead, make_predictor
from .losses import DEFAULT_LOSS_WEIGHTS, hisup_losses, weighted_total
from .polygonize import get_pred_junctions, hisup_polygonize

logger = logging.getLogger(__name__)

#: Official pretrained HiSup checkpoints (HRNetV2-W48, ``BuildingDetector`` layout).
PRETRAINED_URLS = {
    "crowdai": "https://github.com/XJKunnn/pretrained_model/releases/download/pretrained_model/crowdai_hrnet48_e100.pth",
    "inria": "https://github.com/XJKunnn/pretrained_model/releases/download/pretrained_model/inria_hrnet48_e5.pth",
}

_HEAD_MODULES = (
    "mask_head",
    "jloc_head",
    "afm_head",
    "a2m_att",
    "a2j_att",
    "mask_predictor",
    "jloc_predictor",
    "afm_predictor",
    "refuse_conv",
    "final_conv",
)


def _backbone_name(cfg: Union[str, Mapping[str, Any]]) -> str:
    return (cfg if isinstance(cfg, str) else str(cfg.get("type", ""))).lower()


@MODELS.register("hisup")
class HiSupVectorizer(BasePolygonVectorizer):
    """HiSup: mask / junction / AFM hierarchical supervision + junction-guided polygonization.

    Args:
        backbone: backbone name or config. ``hrnet*`` backbones use the HRNetV2 concat neck
            (official layout); any other backbone (e.g. ``resnet18``) uses :class:`FPNFuse`.
        head_channels: shared feature channels (official: 256).
        pretrained: ImageNet-pretrained backbone.
        in_channels: image channels.
        target_stride: output stride of all heads (official: 4, i.e. 512 -> 128).
        backbone_weights: optional local backbone checkpoint.
        checkpoint: optional full checkpoint (EarthVec or official HiSup layout).
        loss_weights: override of :data:`DEFAULT_LOSS_WEIGHTS`.
        mask_threshold / junction_threshold / max_junctions / min_area / polygonize_mode /
        match_distance / min_hole_area / simplify_angle: post-processing parameters (see
        :func:`~earthvec.models.polygon.hisup.polygonize.hisup_polygonize`).
        use_remask: polygonize the refined (``remask``) instead of the coarse mask.
        category_id: category assigned to output polygons.
    """

    default_encoder = "hisup"

    def __init__(
        self,
        backbone: Union[str, Dict[str, Any]] = "hrnet48",
        head_channels: int = 256,
        pretrained: bool = False,
        in_channels: int = 3,
        target_stride: int = 4,
        backbone_weights: Optional[str] = None,
        checkpoint: Optional[str] = None,
        loss_weights: Optional[Mapping[str, float]] = None,
        mask_threshold: float = 0.5,
        junction_threshold: float = 0.008,
        max_junctions: int = 300,
        min_area: float = 0.0,
        polygonize_mode: str = "crowdai",
        match_distance: float = 5.0,
        min_hole_area: float = 50.0,
        simplify_angle: Optional[float] = None,
        use_remask: bool = True,
        category_id: int = 1,
        align_corners: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("HiSupVectorizer ignores unknown kwargs: %s", sorted(kwargs))
        self.in_channels = in_channels
        self.target_stride = int(target_stride)
        self.is_hrnet = _backbone_name(backbone).startswith("hrnet")
        bkw: Dict[str, Any] = {"pretrained": pretrained, "in_channels": in_channels}
        if backbone_weights:
            bkw["weights_path"] = backbone_weights
        if isinstance(backbone, Mapping):
            bkw.update({k: v for k, v in backbone.items() if k != "type"})
            backbone = {"type": backbone["type"]}
        if self.is_hrnet:
            bkw.setdefault("align_corners", align_corners)
        self.backbone = build_backbone(backbone, **bkw)
        if self.is_hrnet:
            self.neck: nn.Module = HRNetV2Neck(self.backbone.out_channels, head_channels, align_corners)
        else:
            self.neck = FPNFuse(self.backbone.out_channels, head_channels)
        self.feature_stride = int(self.backbone.strides[0])
        self.joff_head = make_predictor(head_channels, 2)
        self.head = HiSupHead(head_channels)

        self.loss_weights = dict(DEFAULT_LOSS_WEIGHTS)
        if loss_weights:
            self.loss_weights.update({k: float(v) for k, v in loss_weights.items()})
        self.mask_threshold = mask_threshold
        self.junction_threshold = junction_threshold
        self.max_junctions = max_junctions
        self.min_area = min_area
        self.polygonize_mode = polygonize_mode
        self.match_distance = match_distance
        self.min_hole_area = min_hole_area
        self.simplify_angle = simplify_angle
        self.use_remask = use_remask
        self.category_id = category_id
        if checkpoint:
            self.load_checkpoint(checkpoint)

    # ------------------------------------------------------------------ #
    def forward_raw(self, image: Tensor) -> Dict[str, Tensor]:
        """``image [B, C, H, W]`` -> logits at stride ``target_stride``.

        Keys: ``mask_logits`` (2ch), ``remask_logits`` (2ch), ``jloc_logits`` (3ch: bg /
        concave / convex), ``joff`` (2ch raw; offsets are ``sigmoid(joff) - 0.5``), ``afm`` (2ch).
        """
        feats = self.backbone(image)
        f = self.neck(feats)
        if self.feature_stride != self.target_stride:
            s = self.target_stride
            size = ((image.shape[-2] + s - 1) // s, (image.shape[-1] + s - 1) // s)
            f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
        out = self.head(f)
        return {
            "mask_logits": out["mask_logits"],
            "remask_logits": out["remask_logits"],
            "jloc_logits": out["jloc_logits"],
            "joff": self.joff_head(f),
            "afm": out["afm"],
        }

    # ------------------------------------------------------------------ #
    def compute_loss(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """HiSup losses; targets ``mask``/``jloc``/``joff``/``afmap`` come from the ``hisup`` encoder."""
        size = batch["jloc"].shape[-2:]
        outs = dict(outputs)
        if outs["jloc_logits"].shape[-2:] != size:
            for k in ("mask_logits", "remask_logits", "jloc_logits", "joff", "afm"):
                outs[k] = F.interpolate(outs[k], size=size, mode="bilinear", align_corners=False)
        dev = outs["jloc_logits"].device
        targets = {k: batch[k].to(dev) for k in ("mask", "jloc", "joff", "afmap")}
        losses = hisup_losses(outs, targets)
        losses["loss"] = weighted_total(losses, self.loss_weights)
        return losses

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def decode(self, outputs: Dict[str, Tensor], height: int, width: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Per image: ``(mask probability [height, width], junctions (N, 2) in input pixels)``."""
        key = "remask_logits" if self.use_remask else "mask_logits"
        prob = outputs[key].float().softmax(1)[:, 1]
        jloc = outputs["jloc_logits"].float().softmax(1)
        joff = outputs["joff"].float().sigmoid() - 0.5
        h, w = prob.shape[-2:]
        res = []
        for b in range(prob.shape[0]):
            p = prob[b].cpu().numpy()
            if (h, w) != (height, width):
                p = cv2.resize(p, (width, height), interpolation=cv2.INTER_LINEAR)
            juncs = get_pred_junctions(jloc[b, 1:2], jloc[b, 2:3], joff[b], self.junction_threshold, self.max_junctions)
            juncs = juncs.astype(np.float64)
            # The last grid cell may cover only part of the input. Invert x / stride.
            juncs *= self.target_stride
            res.append((p, juncs))
        return res

    @torch.no_grad()
    def postprocess(self, outputs: Dict[str, Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        """Junction-guided polygons (with mask score) in input pixel coordinates."""
        h, w = outputs["jloc_logits"].shape[-2:]
        if batch is not None and "image" in batch:
            H, W = int(batch["image"].shape[-2]), int(batch["image"].shape[-1])
        else:
            H, W = h * self.target_stride, w * self.target_stride
        decoded = self.decode(outputs, H, W)
        metas = batch_metas(batch, len(decoded), H, W)
        results = []
        for (prob, juncs), meta in zip(decoded, metas):
            polys = hisup_polygonize(
                prob,
                juncs,
                mask_threshold=self.mask_threshold,
                min_area=self.min_area,
                mode=self.polygonize_mode,
                match_distance=self.match_distance,
                min_hole_area=self.min_hole_area,
                simplify_angle=self.simplify_angle,
            )
            feats = [PolygonFeature(p, self.category_id, s) for p, s in polys]
            results.append(VectorCollection(feats, meta))
        return results

    # ------------------------------------------------------------------ #
    @staticmethod
    def convert_legacy_state_dict(state: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        """Map official ``BuildingDetector`` keys to this module's keys."""
        for key in ("model", "state_dict"):
            if key in state and isinstance(state[key], Mapping):
                state = state[key]
        out: Dict[str, Tensor] = {}
        for k, v in state.items():
            if k.startswith("module."):
                k = k[7:]
            if k.startswith("backbone.last_layer."):
                nk = "neck." + k[len("backbone."):]
            elif k.startswith("backbone.head.heads.0."):
                nk = "joff_head." + k[len("backbone.head.heads.0."):]
            elif k.startswith("backbone."):
                nk = k
            elif k.split(".", 1)[0] in _HEAD_MODULES:
                nk = "head." + k
            else:
                continue  # e.g. encoder buffers / unrelated entries
            out[nk] = v
        return out

    def load_legacy_state_dict(self, state: Mapping[str, Tensor], strict: bool = False) -> Tuple[List[str], List[str]]:
        """Load an official HiSup checkpoint (``state['model']`` or raw dict, ``module.`` stripped).

        Returns ``(missing_keys, unexpected_keys)``; shape-mismatching tensors are skipped
        (and reported as missing).
        """
        conv = self.convert_legacy_state_dict(state)
        own = self.state_dict()
        unexpected = [k for k in conv if k not in own]
        good = {k: v for k, v in conv.items() if k in own and own[k].shape == v.shape}
        skipped = [k for k in conv if k in own and own[k].shape != conv[k].shape]
        if skipped:
            warnings.warn(f"HiSup legacy load: skipped {len(skipped)} tensors with mismatching shapes, e.g. {skipped[:3]}")
        self.load_state_dict(good, strict=False)
        missing = [k for k in own if k not in good]
        if strict and (missing or unexpected):
            raise RuntimeError(f"Legacy HiSup state mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
        return missing, unexpected

    def load_checkpoint(self, path: str, strict: bool = False) -> None:
        """Load an EarthVec or official HiSup checkpoint from ``path`` (file or URL)."""
        if path.startswith(("http://", "https://")):
            state = torch.hub.load_state_dict_from_url(path, map_location="cpu", progress=True)
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model", "state_dict"):
            if isinstance(state, Mapping) and key in state and isinstance(state[key], Mapping):
                state = state[key]
        keys = [k[7:] if k.startswith("module.") else k for k in state]
        if any(k.split(".", 1)[0] in _HEAD_MODULES or k.startswith("backbone.head.") for k in keys):
            self.load_legacy_state_dict(state, strict=strict)
        else:
            self.load_state_dict({k: v for k, v in zip(keys, state.values())}, strict=strict)

    @classmethod
    def from_official(cls, dataset: str = "crowdai", **kwargs: Any) -> "HiSupVectorizer":
        """Build an HRNetV2-W48 HiSup and load the official ``crowdai`` / ``inria`` weights."""
        kwargs.setdefault("backbone", "hrnet48")
        if dataset == "inria":
            kwargs.setdefault("polygonize_mode", "inria")
        model = cls(**kwargs)
        model.load_checkpoint(PRETRAINED_URLS[dataset], strict=True)
        return model.eval()


__all__ = ["HiSupVectorizer", "PRETRAINED_URLS"]
