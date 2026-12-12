"""Frame Field Learning losses (port of the official ``frame_field_learning/losses.py``).

Every term is a :class:`FFLLossTerm` with an optional running *normalisation* (official
``Loss.norm``): during the first ``norm_batches`` training batches the mean raw value of
each term is accumulated and the term is then divided by it, so that all terms start at a
comparable magnitude. :class:`FFLLoss` combines the terms with (optionally epoch-dependent)
coefficients, exactly like the official ``MultiLoss``.

Tensors
-------
``pred``: ``seg`` ``[B, C, H, W]`` probabilities (interior, edge[, vertex]) and
``crossfield`` ``[B, 4, H, W]``. ``gt``: ``gt_seg`` ``[B, 3, H, W]`` (interior, edge, vertex),
``gt_crossfield_angle`` ``[B, H, W]`` (radians, "ij" convention, see
:mod:`.frame_field`), optional ``gt_edge_mask`` ``[B, H, W]`` (where the angle is defined),
``gt_distances`` / ``gt_sizes`` ``[B, H, W]`` for the U-Net style BCE weights.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frame_field import LaplacianPenalty, angle_to_complex, framefield_align_error, spatial_gradient

#: Official defaults (``configs/loss_params.json``).
DEFAULT_LOSS_WEIGHTS: Dict[str, Any] = {
    "epoch_thresholds": [0, 5, 10],
    "seg": 10.0,
    "crossfield_align": 1.0,
    "crossfield_align90": 0.2,
    "crossfield_smooth": 0.005,
    "seg_interior_crossfield": [0.0, 0.0, 0.2],
    "seg_edge_crossfield": [0.0, 0.0, 0.2],
    "seg_edge_interior": [0.0, 0.0, 0.2],
}

DEFAULT_SEG_LOSS_PARAMS: Dict[str, Any] = {
    "bce_coef": 1.0,
    "dice_coef": 0.2,
    "use_freq": True,
    "use_dist": True,
    "use_size": True,
    "w0": 50.0,
    "sigma": 10.0,
}


# ----------------------------------------------------------------------------- #
def dice_loss(pred: Tensor, gt: Tensor, smooth: float = 1.0, eps: float = 1e-7) -> Tensor:
    """Soft Dice loss per ``(N, C)``."""
    num = 2 * torch.sum(gt * pred, dim=(-1, -2))
    den = torch.sum(gt, dim=(-1, -2)) + torch.sum(pred, dim=(-1, -2))
    return 1 - (num + smooth) / (den + smooth + eps)


def compute_seg_loss_weights(
    gt_seg: Tensor,
    distances: Optional[Tensor] = None,
    sizes: Optional[Tensor] = None,
    use_freq: bool = True,
    use_dist: bool = True,
    use_size: bool = True,
    w0: float = 50.0,
    sigma: float = 10.0,
    class_freq: Optional[Sequence[float]] = None,
    min_freq: float = 1e-3,
) -> Tensor:
    """Pixel weights of the BCE term (official ``compute_seg_loss_weigths``).

    ``freq`` (inverse class frequency incl. background) ``+ w0 * exp(-d^2 / sigma^2)``
    (U-Net distance weight, ``d`` = sum of distances to the two closest buildings),
    multiplied by ``1 + 1 / (im_radius * size)`` (small buildings matter more). Class
    frequencies are computed on the batch unless ``class_freq`` is given; they are clamped to
    ``min_freq`` to avoid divisions by zero.
    """
    b, c, h, w = gt_seg.shape
    if use_freq:
        mask = (gt_seg > 0).float()
        if class_freq is None:
            freq = gt_seg.mean(dim=(0, 2, 3))  # (C,)
        else:
            freq = torch.as_tensor(list(class_freq)[:c], dtype=gt_seg.dtype, device=gt_seg.device)
        bg = (1 - freq.sum()).clamp_min(min_freq)
        freq = freq.clamp_min(min_freq)
        pixel_freq = mask * freq[None, :, None, None] + (1 - mask) * bg
        weights = 1.0 / pixel_freq
    else:
        weights = torch.ones_like(gt_seg)
    if use_dist and distances is not None:
        d = distances.to(gt_seg.dtype) * (h + w)  # denormalise
        weights = weights + (w0 * torch.exp(-(d**2) / (sigma**2)))[:, None]
    if use_size and sizes is not None:
        im_radius = math.sqrt(h * w) / 2
        weights = weights * (1 + 1 / (im_radius * sizes.to(gt_seg.dtype).clamp_min(1e-6)))[:, None]
    return weights


# ----------------------------------------------------------------------------- #
class FFLLossTerm(nn.Module):
    """Base loss term with official-style running normalisation."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.register_buffer("norm", torch.ones(1))
        self.register_buffer("norm_sum", torch.zeros(1))
        self.register_buffer("norm_count", torch.zeros(1))

    def compute(self, pred: Dict[str, Tensor], gt: Dict[str, Tensor]) -> Tensor:  # pragma: no cover
        raise NotImplementedError

    @torch.no_grad()
    def update_norm(self, value: Tensor, n: int = 1) -> None:
        v = float(value.detach())
        if not math.isfinite(v) or v <= 0:
            return  # e.g. no edge pixel in the batch: do not bias the norm towards zero
        self.norm_sum += v * n
        self.norm_count += n
        self.norm.copy_((self.norm_sum / self.norm_count).clamp_min(1e-6))

    def reset_norm(self) -> None:
        self.norm.fill_(1.0)
        self.norm_sum.zero_()
        self.norm_count.zero_()

    def forward(self, pred: Dict[str, Tensor], gt: Dict[str, Tensor], normalize: bool = False) -> Tensor:
        loss = self.compute(pred, gt)
        return loss / self.norm[0] if normalize else loss


def _edges(gt: Dict[str, Tensor]) -> Tensor:
    edges = gt["gt_seg"][:, 1]
    if gt.get("gt_edge_mask") is not None:
        edges = edges * gt["gt_edge_mask"].to(edges.dtype)
    return edges


class SegLoss(FFLLossTerm):
    """``bce_coef * weighted BCE + dice_coef * Dice`` on the predicted channels."""

    def __init__(self, name: str = "seg", bce_coef: float = 1.0, dice_coef: float = 0.2) -> None:
        super().__init__(name)
        self.bce_coef = bce_coef
        self.dice_coef = dice_coef

    def compute(self, pred, gt):
        seg = pred["seg"]
        c = seg.shape[1]
        target = gt["gt_seg"][:, :c].to(seg.dtype)
        weights = gt.get("seg_loss_weights")
        # BCE on probabilities is not autocast-safe: compute it in float32.
        with torch.autocast(device_type=seg.device.type, enabled=False):
            p = seg.float().clamp(1e-6, 1 - 1e-6)
            t = target.float()
            wgt = None if weights is None else weights[:, :c].float()
            bce = F.binary_cross_entropy(p, t, weight=wgt, reduction="mean")
            dice = dice_loss(p, t).mean()
        return self.bce_coef * bce + self.dice_coef * dice


class CrossfieldAlignLoss(FFLLossTerm):
    """Align one frame direction with the GT tangent on edge pixels."""

    def __init__(self, name: str = "crossfield_align") -> None:
        super().__init__(name)

    def compute(self, pred, gt):
        cf = pred["crossfield"]
        err = framefield_align_error(cf[:, :2], cf[:, 2:], gt["gt_field"].to(cf.dtype), complex_dim=1)
        return torch.mean(err * _edges(gt))


class CrossfieldAlign90Loss(FFLLossTerm):
    """Align the other frame direction with the GT normal (edges minus vertices)."""

    def __init__(self, name: str = "crossfield_align90") -> None:
        super().__init__(name)

    def compute(self, pred, gt):
        cf = pred["crossfield"]
        z = gt["gt_field"].to(cf.dtype)
        z90 = torch.cat([-z[:, 1:2], z[:, 0:1]], dim=1)  # i * z
        mask = _edges(gt)
        if gt["gt_seg"].shape[1] >= 3:
            mask = (mask - gt["gt_seg"][:, 2]).clamp(0, 1)
        err = framefield_align_error(cf[:, :2], cf[:, 2:], z90, complex_dim=1)
        return torch.mean(err * mask)


class CrossfieldSmoothLoss(FFLLossTerm):
    """Laplacian smoothness of the coefficients away from edges."""

    def __init__(self, name: str = "crossfield_smooth") -> None:
        super().__init__(name)
        self.laplacian = LaplacianPenalty(4)

    def compute(self, pred, gt):
        cf = pred["crossfield"]
        inv = 1 - gt["gt_seg"][:, 1].to(cf.dtype)
        return torch.mean(self.laplacian(cf) * inv[:, None])


class SegCrossfieldLoss(FFLLossTerm):
    """Coupling: the frame field aligns with the gradient of a predicted seg channel."""

    def __init__(self, name: str, pred_channel: int) -> None:
        super().__init__(name)
        self.pred_channel = pred_channel

    def compute(self, pred, gt):
        cf = pred["crossfield"]
        grads_normed = pred["seg_grads_normed"][:, self.pred_channel]  # (B, 2, H, W)
        grad_norm = pred["seg_grad_norm"][:, self.pred_channel]
        err = framefield_align_error(cf[:, :2], cf[:, 2:], grads_normed.to(cf.dtype), complex_dim=1)
        # Do not back-propagate to the grad norm so that seg smoothness is not encouraged.
        return torch.mean(err * grad_norm.detach())


class SegEdgeInteriorLoss(FFLLossTerm):
    """Coupling: edge prob equals interior gradient norm (outside buildings / on boundaries)."""

    def __init__(self, name: str = "seg_edge_interior") -> None:
        super().__init__(name)

    def compute(self, pred, gt):
        interior = pred["seg"][:, 0]
        edge = pred["seg"][:, 1]
        grad_norm = pred["seg_grad_norm"][:, 0]
        raw = torch.abs(edge - grad_norm)
        # Paper Eq. (8). The released training code uses a cosine remapping.
        return torch.mean(raw * torch.maximum(1 - interior, grad_norm))


# ----------------------------------------------------------------------------- #
class FFLLoss(nn.Module):
    """Combined FFL objective (official ``build_combined_loss`` + ``MultiLoss``).

    Args:
        seg_channels: number of predicted seg channels (0 disables seg; 2 = interior+edge,
            3 adds vertex).
        compute_crossfield: whether a frame field is predicted.
        weights: per-term coefficient (float) or list interpolated over ``epoch_thresholds``
            (official schedule). Missing keys fall back to :data:`DEFAULT_LOSS_WEIGHTS`.
        seg_loss_params: see :data:`DEFAULT_SEG_LOSS_PARAMS` (+ optional ``class_freq``).
        normalize: divide each term by its running mean value (official behaviour).
        norm_batches: number of training batches used to estimate the norms.
    """

    def __init__(
        self,
        seg_channels: int = 2,
        compute_crossfield: bool = True,
        weights: Optional[Dict[str, Any]] = None,
        seg_loss_params: Optional[Dict[str, Any]] = None,
        normalize: bool = False,
        norm_batches: int = 100,
    ) -> None:
        super().__init__()
        w = dict(DEFAULT_LOSS_WEIGHTS)
        w.update(weights or {})
        self.epoch_thresholds = list(w.pop("epoch_thresholds"))
        self.seg_params = dict(DEFAULT_SEG_LOSS_PARAMS)
        self.seg_params.update(seg_loss_params or {})
        self.normalize = normalize
        self.norm_batches = int(norm_batches)
        self.register_buffer("norm_updates", torch.zeros((), dtype=torch.long))
        self.epoch: Optional[float] = None

        terms: List[FFLLossTerm] = []
        if seg_channels > 0:
            terms.append(SegLoss("seg", self.seg_params["bce_coef"], self.seg_params["dice_coef"]))
        if compute_crossfield:
            terms += [CrossfieldAlignLoss(), CrossfieldAlign90Loss(), CrossfieldSmoothLoss()]
        self.need_seg_grads = False
        if seg_channels > 0 and compute_crossfield:
            terms.append(SegCrossfieldLoss("seg_interior_crossfield", 0))
            if seg_channels >= 2:
                terms.append(SegCrossfieldLoss("seg_edge_crossfield", 1))
            self.need_seg_grads = True
        if seg_channels >= 2:
            terms.append(SegEdgeInteriorLoss())
            self.need_seg_grads = True
        self.terms = nn.ModuleList(terms)
        self.weights: Dict[str, Union[float, List[float]]] = {t.name: w.get(t.name, 0.0) for t in terms}

    # ------------------------------------------------------------------ #
    def set_epoch(self, epoch: Optional[float]) -> None:
        self.epoch = epoch

    def current_weight(self, name: str) -> float:
        wt = self.weights[name]
        if isinstance(wt, (list, tuple)):
            if self.epoch is None:  # schedule unknown: use the final (steady-state) value
                return float(wt[-1])
            return float(np.interp(self.epoch, self.epoch_thresholds[: len(wt)], wt))
        return float(wt)

    def prepare(self, pred: Dict[str, Tensor], batch: Dict[str, Any]) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Pre-processing shared by several terms (GT field, seg grads, BCE weights)."""
        gt: Dict[str, Tensor] = {"gt_seg": batch["gt_seg"].float()}
        if batch.get("gt_edge_mask") is not None:
            gt["gt_edge_mask"] = batch["gt_edge_mask"].float()
        if "crossfield" in pred and batch.get("gt_crossfield_angle") is not None:
            gt["gt_field"] = angle_to_complex(batch["gt_crossfield_angle"].float(), complex_dim=1)
        if "seg" in pred:
            sp = self.seg_params
            if sp.get("use_freq") or sp.get("use_dist") or sp.get("use_size"):
                c = pred["seg"].shape[1]
                gt["seg_loss_weights"] = compute_seg_loss_weights(
                    gt["gt_seg"][:, :c],
                    batch.get("gt_distances"),
                    batch.get("gt_sizes"),
                    bool(sp.get("use_freq")),
                    bool(sp.get("use_dist")),
                    bool(sp.get("use_size")),
                    float(sp["w0"]),
                    float(sp["sigma"]),
                    sp.get("class_freq"),
                )
            if self.need_seg_grads:
                grads = spatial_gradient(pred["seg"].float(), coord="ij")  # (B, C, 2, H, W)
                norm = grads.norm(dim=2)
                pred = dict(pred)
                pred["seg_grads"] = grads
                pred["seg_grad_norm"] = norm
                pred["seg_grads_normed"] = grads / (norm[:, :, None] + 1e-6)
        return pred, gt

    def raw_terms(self, pred, batch):
        pred, gt = self.prepare(pred, batch)
        for term in self.terms:
            if isinstance(term, (CrossfieldAlignLoss, CrossfieldAlign90Loss)) and "gt_field" not in gt:
                continue
            yield term, term.compute(pred, gt)

    def forward(self, pred: Dict[str, Tensor], batch: Dict[str, Any]) -> Dict[str, Tensor]:
        bs = int(batch["gt_seg"].shape[0])
        update = self.normalize and self.training and int(self.norm_updates) < self.norm_batches
        out: Dict[str, Tensor] = {}
        total = 0.0
        for term, raw in self.raw_terms(pred, batch):
            if update:
                term.update_norm(raw, bs)
            val = raw / term.norm[0] if self.normalize else raw
            out[term.name] = val
            total = total + self.current_weight(term.name) * val
        if update:
            self.norm_updates += 1
        if not torch.is_tensor(total):
            total = pred["seg"].sum() * 0.0 if "seg" in pred else pred["crossfield"].sum() * 0.0
        out["loss"] = total
        return out

    def reset_norm(self) -> None:
        self.norm_updates.zero_()
        for t in self.terms:
            t.reset_norm()


__all__ = [
    "DEFAULT_LOSS_WEIGHTS",
    "DEFAULT_SEG_LOSS_PARAMS",
    "dice_loss",
    "compute_seg_loss_weights",
    "FFLLossTerm",
    "SegLoss",
    "CrossfieldAlignLoss",
    "CrossfieldAlign90Loss",
    "CrossfieldSmoothLoss",
    "SegCrossfieldLoss",
    "SegEdgeInteriorLoss",
    "FFLLoss",
]
