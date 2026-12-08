"""HiSup hierarchical-supervision losses (ported from ``hisup/detector.py``)."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

#: Official CrowdAI / Inria loss weights (``MODEL.LOSS_WEIGHTS``).
DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "loss_jloc": 8.0,
    "loss_joff": 0.25,
    "loss_mask": 1.0,
    "loss_afm": 0.1,
    "loss_remask": 1.0,
}


def sigmoid_l1_loss(logits: Tensor, targets: Tensor, offset: float = 0.0, mask: Optional[Tensor] = None) -> Tensor:
    """``|sigmoid(x) + offset - y|`` averaged, re-weighted to junction pixels when ``mask`` given.

    ``mask`` is the ``jloc`` label map ``[B, 1, H, W]``; pixels with label 1/2 get weight
    ``1 / mean(t)`` per image (0 elsewhere), exactly as the official implementation.
    """
    loss = torch.abs(torch.sigmoid(logits) + offset - targets)
    if mask is not None:
        t = ((mask == 1) | (mask == 2)).float()
        w = t.mean(3, True).mean(2, True)
        w = torch.where(w == 0, torch.ones_like(w), w)
        loss = loss * (t / w)
    return loss.mean()


def hisup_losses(outputs: Mapping[str, Tensor], targets: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    """Unweighted HiSup loss terms.

    ``outputs``: ``mask_logits``, ``remask_logits`` ``[B,2,h,w]``, ``jloc_logits`` ``[B,3,h,w]``,
    ``joff`` (raw) and ``afm`` ``[B,2,h,w]``. ``targets``: ``mask`` / ``jloc`` (long ``[B,h,w]``),
    ``joff`` / ``afmap`` (``[B,2,h,w]``).
    """
    mask = targets["mask"].long()
    jloc = targets["jloc"].long()
    if mask.ndim == 4:
        mask = mask[:, 0]
    if jloc.ndim == 4:
        jloc = jloc[:, 0]
    return {
        "loss_jloc": F.cross_entropy(outputs["jloc_logits"], jloc),
        "loss_joff": sigmoid_l1_loss(outputs["joff"], targets["joff"].float(), -0.5, jloc[:, None]),
        "loss_mask": F.cross_entropy(outputs["mask_logits"], mask),
        "loss_afm": F.l1_loss(outputs["afm"], targets["afmap"].float()),
        "loss_remask": F.cross_entropy(outputs["remask_logits"], mask),
    }


def weighted_total(losses: Mapping[str, Tensor], weights: Mapping[str, float]) -> Tensor:
    """``sum_k w_k * loss_k`` over the keys present in ``weights``."""
    total = None
    for k, w in weights.items():
        if k in losses:
            term = losses[k] * float(w)
            total = term if total is None else total + term
    assert total is not None, "no loss term matched the weights"
    return total


__all__ = ["DEFAULT_LOSS_WEIGHTS", "sigmoid_l1_loss", "hisup_losses", "weighted_total"]
