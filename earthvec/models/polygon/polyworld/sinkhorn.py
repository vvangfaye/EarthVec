"""Differentiable Sinkhorn-Knopp normalization in log-space for PolyWorld."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def log_sinkhorn(
    log_alpha: Tensor,
    n_iters: int = 20,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Differentiable log-space Sinkhorn-Knopp normalization.

    Alternates row and column log-softmax normalization on ``log_alpha`` of shape
    ``[B, K, K]`` (or ``[K, K]``) so that ``exp(out)`` approaches a doubly-stochastic
    permutation matrix whose rows and columns sum to ``1``.

    Args:
        log_alpha: Unnormalized log-affinity score matrix of shape ``[..., K, K]``.
        n_iters: Number of Sinkhorn row/column normalization iterations.
        mask: Optional validity mask of shape ``[..., K]`` (truthy for valid vertices,
            falsy for padded slots). Padded slots are forced to self-loops with unit
            diagonal probability while valid vertices compete only among themselves.

    Returns:
        Log doubly-stochastic matrix with the same shape and dtype as ``log_alpha``.
    """
    if log_alpha.ndim < 2 or log_alpha.shape[-1] != log_alpha.shape[-2]:
        raise ValueError("Sinkhorn requires square affinity matrices")
    if n_iters < 1:
        raise ValueError("n_iters must be positive")
    if log_alpha.shape[-1] == 0:
        return log_alpha

    orig_dtype = log_alpha.dtype
    z = log_alpha if orig_dtype == torch.float64 else log_alpha.float()

    if mask is not None:
        valid = mask.bool()
        k = z.shape[-1]
        eye = torch.eye(k, dtype=torch.bool, device=z.device)
        both_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        off_invalid = (~both_valid) & (~eye)
        diag_invalid = (~valid.unsqueeze(-1)) & eye
        z = z.masked_fill(off_invalid, -torch.inf).masked_fill(diag_invalid, 0.0)

    for _ in range(int(n_iters)):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)

    return z.to(orig_dtype)


def sinkhorn(
    log_alpha: Tensor,
    n_iters: int = 20,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Return ``exp(log_sinkhorn(log_alpha, n_iters, mask))``."""
    return log_sinkhorn(log_alpha, n_iters=n_iters, mask=mask).exp()


__all__ = ["log_sinkhorn", "sinkhorn"]
