"""Frame-field (cross-field) math of Frame Field Learning (Girard et al., CVPR 2021).

Representation
--------------
A frame field assigns to every pixel two unsigned, unordered directions ``{±u, ±v}``
(complex numbers). They are encoded by the coefficients of the polynomial

.. math::  f(z) = (z^2 - u^2)(z^2 - v^2) = z^4 + c_2 z^2 + c_0,
           \\qquad c_0 = u^2 v^2, \\quad c_2 = -(u^2 + v^2)

which is invariant to the sign and order of ``u`` and ``v``. Networks predict the four real
channels ``(Re c0, Im c0, Re c2, Im c2)``.

Complex convention ("ij", identical to the official implementation)
-------------------------------------------------------------------
A 2D direction ``(d_row, d_col)`` maps to the complex number ``z = d_row + i * d_col``. The
ground-truth tangent angle is therefore ``theta = arg(d_row + i d_col) mod pi``: a vertical
edge (along rows) has angle ``0`` and a horizontal edge has angle ``pi/2``. Keeping this
convention makes weights trained with the official code directly usable.

All torch functions accept a configurable ``complex_dim`` holding ``(real, imag)``.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


# ----------------------------------------------------------------------------- #
# Complex helpers on real tensors with a size-2 (real, imag) dimension
# ----------------------------------------------------------------------------- #
def complex_mul(a: Tensor, b: Tensor, complex_dim: int = -1) -> Tensor:
    ar, ai = a.select(complex_dim, 0), a.select(complex_dim, 1)
    br, bi = b.select(complex_dim, 0), b.select(complex_dim, 1)
    return torch.stack([ar * br - ai * bi, ar * bi + ai * br], dim=complex_dim)


def complex_abs_squared(t: Tensor, complex_dim: int = -1) -> Tensor:
    return t.select(complex_dim, 0) ** 2 + t.select(complex_dim, 1) ** 2


def complex_abs(t: Tensor, complex_dim: int = -1) -> Tensor:
    return torch.sqrt(complex_abs_squared(t, complex_dim))


def complex_arg(t: Tensor, complex_dim: int = -1) -> Tensor:
    return torch.atan2(t.select(complex_dim, 1), t.select(complex_dim, 0))


def complex_sqrt(t: Tensor, complex_dim: int = -1) -> Tensor:
    """Principal square root."""
    mag = torch.sqrt(complex_abs(t, complex_dim))
    arg = complex_arg(t, complex_dim) / 2
    return torch.stack([mag * torch.cos(arg), mag * torch.sin(arg)], dim=complex_dim)


def angle_to_complex(angle: Tensor, complex_dim: int = -1) -> Tensor:
    """``exp(i * angle)`` as a real tensor with a ``(cos, sin)`` dimension."""
    return torch.stack([torch.cos(angle), torch.sin(angle)], dim=complex_dim)


def direction_to_complex(d_row: Tensor, d_col: Tensor, complex_dim: int = -1) -> Tensor:
    """Map a direction given in (row, col) components to the "ij" complex convention."""
    return torch.stack([d_row, d_col], dim=complex_dim)


# ----------------------------------------------------------------------------- #
# (u, v) <-> (c0, c2)
# ----------------------------------------------------------------------------- #
def uv_to_c0c2(u: Tensor, v: Tensor, complex_dim: int = -1) -> Tuple[Tensor, Tensor]:
    """``c0 = u^2 v^2``, ``c2 = -(u^2 + v^2)`` for complex ``u``, ``v``."""
    u2 = complex_mul(u, u, complex_dim)
    v2 = complex_mul(v, v, complex_dim)
    return complex_mul(u2, v2, complex_dim), -(u2 + v2)


def angles_to_c0c2(theta_u: Tensor, theta_v: Tensor = None, dim: int = 1) -> Tensor:
    """Frame field coefficients from direction angles.

    ``theta_v`` defaults to ``theta_u + pi/2`` (orthogonal cross-field). Returns a tensor with
    4 channels ``(Re c0, Im c0, Re c2, Im c2)`` inserted at ``dim``.
    """
    if theta_v is None:
        theta_v = theta_u + math.pi / 2
    c0, c2 = uv_to_c0c2(angle_to_complex(theta_u, -1), angle_to_complex(theta_v, -1), -1)
    out = torch.cat([c0, c2], dim=-1)  # (..., 4)
    return out.movedim(-1, dim)


def c0c2_to_uv(c0c2: Tensor, dim: int = 1) -> Tensor:
    """Recover the two directions ``u`` and ``v`` from the 4 coefficient channels.

    Args:
        c0c2: tensor with 4 channels ``(Re c0, Im c0, Re c2, Im c2)`` at ``dim``
            (e.g. ``[B, 4, H, W]`` with ``dim=1`` or ``[N, 4]`` with ``dim=-1``).
    Returns:
        Tensor where ``dim`` is replaced by two dims ``('uv': 2, 'complex': 2)``, e.g.
        ``[B, 2, 2, H, W]``. Each direction is defined up to sign.
    """
    dim = dim % c0c2.dim()
    c0 = c0c2.narrow(dim, 0, 2)
    c2 = c0c2.narrow(dim, 2, 2)
    disc = complex_sqrt(complex_mul(c2, c2, dim) - 4 * c0, dim)
    u2 = -(c2 + disc) / 2
    v2 = -(c2 - disc) / 2
    uv2 = torch.stack([u2, v2], dim=dim)  # complex dim moved to dim + 1
    return complex_sqrt(uv2, dim + 1)


def framefield_align_error(c0: Tensor, c2: Tensor, z: Tensor, complex_dim: int = -1) -> Tensor:
    """``|f(z)|^2 = |z^4 + c2 z^2 + c0|^2`` – zero iff ``z`` is one of ``±u, ±v``."""
    if not (c0.shape == c2.shape == z.shape):
        raise ValueError(f"Shape mismatch: c0 {tuple(c0.shape)}, c2 {tuple(c2.shape)}, z {tuple(z.shape)}")
    z2 = complex_mul(z, z, complex_dim)
    z4 = complex_mul(z2, z2, complex_dim)
    f = z4 + complex_mul(c2, z2, complex_dim) + c0
    return complex_abs_squared(f, complex_dim)


def compute_closest_in_uv(directions: Tensor, uv: Tensor) -> Tensor:
    """Index (0 for ``u``, 1 for ``v``) of the frame direction most aligned with each direction.

    Args:
        directions: ``[N, 2]`` complex ("ij") directions.
        uv: ``[N, 2, 2]`` (``'uv'``, ``'complex'``).
    """
    uv_norm = torch.linalg.norm(uv, dim=2).clamp_min(1e-12)
    dots = torch.abs(torch.sum(uv * directions[:, None, :], dim=2)) / uv_norm
    return torch.argmax(dots, dim=1)


# ----------------------------------------------------------------------------- #
# Filters
# ----------------------------------------------------------------------------- #
class LaplacianPenalty:
    """``|Laplacian(x)|`` with the 3x3 isotropic kernel used by the official smoothness loss."""

    def __init__(self, channels: int) -> None:
        self.channels = channels
        k = torch.tensor([[0.5, 1.0, 0.5], [1.0, -6.0, 1.0], [0.5, 1.0, 0.5]]) / 12
        self.kernel = k[None, None].expand(channels, 1, 3, 3).contiguous()

    def __call__(self, x: Tensor) -> Tensor:
        k = self.kernel.to(device=x.device, dtype=x.dtype)
        return torch.abs(F.conv2d(x, k, padding=1, groups=self.channels))


def spatial_gradient(x: Tensor, coord: str = "ij") -> Tensor:
    """Normalised Scharr gradient (kornia style, replicate padding), scaled by 2.

    For an ideal unit step the gradient norm is ``1``. Returns ``[B, C, 2, H, W]`` with
    components ``(d/drow, d/dcol)`` for ``coord="ij"`` or ``(d/dx, d/dy)`` for ``"xy"``.
    """
    b, c, h, w = x.shape
    kx = torch.tensor([[-47.0, 0.0, 47.0], [-162.0, 0.0, 162.0], [-47.0, 0.0, 47.0]], device=x.device, dtype=x.dtype)
    kx = kx / kx.abs().sum()
    ky = kx.t()
    kernel = torch.stack([ky, kx] if coord == "ij" else [kx, ky])[:, None]  # [2, 1, 3, 3]
    xp = F.pad(x.reshape(b * c, 1, h, w), [1, 1, 1, 1], mode="replicate")
    return 2.0 * F.conv2d(xp, kernel).view(b, c, 2, h, w)


# ----------------------------------------------------------------------------- #
# NumPy helpers used by the polygonizers
# ----------------------------------------------------------------------------- #
def c0c2_to_uv_numpy(crossfield: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``crossfield [4, H, W]`` → complex arrays ``u, v`` of shape ``[H, W]`` ("ij" convention)."""
    c0 = crossfield[0] + 1j * crossfield[1]
    c2 = crossfield[2] + 1j * crossfield[3]
    disc = np.sqrt(c2 * c2 - 4 * c0)
    u = np.sqrt(-(c2 + disc) / 2)
    v = np.sqrt(-(c2 - disc) / 2)
    return u, v


def detect_corners(polylines: Sequence[np.ndarray], u: np.ndarray, v: np.ndarray) -> List[np.ndarray]:
    """Frame-field corner detection (port of ``frame_field_utils.detect_corners``).

    A vertex is a corner when its incoming and outgoing edges are aligned with different
    frame directions (one with ``±u`` and the other with ``±v``). Polylines are ``[N, 2]``
    arrays in ``(row, col)`` index coordinates of ``u``/``v``; closed polylines repeat the first
    vertex at the end. Open polylines always have corners at both endpoints.
    """
    h, w = u.shape

    def direction_score(ij: np.ndarray, edges: np.ndarray, field: np.ndarray) -> np.ndarray:
        values = field[ij[:, 0], ij[:, 1]]
        mag = np.abs(values)
        mag = np.where(mag > 1e-12, mag, 1.0)
        return np.abs(edges[:, 0] * values.real + edges[:, 1] * values.imag) / mag

    def is_corner(points: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if points.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        ij = np.round(points).astype(np.int64)
        ij[:, 0] = np.clip(ij[:, 0], 0, h - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, w - 1)
        left_u = direction_score(ij, left, u) > direction_score(ij, left, v)
        right_u = direction_score(ij, right, u) > direction_score(ij, right, v)
        return np.logical_xor(left_u, right_u)

    masks: List[np.ndarray] = []
    for pl in polylines:
        pl = np.asarray(pl, dtype=np.float64)
        mask = np.zeros(pl.shape[0], dtype=bool)
        if pl.shape[0] < 3:
            mask[:] = True
        elif np.max(np.abs(pl[0] - pl[-1])) < 1e-6:  # closed
            left = np.concatenate([pl[-2:-1] - pl[-1:], pl[:-2] - pl[1:-1]], axis=0)
            right = pl[1:] - pl[:-1]
            mask[:-1] = is_corner(pl[:-1], left, right)
            mask[-1] = mask[0]
        else:  # open
            mask[0] = mask[-1] = True
            left = pl[:-2] - pl[1:-1]
            right = pl[2:] - pl[1:-1]
            mask[1:-1] = is_corner(pl[1:-1], left, right)
        masks.append(mask)
    return masks


__all__ = [
    "complex_mul",
    "complex_abs",
    "complex_abs_squared",
    "complex_arg",
    "complex_sqrt",
    "angle_to_complex",
    "direction_to_complex",
    "uv_to_c0c2",
    "angles_to_c0c2",
    "c0c2_to_uv",
    "framefield_align_error",
    "compute_closest_in_uv",
    "LaplacianPenalty",
    "spatial_gradient",
    "c0c2_to_uv_numpy",
    "detect_corners",
]
