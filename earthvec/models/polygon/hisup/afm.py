"""Attraction Field Map (AFM) -- pure NumPy port of HiSup's CUDA ``afm_op``.

For every pixel ``(px, py) = (w, h)`` of an ``H x W`` grid and every line segment
``(x1, y1, x2, y2)`` (in the same grid units), the official kernel computes the projection of
the pixel onto the segment

    t  = clip(((px - x1) * dx + (py - y1) * dy) / (dx^2 + dy^2 + 1e-6), 0, 1)
    ax = x1 + t * dx - px,  ay = y1 + t * dy - py

keeps the segment with the smallest ``ax^2 + ay^2`` (first one on ties) and encodes

    afm_x = -sgn(ax) * log(|ax| / W + 1e-6),  afm_y = -sgn(ay) * log(|ay| / H + 1e-6)

with ``sgn(v) = 1 if v > 0 else -1``. Note that the official kernel samples the pixel at its
integer index (``px = w``), i.e. at the pixel *corner* in EarthVec's convention; ``pixel_offset``
(default ``0.0`` = official) shifts the sampling point (use ``0.5`` for pixel centres).

All arithmetic is done in ``float32`` in the same operation order as the CUDA kernel so that
the vectorised implementation is bit-compatible with :func:`afm_bruteforce`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

_F = np.float32


def _encode(ax: np.ndarray, ay: np.ndarray, height: int, width: int, mode: str = "official") -> np.ndarray:
    """Encode raw offsets into the 2-channel AFM."""
    if mode == "official":
        sx = np.where(ax > 0, _F(1.0), _F(-1.0)).astype(_F)
        sy = np.where(ay > 0, _F(1.0), _F(-1.0)).astype(_F)
        fx = -sx * np.log(np.abs(ax / _F(width)) + _F(1e-6)).astype(_F)
        fy = -sy * np.log(np.abs(ay / _F(height)) + _F(1e-6)).astype(_F)
    elif mode == "linear":  # plain normalised offsets in [-1, 1]
        fx, fy = ax / _F(width), ay / _F(height)
    else:
        raise ValueError(f"Unknown AFM mode {mode!r}")
    return np.stack([fx, fy]).astype(_F)


def afm_offsets(
    lines: np.ndarray,
    height: int,
    width: int,
    pixel_offset: float = 0.0,
    max_elements: int = 1 << 22,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised nearest-segment projection.

    Args:
        lines: ``(M, 4)`` segments ``x1, y1, x2, y2`` in grid units.
        height, width: grid size.
        pixel_offset: added to the integer pixel index to obtain the sampling point.
        max_elements: chunk size bound (pixels x segments) to cap memory.

    Returns:
        ``ax, ay`` (``float32[H, W]``) offsets from the sampling point to its projection, and
        ``label`` (``int32[H, W]``) index of the nearest segment (``-1`` when ``M == 0``).
    """
    lines = np.asarray(lines, dtype=_F).reshape(-1, 4)
    n = height * width
    ax = np.zeros(n, _F)
    ay = np.zeros(n, _F)
    label = np.full(n, -1, np.int32)
    m = lines.shape[0]
    if m == 0 or n == 0:
        return ax.reshape(height, width), ay.reshape(height, width), label.reshape(height, width)
    x1, y1, x2, y2 = (lines[:, i][None, :] for i in range(4))
    dx = x2 - x1
    dy = y2 - y1
    norm2 = dx * dx + dy * dy
    denom = norm2 + _F(1e-6)
    idx = np.arange(n)
    pxs = (idx % width).astype(_F) + _F(pixel_offset)
    pys = (idx // width).astype(_F) + _F(pixel_offset)
    chunk = max(1, int(max_elements) // m)
    for s in range(0, n, chunk):
        px = pxs[s : s + chunk, None]
        py = pys[s : s + chunk, None]
        t = ((px - x1) * dx + (py - y1) * dy) / denom
        t = np.where(t < _F(1.0), t, _F(1.0))
        t = np.where(t > _F(0.0), t, _F(0.0))
        cx = x1 + t * (x2 - x1) - px
        cy = y1 + t * (y2 - y1) - py
        dis = cx * cx + cy * cy
        best = np.argmin(dis, axis=1)
        rows = np.arange(best.shape[0])
        ax[s : s + chunk] = cx[rows, best]
        ay[s : s + chunk] = cy[rows, best]
        label[s : s + chunk] = best
    return ax.reshape(height, width), ay.reshape(height, width), label.reshape(height, width)


def compute_afm(
    lines: np.ndarray,
    height: int,
    width: int,
    pixel_offset: float = 0.0,
    mode: str = "official",
    max_elements: int = 1 << 22,
) -> Tuple[np.ndarray, np.ndarray]:
    """Attraction field map ``float32[2, H, W]`` and nearest-segment label ``int32[H, W]``.

    Matches HiSup's ``afm(lines, shape_info, H, W)`` for a single image (``shape_info`` equal
    to the grid size). Without segments the AFM is all zeros (as in the official encoder).
    """
    lines = np.asarray(lines, dtype=_F).reshape(-1, 4)
    if lines.shape[0] == 0:
        return np.zeros((2, height, width), _F), np.full((height, width), -1, np.int32)
    ax, ay, label = afm_offsets(lines, height, width, pixel_offset, max_elements)
    return _encode(ax, ay, height, width, mode), label


def afm_bruteforce(
    lines: np.ndarray, height: int, width: int, pixel_offset: float = 0.0, mode: str = "official"
) -> Tuple[np.ndarray, np.ndarray]:
    """Slow per-pixel reference (a literal transcription of the CUDA kernel). Tests only."""
    lines = np.asarray(lines, dtype=_F).reshape(-1, 4)
    afm = np.zeros((2, height, width), _F)
    label = np.full((height, width), -1, np.int32)
    if lines.shape[0] == 0:
        return afm, label
    axm = np.zeros((height, width), _F)
    aym = np.zeros((height, width), _F)
    for h in range(height):
        for w in range(width):
            px = _F(w) + _F(pixel_offset)
            py = _F(h) + _F(pixel_offset)
            min_dis = _F(1e30)
            for i in range(lines.shape[0]):
                x1, y1, x2, y2 = lines[i]
                dx = x2 - x1
                dy = y2 - y1
                norm2 = dx * dx + dy * dy
                t = ((px - x1) * dx + (py - y1) * dy) / (norm2 + _F(1e-6))
                t = t if t < _F(1.0) else _F(1.0)
                t = t if t > _F(0.0) else _F(0.0)
                ax = x1 + t * (x2 - x1) - px
                ay = y1 + t * (y2 - y1) - py
                dis = ax * ax + ay * ay
                if dis < min_dis:
                    min_dis = dis
                    axm[h, w], aym[h, w] = ax, ay
                    label[h, w] = i
    return _encode(axm, aym, height, width, mode), label


__all__ = ["afm_offsets", "compute_afm", "afm_bruteforce"]
