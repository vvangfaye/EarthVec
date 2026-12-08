"""Sliding-window tiling of large rasters, with optional multi-scale context windows.

``TileGrid`` partitions an ``H x W`` raster into overlapping tiles. Each tile also owns a
non-overlapping *core* region; the union of all cores is exactly the raster extent. Stitchers
use cores to decide which tile is responsible for objects that cross tile borders.

For context-aware models such as HoliTracer, ``context_windows`` returns, for each scale
factor ``f``, a window of size ``f * tile_size`` centred on the tile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

from earthvec.core.structures import BoundingBox


@dataclass(frozen=True)
class Tile:
    index: int
    row: int
    col: int
    col_off: int
    row_off: int
    width: int
    height: int
    core: BoundingBox  # global pixel coordinates

    @property
    def bounds(self) -> BoundingBox:
        return BoundingBox(self.col_off, self.row_off, self.col_off + self.width, self.row_off + self.height)

    @property
    def window(self) -> Tuple[int, int, int, int]:
        return self.col_off, self.row_off, self.width, self.height

    def touches_tile_edge(self, box: BoundingBox, margin: float = 1.0) -> bool:
        """Whether ``box`` (global px) touches this tile's border (i.e. may be truncated)."""
        b = self.bounds
        return (
            box.minx <= b.minx + margin
            or box.miny <= b.miny + margin
            or box.maxx >= b.maxx - margin
            or box.maxy >= b.maxy - margin
        )


def _starts(length: int, size: int, stride: int) -> List[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def _cores(starts: Sequence[int], size: int, length: int) -> List[Tuple[float, float]]:
    cores = []
    n = len(starts)
    for i, s in enumerate(starts):
        lo = 0.0 if i == 0 else (s + starts[i - 1] + size) / 2.0
        hi = float(length) if i == n - 1 else (starts[i + 1] + s + size) / 2.0
        cores.append((lo, min(hi, float(length))))
    return cores


class TileGrid:
    """Regular overlapping tile grid over an ``height x width`` raster."""

    def __init__(
        self,
        height: int,
        width: int,
        tile_size: int = 512,
        overlap: int = 64,
        multiscale_factors: Optional[Sequence[int]] = None,
    ) -> None:
        if overlap >= tile_size:
            raise ValueError("overlap must be smaller than tile_size")
        self.height, self.width = int(height), int(width)
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.stride = self.tile_size - self.overlap
        self.multiscale_factors = tuple(multiscale_factors) if multiscale_factors else None

        rs = _starts(self.height, self.tile_size, self.stride)
        cs = _starts(self.width, self.tile_size, self.stride)
        rc = _cores(rs, self.tile_size, self.height)
        cc = _cores(cs, self.tile_size, self.width)
        self.tiles: List[Tile] = []
        for i, (r, (ry0, ry1)) in enumerate(zip(rs, rc)):
            for j, (c, (cx0, cx1)) in enumerate(zip(cs, cc)):
                self.tiles.append(
                    Tile(
                        index=len(self.tiles),
                        row=i,
                        col=j,
                        col_off=c,
                        row_off=r,
                        width=self.tile_size,
                        height=self.tile_size,
                        core=BoundingBox(cx0, ry0, cx1, ry1),
                    )
                )
        self.n_rows, self.n_cols = len(rs), len(cs)

    def __len__(self) -> int:
        return len(self.tiles)

    def __iter__(self) -> Iterator[Tile]:
        return iter(self.tiles)

    def __getitem__(self, i: int) -> Tile:
        return self.tiles[i]

    def context_windows(self, tile: Tile) -> List[Tuple[int, int, int]]:
        """``[(col_off, row_off, size), ...]`` for each multi-scale factor (centred on the tile)."""
        factors = self.multiscale_factors or (1,)
        out = []
        for f in factors:
            size = int(f * self.tile_size)
            pad = (size - self.tile_size) // 2
            out.append((tile.col_off - pad, tile.row_off - pad, size))
        return out

    def owner_of(self, x: float, y: float) -> Tile:
        """The tile whose core contains global pixel ``(x, y)``."""
        for t in self.tiles:
            c = t.core
            if c.minx <= x < c.maxx and c.miny <= y < c.maxy:
                return t
        # point on the far border
        return min(self.tiles, key=lambda t: abs(t.core.maxx - x) + abs(t.core.maxy - y))

    def __repr__(self) -> str:
        return (
            f"TileGrid({self.height}x{self.width}, tile={self.tile_size}, overlap={self.overlap}, "
            f"tiles={len(self)} [{self.n_rows}x{self.n_cols}], multiscale={self.multiscale_factors})"
        )


__all__ = ["Tile", "TileGrid"]
