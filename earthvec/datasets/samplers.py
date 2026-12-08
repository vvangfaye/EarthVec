"""Samplers yielding geographic :class:`BoundingBox` queries for :class:`GeoDataset` objects."""

from __future__ import annotations

import math
import random
from typing import Iterator, List, Optional

from earthvec.core.structures import BoundingBox

from .base import GeoDataset


class RandomGeoSampler:
    """Uniformly sample ``length`` square windows of ``size`` pixels inside the dataset regions.

    Regions are chosen with probability proportional to their area.
    """

    def __init__(self, dataset: GeoDataset, size: int, length: int, seed: Optional[int] = None) -> None:
        self.dataset = dataset
        self.size_geo = size * dataset.res
        self.length = int(length)
        self.regions = [r for r in dataset.regions() if r.width >= self.size_geo and r.height >= self.size_geo]
        if not self.regions:
            self.regions = dataset.regions()
        self.weights = [max(r.area, 1e-12) for r in self.regions]
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[BoundingBox]:
        for _ in range(self.length):
            r = self.rng.choices(self.regions, weights=self.weights, k=1)[0]
            s = self.size_geo
            x0 = self.rng.uniform(r.minx, max(r.minx, r.maxx - s))
            y0 = self.rng.uniform(r.miny, max(r.miny, r.maxy - s))
            yield BoundingBox(x0, y0, x0 + s, y0 + s)

    def __len__(self) -> int:
        return self.length


class GridGeoSampler:
    """Regular grid of ``size``-pixel windows with ``stride`` pixels over every region."""

    def __init__(self, dataset: GeoDataset, size: int, stride: Optional[int] = None) -> None:
        self.dataset = dataset
        self.size_geo = size * dataset.res
        self.stride_geo = (stride or size) * dataset.res
        self.queries: List[BoundingBox] = []
        for r in dataset.regions():
            nx = max(1, math.ceil((r.width - self.size_geo) / self.stride_geo) + 1) if r.width > self.size_geo else 1
            ny = max(1, math.ceil((r.height - self.size_geo) / self.stride_geo) + 1) if r.height > self.size_geo else 1
            for j in range(ny):
                for i in range(nx):
                    x0 = min(r.minx + i * self.stride_geo, max(r.minx, r.maxx - self.size_geo))
                    y1 = max(r.maxy - j * self.stride_geo, min(r.maxy, r.miny + self.size_geo))
                    self.queries.append(BoundingBox(x0, y1 - self.size_geo, x0 + self.size_geo, y1))

    def __iter__(self) -> Iterator[BoundingBox]:
        return iter(self.queries)

    def __len__(self) -> int:
        return len(self.queries)


__all__ = ["RandomGeoSampler", "GridGeoSampler"]
