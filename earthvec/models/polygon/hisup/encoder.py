"""HiSup target encoder: polygons -> ``mask``, ``jloc``, ``joff``, ``afmap`` at the target stride.

Port of ``hisup/dataset/train_dataset.py`` + ``hisup/encoder.py``:

* every polygon vertex is a junction; exterior vertices on the convex hull of the exterior are
  *convex* (label 2), all other vertices (incl. hole vertices) are *concave* (label 1);
* ``jloc[yint, xint] = tag`` and ``joff = (x - xint - 0.5, y - yint - 0.5)`` with the junction
  coordinates scaled to the target grid (EarthVec's corner convention == HiSup's convention);
* ``afmap`` is the attraction field map of all polygon edges (see :mod:`.afm`).

Differences to the official code: polygon edges are built per ring (the official dataset
closes the edge loop over the concatenation of all rings of an instance, which spuriously links
the exterior to the holes), and the mask is rasterised directly at the target resolution
(pixel-centre-in-polygon) instead of resizing a full-resolution COCO mask.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from shapely.geometry import MultiPolygon, Polygon

from earthvec.core.registry import ENCODERS
from earthvec.core.structures import VectorCollection
from earthvec.datasets.encoders import TargetEncoder
from earthvec.postprocess.polygonize import rasterize_polygons

from .afm import compute_afm


def polygon_junctions(poly: Polygon, width: float, height: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Junctions and tags per ring of ``poly`` (input pixel coordinates, clipped to the image).

    Returns a list of ``(points (N, 2), tags (N,))``: exterior first, then holes. Degenerate
    exteriors (zero area) yield an empty list, as in the official dataset.
    """
    rings: List[Tuple[np.ndarray, np.ndarray]] = []
    ext = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1].copy()
    if len(ext) < 3:
        return rings
    ext[:, 0] = np.clip(ext[:, 0], 0, width - 1e-4)
    ext[:, 1] = np.clip(ext[:, 1], 0, height - 1e-4)
    p = Polygon(ext)
    if not p.area > 0:
        return rings
    hull = p.convex_hull
    tags = np.ones(len(ext), dtype=np.int64)
    if isinstance(hull, Polygon):
        hull_pts = np.asarray(hull.exterior.coords)
        is_convex = (ext[:, None, :] == hull_pts[None, :, :]).all(-1).any(-1)
        tags[is_convex] = 2
    rings.append((ext, tags))
    for interior in poly.interiors:
        pts = np.asarray(interior.coords, dtype=np.float64)[:-1].copy()
        if len(pts) < 3:
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1e-4)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1e-4)
        rings.append((pts, np.ones(len(pts), dtype=np.int64)))
    return rings


@ENCODERS.register("hisup")
class HiSupEncoder(TargetEncoder):
    """Encode polygons into HiSup training targets.

    Args:
        target_stride: input-to-target downsampling factor (official: 512 -> 128 = 4).
        afm_pixel_offset: AFM sampling offset within a target pixel (``0.0`` = official corner
            sampling, ``0.5`` = pixel centres).
        afm_mode: ``"official"`` log encoding or ``"linear"`` normalised offsets.
        max_elements: chunk bound of the vectorised AFM.

    Output (``h = ceil(H / stride)``, ``w = ceil(W / stride)``): ``mask`` ``long[h, w]``,
    ``jloc`` ``long[h, w]`` (0 bg / 1 concave / 2 convex), ``joff`` ``float[2, h, w]``,
    ``afmap`` ``float[2, h, w]``.
    """

    def __init__(
        self,
        target_stride: int = 4,
        afm_pixel_offset: float = 0.0,
        afm_mode: str = "official",
        max_elements: int = 1 << 22,
    ) -> None:
        self.target_stride = int(target_stride)
        self.afm_pixel_offset = float(afm_pixel_offset)
        self.afm_mode = afm_mode
        self.max_elements = int(max_elements)

    def target_size(self, height: int, width: int) -> Tuple[int, int]:
        s = self.target_stride
        return int(math.ceil(height / s)), int(math.ceil(width / s))

    def encode_numpy(self, polygons: List[Polygon], height: int, width: int) -> Dict[str, np.ndarray]:
        """NumPy version of :meth:`encode` taking a list of pixel-space shapely polygons."""
        th, tw = self.target_size(height, width)
        s = float(self.target_stride)
        juncs: List[np.ndarray] = []
        tags: List[np.ndarray] = []
        lines: List[np.ndarray] = []
        scaled: List[Polygon] = []
        for geom in polygons:
            parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
            for poly in parts:
                if not isinstance(poly, Polygon) or poly.is_empty:
                    continue
                rings = polygon_junctions(poly, width, height)
                if not rings:
                    continue
                scaled_rings = []
                for pts, tg in rings:
                    q = pts / s
                    q[:, 0] = np.clip(q[:, 0], 0, tw - 1e-4)
                    q[:, 1] = np.clip(q[:, 1], 0, th - 1e-4)
                    juncs.append(q)
                    tags.append(tg)
                    lines.append(np.concatenate([q, np.roll(q, -1, axis=0)], axis=1))
                    scaled_rings.append(q)
                scaled.append(Polygon(scaled_rings[0], scaled_rings[1:]))

        jloc = np.zeros((th, tw), np.int64)
        joff = np.zeros((2, th, tw), np.float32)
        if juncs:
            j = np.concatenate(juncs).astype(np.float32)
            t = np.concatenate(tags)
            xint = j[:, 0].astype(np.int64)
            yint = j[:, 1].astype(np.int64)
            jloc[yint, xint] = t
            joff[0, yint, xint] = j[:, 0] - xint.astype(np.float32) - 0.5
            joff[1, yint, xint] = j[:, 1] - yint.astype(np.float32) - 0.5
            seg = np.concatenate(lines).astype(np.float32)
        else:
            seg = np.zeros((0, 4), np.float32)
        afmap, _ = compute_afm(seg, th, tw, self.afm_pixel_offset, self.afm_mode, self.max_elements)
        mask = rasterize_polygons(scaled, th, tw).astype(np.int64) if scaled else np.zeros((th, tw), np.int64)
        return {"mask": mask, "jloc": jloc, "joff": joff, "afmap": afmap}

    def encode(self, vectors: VectorCollection, height: int, width: int) -> Dict[str, torch.Tensor]:
        polys = vectors.polygons().geometries if len(vectors) else []
        out = self.encode_numpy(list(polys), height, width)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


__all__ = ["HiSupEncoder", "polygon_junctions"]
