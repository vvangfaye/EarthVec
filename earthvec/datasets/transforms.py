"""Synchronised image + vector augmentations.

Transforms operate on a *raw* sample dict before normalisation::

    {"image": np.ndarray[H, W, C], "vectors": VectorCollection (pixel), "meta": GeoMeta, ...}

Every geometric transform updates the vector coordinates consistently with the image, so
polygons, lines and graphs stay aligned. :class:`ToTensor` normalises the image and converts
it to ``FloatTensor[C, H, W]`` (or ``[S, C, H, W]`` for multi-scale context stacks).
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from earthvec.core.registry import TRANSFORMS
from earthvec.core.structures import BoundingBox, VectorCollection
from earthvec.geo.raster import normalize_image

Sample = Dict[str, Any]


def _hw(sample: Sample) -> Tuple[int, int]:
    img = sample["image"]
    return (img.shape[1], img.shape[2]) if img.ndim == 4 else (img.shape[0], img.shape[1])


def _apply_img(sample: Sample, fn: Callable[[np.ndarray], np.ndarray]) -> None:
    img = sample["image"]
    if img.ndim == 4:  # [S, H, W, C] context stack
        sample["image"] = np.stack([fn(x) for x in img], axis=0)
    else:
        sample["image"] = fn(img)


def _map_vectors(sample: Sample, fn: Callable[[np.ndarray], np.ndarray]) -> None:
    vc: Optional[VectorCollection] = sample.get("vectors")
    if vc is not None and len(vc):
        sample["vectors"] = vc.map_coords(fn)


def _clip_vectors(sample: Sample, h: int, w: int) -> None:
    vc: Optional[VectorCollection] = sample.get("vectors")
    if vc is not None and len(vc):
        sample["vectors"] = vc.clip(BoundingBox(0, 0, w, h))


class Compose:
    def __init__(self, transforms: Sequence[Callable[[Sample], Sample]]) -> None:
        self.transforms = list(transforms)

    def __call__(self, sample: Sample) -> Sample:
        for t in self.transforms:
            sample = t(sample)
        return sample

    def __repr__(self) -> str:
        return f"Compose({self.transforms})"


@TRANSFORMS.register("random_flip")
class RandomFlip:
    """Random horizontal and/or vertical flip."""

    def __init__(self, horizontal: float = 0.5, vertical: float = 0.5) -> None:
        self.ph, self.pv = horizontal, vertical

    def __call__(self, sample: Sample) -> Sample:
        h, w = _hw(sample)
        if random.random() < self.ph:
            _apply_img(sample, lambda x: np.ascontiguousarray(x[:, ::-1]))
            _map_vectors(sample, lambda c: np.stack([w - c[:, 0], c[:, 1]], axis=1))
        if random.random() < self.pv:
            _apply_img(sample, lambda x: np.ascontiguousarray(x[::-1]))
            _map_vectors(sample, lambda c: np.stack([c[:, 0], h - c[:, 1]], axis=1))
        return sample


@TRANSFORMS.register("random_rotate90")
class RandomRotate90:
    """Rotate by ``k * 90`` degrees counter-clockwise (``np.rot90`` semantics)."""

    def __init__(self, p: float = 0.75) -> None:
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample
        k = random.randint(1, 3)
        for _ in range(k):
            h, w = _hw(sample)
            _apply_img(sample, lambda x: np.ascontiguousarray(np.rot90(x, 1, axes=(0, 1))))
            _map_vectors(sample, lambda c, w=w: np.stack([c[:, 1], w - c[:, 0]], axis=1))
        return sample


@TRANSFORMS.register("random_rotate")
class RandomRotate:
    """Rotate by a random angle in ``[-max_angle, max_angle]`` about the image centre."""

    def __init__(self, max_angle: float = 30.0, p: float = 0.5, fill: float = 0) -> None:
        self.max_angle, self.p, self.fill = max_angle, p, fill

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample
        h, w = _hw(sample)
        ang = random.uniform(-self.max_angle, self.max_angle)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        _apply_img(
            sample,
            lambda x: _warp(x, M, w, h, cv2.INTER_LINEAR, self.fill),
        )
        A, t = M[:, :2], M[:, 2]
        _map_vectors(sample, lambda c: c @ A.T + t)
        _clip_vectors(sample, h, w)
        return sample


def _warp(x: np.ndarray, M: np.ndarray, w: int, h: int, interp: int, fill: float) -> np.ndarray:
    out = cv2.warpAffine(x, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out[..., None] if out.ndim == 2 else out


@TRANSFORMS.register("random_scale")
class RandomScale:
    """Random isotropic rescale followed by crop/pad back to the original size."""

    def __init__(self, scale_range: Tuple[float, float] = (0.75, 1.25), p: float = 0.5) -> None:
        self.scale_range, self.p = scale_range, p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample
        h, w = _hw(sample)
        s = random.uniform(*self.scale_range)
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        _apply_img(sample, lambda x: _resize(x, nw, nh))
        _map_vectors(sample, lambda c: c * np.array([nw / w, nh / h]))
        return CenterCropPad(h, w)(sample)


def _resize(x: np.ndarray, w: int, h: int, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    out = cv2.resize(x, (w, h), interpolation=interp)
    return out[..., None] if out.ndim == 2 else out


@TRANSFORMS.register("center_crop_pad")
class CenterCropPad:
    """Crop or zero-pad (centred) to ``height x width``."""

    def __init__(self, height: int, width: Optional[int] = None) -> None:
        self.th, self.tw = height, width or height

    def __call__(self, sample: Sample) -> Sample:
        h, w = _hw(sample)
        x0 = (w - self.tw) // 2
        y0 = (h - self.th) // 2
        return _crop(sample, x0, y0, self.tw, self.th)


def _crop(sample: Sample, x0: int, y0: int, cw: int, ch: int) -> Sample:
    """Crop ``[y0:y0+ch, x0:x0+cw]`` with zero padding when out of bounds."""
    h, w = _hw(sample)

    def crop_img(x: np.ndarray) -> np.ndarray:
        out = np.zeros((ch, cw) + x.shape[2:], dtype=x.dtype)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + cw, w), min(y0 + ch, h)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = x[sy0:sy1, sx0:sx1]
        return out

    _apply_img(sample, crop_img)
    vc: Optional[VectorCollection] = sample.get("vectors")
    if vc is not None and len(vc):
        sample["vectors"] = vc.clip(BoundingBox(x0, y0, x0 + cw, y0 + ch)).translate(-x0, -y0)
    for key in ("mask_label",):
        if key in sample:
            sample[key] = crop_img(sample[key])
    if sample.get("meta") is not None:
        sample["meta"] = sample["meta"].window(x0, y0, cw, ch)
    return sample


@TRANSFORMS.register("random_crop")
class RandomCrop:
    """Random crop (with padding when the image is smaller than the crop)."""

    def __init__(self, height: int, width: Optional[int] = None) -> None:
        self.th, self.tw = height, width or height

    def __call__(self, sample: Sample) -> Sample:
        h, w = _hw(sample)
        x0 = random.randint(0, max(w - self.tw, 0)) if w >= self.tw else -random.randint(0, self.tw - w)
        y0 = random.randint(0, max(h - self.th, 0)) if h >= self.th else -random.randint(0, self.th - h)
        return _crop(sample, x0, y0, self.tw, self.th)


@TRANSFORMS.register("resize")
class Resize:
    def __init__(self, height: int, width: Optional[int] = None) -> None:
        self.th, self.tw = height, width or height

    def __call__(self, sample: Sample) -> Sample:
        h, w = _hw(sample)
        if (h, w) == (self.th, self.tw):
            return sample
        _apply_img(sample, lambda x: _resize(x, self.tw, self.th))
        _map_vectors(sample, lambda c: c * np.array([self.tw / w, self.th / h]))
        if sample.get("meta") is not None:
            meta = sample["meta"].copy()
            if meta.transform is not None:
                from affine import Affine

                scale = Affine.scale(w / self.tw, h / self.th)
                try:
                    meta.transform = meta.transform @ scale
                except TypeError:  # older affine versions
                    meta.transform = meta.transform * scale
            meta.height, meta.width = self.th, self.tw
            sample["meta"] = meta
            if sample.get("vectors") is not None:
                sample["vectors"].meta = meta
        return sample


@TRANSFORMS.register("color_jitter")
class ColorJitter:
    """Brightness / contrast / saturation jitter on the raw image (dtype preserved)."""

    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.1, p: float = 0.8) -> None:
        self.b, self.c, self.s, self.p = brightness, contrast, saturation, p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample
        b = 1 + random.uniform(-self.b, self.b)
        c = 1 + random.uniform(-self.c, self.c)
        s = 1 + random.uniform(-self.s, self.s)

        def jitter(x: np.ndarray) -> np.ndarray:
            dt = x.dtype
            maxv = float(np.iinfo(dt).max) if np.issubdtype(dt, np.integer) else 1.0
            f = x.astype(np.float32) * b
            mean = f.mean()
            f = (f - mean) * c + mean
            if f.shape[-1] >= 3 and self.s > 0:
                gray = f[..., :3].mean(axis=-1, keepdims=True)
                f[..., :3] = (f[..., :3] - gray) * s + gray
            return np.clip(f, 0, maxv).astype(dt)

        _apply_img(sample, jitter)
        return sample


@TRANSFORMS.register("to_tensor")
class ToTensor:
    """Normalise the image (see :func:`earthvec.geo.normalize_image`) and convert to a tensor."""

    def __init__(self, mode: str = "imagenet", mean: Optional[Sequence[float]] = None, std: Optional[Sequence[float]] = None) -> None:
        self.mode, self.mean, self.std = mode, mean, std

    def __call__(self, sample: Sample) -> Sample:
        img = sample["image"]
        nodata = sample["meta"].nodata if sample.get("meta") is not None else None
        if isinstance(img, torch.Tensor):
            return sample
        if img.ndim == 4:
            arr = np.stack([normalize_image(x, self.mode, self.mean, self.std, nodata=nodata) for x in img])
            sample["image"] = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))
        else:
            arr = normalize_image(img, self.mode, self.mean, self.std, nodata=nodata)
            sample["image"] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return sample


def build_transforms(cfgs: Optional[Sequence[Any]]) -> Optional[Compose]:
    """Build ``Compose`` from ``[{"type": "random_flip"}, "random_rotate90", ...]``."""
    if not cfgs:
        return None
    return Compose([TRANSFORMS.build(c) if not callable(c) else c for c in cfgs])


def default_train_transforms(rotate: bool = False) -> Compose:
    ts: List[Callable[[Sample], Sample]] = [RandomFlip(), RandomRotate90(), ColorJitter()]
    if rotate:
        ts.insert(2, RandomRotate(15.0, 0.3))
    return Compose(ts)


__all__ = [
    "Compose",
    "RandomFlip",
    "RandomRotate90",
    "RandomRotate",
    "RandomScale",
    "RandomCrop",
    "CenterCropPad",
    "Resize",
    "ColorJitter",
    "ToTensor",
    "build_transforms",
    "default_train_transforms",
]
