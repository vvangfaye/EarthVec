"""HDF5 dataset reader for pre-packed HoliTracer training caches.

Supports both HDF5 layouts produced by the legacy HoliTracer dataset builders:

* ``mode="seg"`` (``tools/dataset/make_seg_h5.py``):
  top-level datasets ``image1``, ``image2``, ``image3`` of shape ``(N, H, W, 3)`` (uint8, BGR)
  and ``label`` of shape ``(N, H, W)`` (uint8), or single-view ``image`` + ``label``.
  Returns ``{"image": FloatTensor[3, C, H, W] (or [C, H, W]), "mask": LongTensor[H, W],
  "meta": GeoMeta, "vectors": VectorCollection}``.

* ``mode="vector"`` (``tools/dataset/make_vector_h5.py``):
  groups ``sample_0``, ``sample_1``, ..., each containing ``image`` ``(H, W, 3)`` (uint8, BGR),
  ``pred_points`` ``(L, 2)``, ``gt_points`` ``(L, 2)``, ``is_corner`` ``(L,)``,
  ``valid_mask`` ``(L,)``. Images are resized to ``crop_size`` and points are rescaled into
  EarthVec corner coordinates (``+coord_offset``) so batches feed directly into
  :class:`~earthvec.models.polygon.holitracer.HoliTracerTracer`.

``h5py`` is imported lazily on dataset construction / access so environments without ``h5py``
can still import :mod:`earthvec.datasets`.
"""

from __future__ import annotations

import glob
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from earthvec.core.registry import DATASETS
from earthvec.core.structures import GeoMeta, VectorCollection
from earthvec.datasets.base import mask_to_vectors
from earthvec.geo.raster import normalize_image

__all__ = ["HoliTracerH5Dataset"]

_SAMPLE_RE = re.compile(r"(\d+)$")


def _require_h5py():
    try:
        import h5py

        return h5py
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "h5py is required for HoliTracerH5Dataset. Install it with `pip install h5py`."
        ) from exc


def _resolve_h5_path(
    path: Optional[Union[str, os.PathLike]],
    root: Optional[Union[str, os.PathLike]],
    split: Optional[str],
) -> str:
    if path is not None:
        resolved = os.fspath(path)
    elif root is not None:
        r = os.fspath(root)
        if os.path.isfile(r):
            resolved = r
        elif os.path.isdir(r) and split:
            candidates = [
                os.path.join(r, f"{split}.h5"),
                os.path.join(r, f"{split}.hdf5"),
            ]
            resolved = next((p for p in candidates if os.path.isfile(p)), "")
            if not resolved:
                matches = sorted(
                    glob.glob(os.path.join(r, f"*{split}*.h5"))
                    + glob.glob(os.path.join(r, f"*{split}*.hdf5"))
                )
                resolved = matches[0] if matches else candidates[0]
        else:
            resolved = r
    else:
        raise ValueError("HoliTracerH5Dataset requires `path` (or `root` [+ `split`])")
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"HDF5 file not found: {resolved}")
    return resolved


def _sample_sort_key(name: str) -> Tuple[int, Union[int, str]]:
    m = _SAMPLE_RE.search(name)
    return (0, int(m.group(1))) if m else (1, name)


def _to_hwc(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr[..., None]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        return np.ascontiguousarray(arr.transpose(1, 2, 0))
    return arr


def _maybe_bgr_to_rgb(img: np.ndarray, bgr_to_rgb: bool) -> np.ndarray:
    if bgr_to_rgb and img.ndim == 3 and img.shape[2] == 3:
        return np.ascontiguousarray(img[..., ::-1])
    return img


def _augment_seg_views(views: List[np.ndarray], mask: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    if random.random() < 0.5:
        flip_code = random.choice([0, 1])
        views = [cv2.flip(v, flip_code) for v in views]
        mask = cv2.flip(mask, flip_code)
    if random.random() < 0.5:
        b = 1.0 + random.uniform(-0.2, 0.2)
        c = 1.0 + random.uniform(-0.2, 0.2)
        out: List[np.ndarray] = []
        for v in views:
            dt = v.dtype
            maxv = float(np.iinfo(dt).max) if np.issubdtype(dt, np.integer) else 1.0
            f = v.astype(np.float32) * b
            mean = f.mean()
            f = (f - mean) * c + mean
            out.append(np.clip(f, 0.0, maxv).astype(dt))
        views = out
    return views, mask


@DATASETS.register("holitracer_h5")
class HoliTracerH5Dataset(Dataset):
    """Map-style dataset for HoliTracer stage-1 (``seg``) and stage-2 (``vector``) HDF5 files.

    Parameters
    ----------
    path:
        Path to the ``.h5`` / ``.hdf5`` file. Alternatively pass ``root`` (and optional
        ``split``) for config compatibility.
    mode:
        ``"seg"`` (multi-scale or single-scale patches + masks), ``"vector"`` (cropped images
        + matched point sequences), or ``"auto"`` (infer from HDF5 top-level keys).
    use_context:
        In ``"seg"`` mode, stack ``(image1, image2, image3)`` into ``[3, C, H, W]``. Defaults
        to ``True`` when all three datasets exist in the file, otherwise ``False``.
    crop_size, tile_size:
        Target spatial size for ``"vector"`` mode image crops (``crop_size`` overrides
        ``tile_size``; defaults to 512).
    bgr_to_rgb:
        Convert 3-channel BGR arrays written by OpenCV (``make_seg_h5.py`` /
        ``make_vector_h5.py``) to RGB before normalisation.
    augment:
        Apply random flips and brightness/contrast jitter in ``"seg"`` mode.
    coord_offset:
        Offset added to valid point coordinates in ``"vector"`` mode to convert legacy
        pixel-index coordinates into EarthVec corner coordinates (``0.5`` by default).
    with_vectors:
        In ``"seg"`` mode, also polygonise the mask into ``sample["vectors"]`` (slower;
        off by default since ``HoliTracerSeg`` trains directly on ``sample["mask"]``).
    normalize:
        Normalisation mode or dict passed to :func:`earthvec.geo.raster.normalize_image`.
    """

    def __init__(
        self,
        path: Optional[Union[str, os.PathLike]] = None,
        mode: str = "seg",
        root: Optional[Union[str, os.PathLike]] = None,
        split: Optional[str] = None,
        use_context: Optional[bool] = None,
        crop_size: Optional[int] = None,
        tile_size: int = 512,
        bgr_to_rgb: bool = True,
        augment: bool = False,
        coord_offset: float = 0.5,
        with_vectors: bool = False,
        min_mask_area: float = 4.0,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
        transforms: Any = None,
        target_encoder: Any = None,
        multiscale_factors: Optional[Sequence[int]] = None,
    ) -> None:
        h5py = _require_h5py()
        self.path = _resolve_h5_path(path, root, split)
        if mode not in ("seg", "vector", "auto"):
            raise ValueError(f"mode must be 'seg', 'vector', or 'auto', got {mode!r}")

        self.bgr_to_rgb = bool(bgr_to_rgb)
        self.augment = bool(augment)
        self.coord_offset = float(coord_offset)
        self.with_vectors = bool(with_vectors)
        self.min_mask_area = float(min_mask_area)
        self.crop_size = int(crop_size if crop_size is not None else tile_size)
        self._norm: Dict[str, Any] = (
            {"mode": normalize} if isinstance(normalize, str) else dict(normalize or {"mode": "imagenet"})
        )
        # Kept for config/CLI compatibility; H5 targets are already encoded on disk.
        self.transforms = transforms
        self.target_encoder = target_encoder
        self.multiscale_factors = tuple(multiscale_factors) if multiscale_factors else None

        self._h5 = None
        self._pid: Optional[int] = None
        self._sample_keys: List[str] = []
        self._seg_image_keys: List[str] = []
        self._length = 0

        with h5py.File(self.path, "r") as hf:
            keys = set(hf.keys())
            if mode == "auto":
                mode = "seg" if ("label" in keys or "image1" in keys or "image" in keys) else "vector"
            self.mode = mode

            if self.mode == "seg":
                has_multiview = {"image1", "image2", "image3"}.issubset(keys)
                if use_context is None:
                    self.use_context = has_multiview
                else:
                    self.use_context = bool(use_context)
                if self.use_context:
                    if not has_multiview:
                        raise KeyError(
                            f"Multi-scale seg H5 requires 'image1', 'image2', 'image3'; found {sorted(keys)}"
                        )
                    self._seg_image_keys = ["image1", "image2", "image3"]
                elif "image1" in keys:
                    self._seg_image_keys = ["image1"]
                elif "image" in keys:
                    self._seg_image_keys = ["image"]
                else:
                    raise KeyError(f"Seg H5 missing image dataset ('image1' or 'image'); found {sorted(keys)}")
                if "label" not in keys:
                    raise KeyError(f"Seg H5 missing 'label' dataset; found {sorted(keys)}")
                self._length = int(hf["label"].shape[0])
            else:
                self.use_context = False
                group_names = [k for k in hf.keys() if isinstance(hf[k], h5py.Group)]
                if not group_names:
                    raise KeyError(f"Vector H5 contains no sample groups; found keys {sorted(keys)}")
                self._sample_keys = sorted(group_names, key=_sample_sort_key)
                self._length = len(self._sample_keys)

    # ------------------------------------------------------------------ #
    def _file(self):
        pid = os.getpid()
        if self._h5 is None or self._pid != pid:
            if self._h5 is not None:
                try:
                    self._h5.close()
                except Exception:
                    pass
            h5py = _require_h5py()
            self._h5 = h5py.File(self.path, "r")
            self._pid = pid
        return self._h5

    def close(self) -> None:
        if self._h5 is not None:
            try:
                self._h5.close()
            finally:
                self._h5 = None
                self._pid = None

    def __enter__(self) -> "HoliTracerH5Dataset":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self._length

    # ------------------------------------------------------------------ #
    def _normalize_hwc(self, img: np.ndarray) -> np.ndarray:
        return normalize_image(img, **self._norm)

    def _get_seg(self, idx: int) -> Dict[str, Any]:
        hf = self._file()
        views = [_maybe_bgr_to_rgb(_to_hwc(hf[k][idx]), self.bgr_to_rgb) for k in self._seg_image_keys]
        mask = np.asarray(hf["label"][idx])
        if self.augment:
            views, mask = _augment_seg_views(views, mask)

        h, w = int(views[0].shape[0]), int(views[0].shape[1])
        c = int(views[0].shape[2])
        if self.use_context:
            arr = np.stack([self._normalize_hwc(v) for v in views], axis=0)
            image = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))
        else:
            arr = self._normalize_hwc(views[0])
            image = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))

        meta = GeoMeta(height=h, width=w, count=c, dtype="float32", path=self.path)
        vectors = mask_to_vectors(mask, meta, self.min_mask_area) if self.with_vectors else VectorCollection([], meta)
        return {
            "image": image,
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "meta": meta,
            "vectors": vectors,
        }

    def _get_vector(self, idx: int) -> Dict[str, Any]:
        hf = self._file()
        grp = hf[self._sample_keys[idx]]
        ori_img = _maybe_bgr_to_rgb(_to_hwc(grp["image"][()]), self.bgr_to_rgb)
        ori_h, ori_w = int(ori_img.shape[0]), int(ori_img.shape[1])
        c = int(ori_img.shape[2])

        pred_pts = np.asarray(grp["pred_points"][()], dtype=np.float32).copy()
        gt_pts = np.asarray(grp["gt_points"][()], dtype=np.float32).copy()
        is_corner = np.asarray(grp["is_corner"][()], dtype=np.float32).copy()
        valid_mask = np.asarray(grp["valid_mask"][()], dtype=np.float32).copy()

        size = self.crop_size
        if (ori_h, ori_w) != (size, size):
            img = cv2.resize(ori_img, (size, size), interpolation=cv2.INTER_LINEAR)
            if img.ndim == 2:
                img = img[..., None]
        else:
            img = ori_img

        scale = np.array([size / max(ori_w, 1), size / max(ori_h, 1)], dtype=np.float32)
        valid_bool = valid_mask > 0
        pred_pts = pred_pts * scale
        gt_pts = gt_pts * scale
        if self.coord_offset != 0.0:
            pred_pts[valid_bool] += self.coord_offset
            gt_pts[valid_bool] += self.coord_offset
        pred_pts[~valid_bool] = 0.0
        gt_pts[~valid_bool] = 0.0

        arr = self._normalize_hwc(img)
        image = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        meta = GeoMeta(height=size, width=size, count=c, dtype="float32", path=self.path)

        return {
            "image": image,
            "tracer_points": torch.from_numpy(pred_pts).unsqueeze(0),
            "tracer_gt": torch.from_numpy(gt_pts).unsqueeze(0),
            "tracer_corner": torch.from_numpy(is_corner).unsqueeze(0),
            "tracer_valid": torch.from_numpy(valid_mask).unsqueeze(0),
            "tracer_boxes": torch.tensor([[0.0, 0.0, float(size), float(size)]], dtype=torch.float32),
            "tracer_window_mask": torch.tensor([bool(valid_bool.any())], dtype=torch.bool),
            "meta": meta,
            "vectors": VectorCollection([], meta),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(idx)
        return self._get_seg(idx) if self.mode == "seg" else self._get_vector(idx)
