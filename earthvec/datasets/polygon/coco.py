"""Generic COCO polygon dataset and CrowdAI Mapping Challenge preset."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Union

from earthvec.core.registry import DATASETS
from earthvec.core.structures import GeoMeta, VectorCollection

from ..base import VectorPatchDataset


@DATASETS.register("coco_polygon")
class COCOPolygonDataset(VectorPatchDataset):
    """Image chips annotated with a COCO JSON file (polygon ``segmentation``).

    Parameters
    ----------
    image_dir:
        Directory containing the images referenced by ``file_name``.
    ann_file:
        COCO annotation JSON.
    category_ids:
        Optional subset of category ids to keep (others are dropped).
    """

    def __init__(
        self,
        image_dir: str,
        ann_file: str,
        category_ids: Optional[Sequence[int]] = None,
        skip_empty: bool = False,
        tile_size: Optional[int] = None,
        random_crop: bool = True,
        bands: Optional[Sequence[int]] = None,
        transforms: Any = None,
        target_encoder: Any = None,
        normalize: Union[str, Dict[str, Any], None] = "imagenet",
        max_images: Optional[int] = None,
    ) -> None:
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        anns_by_img: Dict[int, List[dict]] = {}
        keep = set(category_ids) if category_ids else None
        for a in data.get("annotations", []):
            if keep is not None and a.get("category_id") not in keep:
                continue
            if a.get("iscrowd", 0):
                continue
            anns_by_img.setdefault(a["image_id"], []).append(a)
        items = []
        for img in data.get("images", []):
            anns = anns_by_img.get(img["id"], [])
            if skip_empty and not anns:
                continue
            path = os.path.join(image_dir, img["file_name"])
            meta = GeoMeta(height=int(img.get("height", 0)), width=int(img.get("width", 0)), path=path)
            items.append((path, VectorCollection.from_coco_annotations(anns, meta)))
            if max_images and len(items) >= max_images:
                break
        self.images = data.get("images", [])
        self.categories = data.get("categories", [])
        super().__init__(items, tile_size, random_crop, bands, transforms, target_encoder, normalize)


@DATASETS.register("crowdai")
class CrowdAIDataset(COCOPolygonDataset):
    """CrowdAI Mapping Challenge (300x300 building chips).

    Expected layout (as distributed on AIcrowd)::

        root/
          train/images/*.jpg   train/annotation.json   (or annotation-small.json)
          val/images/*.jpg     val/annotation.json
    """

    def __init__(self, root: str, split: str = "train", small: bool = False, **kwargs: Any) -> None:
        ann = "annotation-small.json" if small else "annotation.json"
        super().__init__(
            image_dir=os.path.join(root, split, "images"),
            ann_file=os.path.join(root, split, ann),
            **kwargs,
        )


__all__ = ["COCOPolygonDataset", "CrowdAIDataset"]
