import numpy as np
import pytest
import torch
from shapely.geometry import LineString
from torch.utils.data import DataLoader

from earthvec.core import GraphFeature, LineFeature, PolygonFeature, VectorCollection
from earthvec.datasets import (
    GeoRasterDataset,
    GeoSampleDataset,
    GeoVectorDataset,
    GridGeoSampler,
    RandomGeoSampler,
    TiledRasterVectorDataset,
    VectorPatchDataset,
    build_dataset,
    collate_fn,
    mask_to_vectors,
)
from earthvec.datasets.polygon import LargeSceneDataset
from earthvec.datasets.transforms import (
    CenterCropPad,
    RandomCrop,
    RandomFlip,
    RandomRotate,
    RandomRotate90,
    RandomScale,
    Resize,
)
from earthvec.geo import save_coco
from earthvec.postprocess import rasterize_polygons


@pytest.mark.parametrize("value, category", [(1, 1), (255, 1), (2, 2), (7, 7)])
@pytest.mark.parametrize("with_background", [True, False])
def test_mask_to_vectors_single_class(value, category, with_background):
    mask = np.full((16, 16), value, np.uint8)
    if with_background:
        mask[:4] = 0
    vectors = mask_to_vectors(mask)
    assert len(vectors) == 1
    assert vectors[0].category_id == category
    assert vectors[0].geometry.area == int((mask != 0).sum())


def test_tiled_single_semantic_class_keeps_category(tmp_path):
    from earthvec.geo import write_raster

    image = np.full((32, 32, 3), 127, np.uint8)
    mask = np.full((32, 32), 2, np.uint8)
    image_path = write_raster(str(tmp_path / "image.png"), image)
    mask_path = write_raster(str(tmp_path / "mask.png"), mask)
    dataset = TiledRasterVectorDataset(
        [image_path], label_fn=lambda path, meta: mask_path,
        tile_size=16, mode="grid", target_encoder={"type": "mask", "binary": False},
    )
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_fn)))
    assert (batch["mask"] == 2).all()
    assert all(vectors[0].category_id == 2 for vectors in batch["vectors"])


def _sample_from_mask(mask):
    img = np.repeat(mask[..., None] * 255, 3, axis=2).astype(np.uint8)
    return {"image": img, "vectors": mask_to_vectors(mask)}


def _consistent(sample, tol=0.02):
    """Rasterised vectors must match the (binary) transformed image."""
    img = sample["image"]
    m = (img[..., 0] > 127).astype(np.uint8)
    r = rasterize_polygons(sample["vectors"].geometries, m.shape[0], m.shape[1])
    return (r != m).mean() <= tol


@pytest.mark.parametrize(
    "t",
    [
        RandomFlip(1.0, 1.0),
        RandomRotate90(1.0),
        RandomCrop(40),
        CenterCropPad(80, 70),
        Resize(48, 96),
        RandomScale((0.6, 1.4), 1.0),
        RandomRotate(25, 1.0),
    ],
)
def test_transforms_keep_vectors_aligned(t, building_scene):
    _, mask, _ = building_scene
    s = _sample_from_mask(mask[:64, :80].copy())
    s = t(s)
    assert _consistent(s, tol=0.03 if isinstance(t, (RandomRotate, RandomScale, Resize)) else 0.0)


def test_rotate90_lines_and_graphs():
    s = {
        "image": np.zeros((10, 20, 3), np.uint8),
        "vectors": VectorCollection(
            [LineFeature(LineString([(0, 0), (20, 10)])), GraphFeature(np.array([[1, 1], [19, 9]]), np.array([[0, 1]]))]
        ),
    }
    import random

    random.seed(1)
    out = RandomRotate90(1.0)(s)
    h, w = out["image"].shape[:2]
    for f in out["vectors"]:
        minx, miny, maxx, maxy = f.geometry.bounds
        assert 0 <= minx and maxx <= w and 0 <= miny and maxy <= h


def test_patch_dataset_and_collate(tmp_path, building_scene):
    img, mask, polys = building_scene
    from earthvec.geo import write_raster

    p = write_raster(str(tmp_path / "a.png"), img)
    vc = VectorCollection([PolygonFeature(q) for q in polys])
    ds = VectorPatchDataset([(p, vc), (p, vc)], tile_size=128, target_encoder="mask", transforms=[{"type": "random_flip"}])
    s = ds[0]
    assert s["image"].shape == (3, 128, 128) and s["image"].dtype == torch.float32
    assert s["mask"].shape == (128, 128)
    assert (s["mask"].numpy() == rasterize_polygons(s["vectors"].geometries, 128, 128)).all()
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_fn)))
    assert batch["image"].shape == (2, 3, 128, 128) and isinstance(batch["vectors"], list)


def test_coco_dataset(tmp_path, building_scene):
    img, _, polys = building_scene
    from earthvec.geo import write_raster

    (tmp_path / "images").mkdir()
    write_raster(str(tmp_path / "images" / "x.png"), img)
    ann = save_coco(
        {1: VectorCollection([PolygonFeature(q) for q in polys])},
        [{"id": 1, "file_name": "x.png", "height": 256, "width": 256}],
        str(tmp_path / "ann.json"),
    )
    ds = build_dataset({"type": "coco_polygon", "image_dir": str(tmp_path / "images"), "ann_file": ann}, target_encoder="mask")
    s = ds[0]
    assert len(s["vectors"]) == len(polys) and s["mask"].sum() > 0


@pytest.mark.parametrize("label_type", ["mask", "vector"])
def test_large_scene_dataset(geo_scene, label_type):
    ds = LargeSceneDataset(
        geo_scene["dir"],
        split="",
        image_dir="img",
        label_type=label_type,
        label_dir="mask" if label_type == "mask" else "vec",
        tile_size=128,
        overlap=32,
        mode="grid",
        target_encoder="mask",
    )
    assert len(ds) == len(ds.grids[0])
    total = 0
    for i in range(len(ds)):
        s = ds[i]
        x0, y0, w, h = s["window"]
        ref = np.zeros((128, 128), np.uint8)
        H, W = geo_scene["mask"].shape
        ref[: min(128, H - y0), : min(128, W - x0)] = geo_scene["mask"][y0 : y0 + 128, x0 : x0 + 128]
        assert (s["mask"].numpy() != ref).mean() < 0.01
        total += int(s["mask"].sum())
    assert total > 0


def test_multiscale_context_stack(geo_scene):
    ds = TiledRasterVectorDataset(
        [geo_scene["image_path"]], tile_size=64, mode="random", samples_per_epoch=3, multiscale_factors=(1, 3, 6)
    )
    s = ds[0]
    assert s["image"].shape == (3, 3, 64, 64)


def test_geo_datasets_intersection(geo_scene):
    rasters = GeoRasterDataset(geo_scene["image_path"])
    labels = GeoVectorDataset(geo_scene["vector_path"])
    both = rasters & labels
    assert both.bounds.area > 0
    sampler = GridGeoSampler(both, size=64, stride=64)
    assert len(sampler) > 0
    ds = GeoSampleDataset(both, sampler, target_encoder="mask")
    full_meta = geo_scene["meta"]
    total = 0
    for i in range(len(ds)):
        s = ds[i]
        assert s["image"].shape == (3, 64, 64)
        x0, y0 = np.round(full_meta.geo_to_pixel(np.array([[ds.queries[i].minx, ds.queries[i].maxy]]))[0]).astype(int)
        ref = geo_scene["mask"][y0 : y0 + 64, x0 : x0 + 64]
        assert (s["mask"].numpy()[: ref.shape[0], : ref.shape[1]] != ref).mean() < 0.01
        # image and labels are aligned: building pixels are bright
        img = s["image"].numpy()
        if s["mask"].sum() > 20:
            assert img[0][s["mask"].numpy() > 0].mean() > img[0][s["mask"].numpy() == 0].mean()
        total += int(s["mask"].sum())
    assert total >= int(geo_scene["mask"].sum())
    rs = list(RandomGeoSampler(both, 32, 5, seed=0))
    assert len(rs) == 5 and all(both.bounds.contains(q) for q in rs)
