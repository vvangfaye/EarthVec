# Datasets & Geospatial Data Layer

EarthVec unifies three remote sensing data regimes behind one sample format
(`{"image": Tensor, "vectors": VectorCollection, "meta": GeoMeta, **targets}`):

## 1. Georeferenced Datasets (`GeoDataset`)

Inspired by TorchGeo, `GeoRasterDataset` and `GeoVectorDataset` index files by geographic
`BoundingBox` (with R-tree / STRtree spatial indices) and support set algebra:

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
)

rasters = GeoRasterDataset("data/tifs/")
labels = GeoVectorDataset("data/buildings.gpkg")

# Spatial intersection: only sample where both imagery and labels exist
paired = rasters & labels
sampler = RandomGeoSampler(paired, size=512, length=2000)
train_ds = GeoSampleDataset(paired, sampler, target_encoder="hisup")
```

## 2. Patch-Based Datasets

For pre-tiled datasets (CrowdAI, custom COCO JSON chips):

```python
from earthvec.datasets import build_dataset

train_ds = build_dataset(
    {"type": "crowdai", "root": "data/crowdai", "split": "train"},
    target_encoder="ffl",
)
```

Supported presets: `coco_polygon`, `crowdai`, `spacenet_buildings`, `inria`,
`whu_building`, `glh_water`, `vhr_road`, `large_scene`, `holitracer_h5`.

## 3. Large-Scene Tiled & Multi-Scale Context Datasets

`TiledRasterVectorDataset` streams windows from 10,000 × 10,000+ GeoTIFF scenes on the fly
with constant RAM usage. Passing `multiscale_factors=(1, 3, 6)` automatically yields
`[S, C, H, W]` context stacks for **HoliTracer**.

## 4. Line & Road-Network Datasets

`LineVectorDataset` loads pairs of rasters and GeoJSON / Shapefile / GeoPackage / graph JSON /
CityScale pickle / binary road masks, clipping graphs cleanly to crop windows.
Registered presets: `line_vector`, `spacenet3_roads`, `deepglobe_roads`, `cityscale`,
`vhr_road_centerline`.

## 5. Synchronised Transforms & Target Encoders

Every geometric augmentation in `earthvec.datasets.transforms` (`RandomFlip`, `RandomRotate90`,
`RandomRotate`, `RandomScale`, `RandomCrop`, `Resize`) transforms images and vector geometries
together so polygons, polylines, and graphs never drift out of alignment.

Target encoders (`ENCODERS` registry) generate method-specific supervision on the fly:
`mask`, `holitracer_seg`, `holitracer_tracer`, `holitracer`, `hisup`, `ffl`, `centerline`, `graph`.
