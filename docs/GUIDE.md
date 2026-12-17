# EarthVec user guide

[EarthVec](../README.md) · [Quickstart](#quickstart) · [Geo algebra](#geo-algebra--patch-datasets) · [Checkpoints](#checkpoints) · [Methods](#method-zoo) · [Datasets](#datasets--metrics) · [CLI, FastAPI and Docker](BENCHMARKS.md#cli--deployment) · [ORTPredictor](BENCHMARKS.md#gpu-inference-with-ortpredictor)

<a id="quickstart"></a>

## Quickstart

### Installation

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

pip install -e .                  # Core (PyTorch + pure-Python vectorization & metrics)
pip install -e ".[geo]"           # + Geospatial I/O (GeoTIFF, Shapefile, GeoPackage, CRS)
pip install -e ".[geo,deploy,h5]" # + ONNX/ORT, FastAPI serving, and HDF5 caches
```

Verify the environment and inspect all registered components:

```bash
earthvec info && earthvec list
```

### Vectorize a Large GeoTIFF in 5 Lines

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(model, tile_size=512, overlap=128, stitch_mode="union")
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # Preserves CRS; also supports .shp, .geojson, .coco.json
```

### Geo Algebra & Patch Datasets

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# Online sampling over the spatial intersection of GeoTIFF imagery and GeoPackage labels
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(paired, RandomGeoSampler(paired, size=512, length=2000), target_encoder="hisup")

# Patch benchmark with method-specific target encoding
patch_ds = build_dataset({"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl")
```

<a id="checkpoints"></a>

<details>
<summary>Loading legacy HoliTracer &amp; official HiSup checkpoints</summary>

```python
from earthvec.models.polygon.holitracer import load_legacy_holitracer_checkpoint
from earthvec.models.polygon.hisup import HiSupVectorizer

# Strict 1-to-1 loading of existing HoliTracer two-stage checkpoints
holi = load_legacy_holitracer_checkpoint(
    seg_path="whu_seg_best.pth",
    tracer_path="whu_tracer_best.pth",
    backbone="swin_l",
)

# Official HiSup CrowdAI / Inria checkpoint loading
hisup = HiSupVectorizer(backbone="hrnet48").load_checkpoint("crowdai_hrnet48_e100.pth")
```

</details>

<a id="method-zoo"></a>

## Method Zoo

| Task | Model | Paper / Paradigm | Backbones | Config |
| :--- | :--- | :--- | :--- | :--- |
| Polygon | `holitracer` | [HoliTracer (ICCV'25)](https://github.com/vvangfaye/HoliTracer) · Multi-scale CAN `(1,3,6)` + MCR + VLR tracer | `swin_l/b/t`, `resnet*` | [`whu`](../configs/polygon/holitracer_whubuilding.yaml) · [`glh`](../configs/polygon/holitracer_glhwater.yaml) · [`vhr`](../configs/polygon/holitracer_vhrroad.yaml) |
| Polygon | `hisup` | [HiSup (ISPRS'23)](https://github.com/SarahwXU/HiSup) · Pure-Python AFM + ECA + convex/concave junctions | `hrnet48/32/18`, `resnet*` | [`crowdai`](../configs/polygon/hisup_crowdai.yaml) · [`inria`](../configs/polygon/hisup_inria.yaml) |
| Polygon | `ffl` | [FFL (CVPR'21)](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) · Complex $(c_0, c_2)$ frame field + `simple`/`acm`/`asm` | `resnet50/101`, `unet`, `timm` | [`crowdai`](../configs/polygon/ffl_crowdai.yaml) · [`inria`](../configs/polygon/ffl_inria.yaml) |
| Polygon | `polyworld` | PolyWorld (CVPR'22) · Vertex NMS + AttentionalGNN + Sinkhorn cycles | `resnet*`, shared | [`crowdai`](../configs/polygon/polyworld_crowdai.yaml) |
| Polygon | `polybuilding` | PolyBuilding (ISPRS'23) · DETR polygon queries + cyclic Hungarian matching | `resnet*`, shared | [`crowdai`](../configs/polygon/polybuilding_crowdai.yaml) |
| Polygon | `seg_polygon` | Built-in · U-Net segmentation + optional orthogonal regularization | Any registered | — |
| Line / Graph | `sat2graph` | Sat2Graph (ECCV'20) · Dense Graph Tensor Encoding (GTE) | `resnet*`, shared | [`cityscale`](../configs/line/sat2graph_cityscale.yaml) |
| Line / Graph | `sam_road` | SAM-Road (CVPRW'24) · Dual mask decoder + TopoNet neighbor Transformer | `resnet*`, `swin_t`, `vit_tiny/base` | [`cityscale`](../configs/line/sam_road_cityscale.yaml) |
| Line / Graph | `centerline_vec` | Built-in · Centerline + orientation $(\cos 2\theta, \sin 2\theta)$ + gap bridging | `resnet34`, `hrnet*` | [`spacenet3`](../configs/line/centerline_spacenet.yaml) |
| Line / Graph | `graph_vec` | Built-in · Keypoint detector + pairwise edge adjacency classifier | `resnet34`, `swin*` | [`cityscale`](../configs/line/graphvec_cityscale.yaml) |

<sub>12 registered models total (including stage-specific <code>holitracer_seg</code> and <code>holitracer_tracer</code>). All models support ONNX export of <code>forward_raw</code> with Python vector decoding; see the <a href="source/models.md">Model Guide</a> for per-method details and deployment notes.</sub>

See [paper configurations and weight loaders](BENCHMARKS.md#reproduction) for the seven published methods.

<a id="datasets--metrics"></a>

## Datasets & Metrics

| Domain | Registered Adapters & Metrics |
| :--- | :--- |
| **Buildings & Land Cover (15)** | `crowdai`, `coco_polygon`, `inria`, `spacenet_buildings`, `whu_building`, `whu_building_tiles`, `glh_water`, `vhr_road`, `massachusetts_buildings`, `xview2`, `airs`, `loveda`, `open_buildings`, `large_scene`, `holitracer_h5` |
| **Roads & Hydrography (9)** | `line_vector`, `spacenet3_roads`, `spacenet5_roads`, `deepglobe_roads`, `cityscale`, `global_scale`, `massachusetts_roads`, `vhr_road_centerline`, `river_centerline` |
| **Geospatial Algebra** | `GeoRasterDataset`, `GeoVectorDataset`, `IntersectionDataset (&)`, `UnionDataset (\|)`, `RandomGeoSampler`, `GridGeoSampler` |
| **Polygon Metrics** | `IoU`, `F1`, `Boundary IoU`, `COCO AP / AP50 / AP75 / APs / APm / APl / AR`, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction P/R/F1` |
| **Line / Graph Metrics** | `Buffer Precision / Recall / F1 / IoU`, `TOPO (P/R/F1)`, `APLS`, `Chamfer`, `Hausdorff` |

See the [Dataset Guide](source/datasets.md) for expected directory layouts and format options.

## Deployment

Use the [CLI and Docker commands](BENCHMARKS.md#cli--deployment) to serve a model with FastAPI or [configure ORTPredictor](BENCHMARKS.md#gpu-inference-with-ortpredictor) for CUDA and TensorRT.
