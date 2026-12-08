# EarthVec

[中文](README_zh-CN.md) | English

**EarthVec** is a PyTorch-native foundation library for vectorizing remote sensing imagery into structured geographic vectors (**polygons**, **polylines**, and **planar road/river graphs**), bridging deep learning (`PyTorch`) and geospatial workflows (`Rasterio` / `Shapely` / `GeoPandas`).

## Highlights

- **Geo-First & Pixel-Compatible**: Unified `GeoMeta` and `VectorCollection` (`PolygonFeature`, `LineFeature`, `GraphFeature`) work identically on 50,000 × 50,000 georeferenced GeoTIFF/COG imagery (preserving CRS and affine transforms) and standard PNG/JPG patch benchmarks.
- **Unified Polygon & Line Method Zoo**: Pluggable `BaseVectorizer` + `Registry` supporting two-stage, one-stage, and graph/line methods — **HoliTracer**, **HiSup**, **Frame Field Learning (FFL)**, **SegPolygon**, **CenterlineVec**, and **GraphVec** — in pure PyTorch/NumPy with zero fragile C++/CUDA extensions.
- **Dual Data Layer**: Combines TorchGeo-style `GeoRasterDataset & GeoVectorDataset` spatial algebra (`&`, `|`) with patch-based datasets (`CrowdAI`, `COCO`, `SpaceNet`) and memory-safe large-scene streaming (`WHU-Building`, `GLH-Water`, `VHR-Road`, `Inria`, `DeepGlobe`, `CityScale`).
- **Large-Raster Streaming & Seamless Stitching**: Constant-memory windowed GeoTIFF reading, multi-scale context windows `(1, 3, 6)`, cross-tile `PolygonStitcher` (union / NMS + seam cleaning) and `LineStitcher` (core-seam endpoint snapping).
- **Research Metrics to Production Deployment**: Pure-Python polygon metrics (`IoU`, `F1`, `COCO AP/AR`, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction F1`) and line/graph metrics (`Buffer F1`, `TOPO`, `APLS`, `Chamfer`, `Hausdorff`), unified `earthvec` CLI, verified ONNX export + `ORTPredictor`, and optional FastAPI + Docker microservice.

## Roadmap

Polygon vectorization methods and datasets:
- [x] Add [HoliTracer](https://github.com/vvangfaye/HoliTracer) method (refactored into unified `earthvec.models.polygon.holitracer` with legacy checkpoint compatibility).
- [x] Support large-size image training and inference (windowed streaming + multi-scale context + cross-tile stitching).
- [x] Support raster formats with coordinate information (GeoTIFF/COG + CRS/Affine + GeoPackage/Shapefile/GeoJSON/COCO).
- [x] Improve documentation and usage processes (bilingual README, Sphinx docs, examples, unified CLI).
- [x] Add [HiSup](https://github.com/SarahwXU/HiSup) and [FFL](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) methods (pure PyTorch/NumPy AFM, complex frame-field losses, Simple/ACM/ASM polygonizers).
- [x] Support patch-based datasets (`CrowdAI`, `COCO`, `Inria`, `SpaceNet`) and unified `GeoDataset` algebra (`&`, `|`).
- [x] Add deployment tools and scripts (`earthvec` CLI, ONNX export & ONNXRuntime predictor, FastAPI service & Dockerfile).

Line vectorization methods and datasets:
- [x] Add line/graph vectorization abstractions (`LineFeature`, `GraphFeature`, `BaseLineVectorizer`), `LineVectorDataset` presets (`SpaceNet3`, `DeepGlobe`, `CityScale`, `VHR-Road`), baseline methods (`CenterlineVec`, `GraphVec`), skeleton-graph post-processing, and topology metrics (`TOPO`, `APLS`, `Buffer F1`, `Chamfer`/`Hausdorff`).

## Architecture Overview

```text
earthvec/
├── core/          # GeoMeta, BoundingBox, PolygonFeature/LineFeature/GraphFeature, VectorCollection, Registry, YAML Config
├── geo/           # Windowed RasterReader, VectorIO (GeoJSON/SHP/GPKG/COCO), CRS helpers, TileGrid
├── datasets/      # GeoRasterDataset & GeoVectorDataset, VectorPatchDataset, TiledRasterVectorDataset,
│                  # Synchronised transforms, TargetEncoders, polygon/ & line/ dataset presets
├── models/        # Shared backbones (ResNet, Swin, HRNetV2, UNet, timm) + polygon/ (HoliTracer, HiSup, FFL, SegPolygon)
│                  # + line/ (CenterlineVec, GraphVec)
├── postprocess/   # Mask polygonization, orthogonal regularization, line/skeleton graph extraction, PolygonStitcher & LineStitcher
├── metrics/       # Pure-Python polygon (IoU, COCO AP, C-IoU, PoLiS, MTA, Junction) & line (Buffer F1, TOPO, APLS) evaluators
├── engine/        # Unified DDP+AMP Trainer & constant-memory GeoInferencePipeline
├── deploy/        # ONNX exporter, ONNXRuntime predictor, FastAPI server & Dockerfile
├── viz/           # RGB overlays for polygons, vertices, lines, road graphs & frame fields
└── cli.py         # `earthvec` CLI: info, list, train, predict, eval, export, convert, serve
```

## Installation

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

# Core library (PyTorch + pure-Python vectorization & metrics)
pip install -e .

# Recommended: include geospatial I/O (rasterio, geopandas, pyproj, fiona, rtree)
pip install -e ".[geo]"

# Full stack with ONNX/FastAPI deployment and dev tools
pip install -e ".[geo,deploy,h5,dev]"
```

Verify installation and list all registered components:

```bash
earthvec info
earthvec list
```

## Quickstart

### 1. Vectorize a Large GeoTIFF in 5 Lines

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(
    model, tile_size=512, overlap=128, stitch_mode="union", device="cuda"
)
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # also supports .shp, .geojson, .coco.json
```

### 2. Datasets: Geo Algebra & Patch Benchmarks

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# Georeferenced GeoTIFF + GeoPackage/Shapefile intersection
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(paired, RandomGeoSampler(paired, size=512, length=1000), target_encoder="hisup")

# Patch-based benchmark (CrowdAI / COCO)
patch_ds = build_dataset({"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl")
```

### 3. Unified CLI (`earthvec`)

```bash
# Train (single GPU / CPU)
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8

# Train (multi-GPU DDP)
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# Sliding-window georeferenced inference
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ckpt.pth \
    --input large_ortho.tif --output buildings.gpkg --tile-size 512 --overlap 128

# Evaluate polygon or line vectors
earthvec eval --pred preds.geojson --gt labels.geojson --raster large_ortho.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta
earthvec eval --pred roads_pred.geojson --gt roads_gt.geojson --raster large_ortho.tif --task line

# Export to ONNX & run with ONNXRuntime
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights ckpt.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input large_ortho.tif --output buildings.gpkg

# Convert between Shapefile / GeoJSON / GeoPackage / COCO / Mask
earthvec convert --input labels.shp --raster large_ortho.tif --output labels.coco.json

# Serve HTTP vectorization endpoint
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights ckpt.pth --port 8000
```

## Supported Methods

| Task | Model (`MODELS`) | Default Backbone | Key Capabilities | Configs |
|---|---|---|---|---|
| Polygon | `holitracer` (`holitracer_seg`, `holitracer_tracer`) | `swin_l` | Multi-scale context `(1,3,6)` CAN + MCR + VLR sequence tracer; legacy checkpoint compatible | `configs/polygon/holitracer_*.yaml` |
| Polygon | `hisup` | `hrnet48` | Pure-Python Attraction Field Map + ECA fusion + convex/concave junction-guided polygonization; official checkpoint loader | `configs/polygon/hisup_*.yaml` |
| Polygon | `ffl` | `resnet50` / `unet` | Complex `(c0, c2)` frame field + alignment/smoothness/coupling losses + `simple`/`acm`/`asm` polygonizers | `configs/polygon/ffl_*.yaml` |
| Polygon | `seg_polygon` | `resnet34` | Fast segmentation + mask polygonization baseline with optional orthogonal regularization | — |
| Line / Graph | `centerline_vec` | `resnet34` | Centerline + orientation field $(\cos 2\theta, \sin 2\theta)$ + junctions → skeleton graph extraction, pruning & gap bridging | `configs/line/centerline_spacenet.yaml` |
| Line / Graph | `graph_vec` | `resnet34` | Keypoint/junction detection + pairwise edge adjacency classifier → planar `GraphFeature` | `configs/line/graphvec_cityscale.yaml` |

## Testing

```bash
pytest
```

## Contributing & Contact

Contributions, issues, and feature requests are warmly welcome! Feel free to open an issue or reach out via email: `wangfaye@whu.edu.cn`.

## License

MIT License — see [LICENSE](LICENSE).
