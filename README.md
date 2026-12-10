<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
  <img src="assets/logo-light.svg" height="66" alt="EarthVec" />
</picture>

<br />

<p>
  <strong>A PyTorch-native foundation library for vectorizing remote sensing imagery into polygons, polylines, and planar road graphs.</strong>
</p>

<p>
  <a href="https://github.com/vvangfaye/EarthVec/stargazers"><img src="https://img.shields.io/github/stars/vvangfaye/EarthVec?style=flat&label=Stars&color=0f172a" alt="GitHub Stars" /></a>
  <img src="https://img.shields.io/badge/version-0.2.0-059669?style=flat" alt="Version 0.2.0" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-0f172a?style=flat&logo=pytorch&logoColor=ee4c2c" alt="PyTorch 2.0+" />
  <img src="https://img.shields.io/badge/tests-374%20passed-059669?style=flat" alt="374 tests passed" />
  <a href="https://arxiv.org/abs/2507.16251"><img src="https://img.shields.io/badge/ICCV'25-HoliTracer-0284c7?style=flat" alt="HoliTracer ICCV 2025" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-475569?style=flat" alt="MIT License" /></a>
</p>

<p>
  <strong>English</strong> &nbsp;·&nbsp; <a href="README_zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#method-zoo">Methods</a> &nbsp;·&nbsp;
  <a href="#datasets--metrics">Datasets</a> &nbsp;·&nbsp;
  <a href="#cli--deployment">CLI &amp; Deploy</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<br />

<img src="assets/hero_banner.jpg" width="100%" alt="Satellite orthophoto transitioning into georeferenced building polygons, vertices, and road network graphs" />

</div>

<br />

**EarthVec** bridges PyTorch deep learning and geospatial production (`Rasterio`, `Shapely`, `GeoPandas`). It provides one unified pipeline from raw satellite orthophotos to topologically valid, CRS-preserving GIS vectors.

- **Geo-first, pixel-compatible** — `GeoMeta` and `VectorCollection` (`PolygonFeature`, `LineFeature`, `GraphFeature`) handle 50,000 × 50,000 GeoTIFF/COG imagery (with CRS, affine transforms, worldfiles, and 16-bit bands) and plain `PNG/JPG + COCO` benchmarks identically.
- **12 models, pure PyTorch** — Unified `BaseVectorizer` + `Registry` spanning two-stage (`HoliTracer`), geometric-field (`HiSup`, `FFL`), graph/query (`PolyWorld`, `PolyBuilding`), and road-graph (`Sat2Graph`, `SAM-Road`, `CenterlineVec`, `GraphVec`) methods with zero custom C++/CUDA builds.
- **24 dataset adapters + spatial algebra** — TorchGeo-style `GeoRasterDataset & GeoVectorDataset` (`&`, `|`), 24 built-in benchmarks across buildings, land cover, water, roads, and rivers, plus synchronized image–vector transforms.
- **Research metrics to GIS deployment** — Constant-memory sliding-window inference with `PolygonStitcher` / `LineStitcher`, pure-Python `AP` / `PoLiS` / `C-IoU` / `MTA` / `TOPO` / `APLS` metrics, `earthvec` CLI, ONNX/ORT export, and FastAPI + Docker serving.

---

<a id="architecture"></a>

## Architecture

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-light.svg" width="100%" alt="EarthVec four-layer architecture diagram" />
  </picture>
</div>

<details>
<summary>Package layout</summary>

```text
earthvec/
├── core/          # GeoMeta, BoundingBox, Polygon/Line/GraphFeature, VectorCollection, Registry, YAML Config
├── geo/           # Windowed RasterReader, VectorIO (GPKG/SHP/GeoJSON/COCO), CRS helpers, TileGrid
├── datasets/      # GeoDataset (&, |), Samplers, Synced Transforms, 13 TargetEncoders, 24 polygon & line datasets
├── models/        # 20 shared backbones + 12 polygon & line/graph vectorizers
├── postprocess/   # Mask polygonization, orthogonal regularization, skeleton-graph extraction, Polygon/LineStitcher
├── metrics/       # Pure-Python polygon (IoU, COCO AP, C-IoU, PoLiS, MTA, Junction) & line (Buffer F1, TOPO, APLS)
├── engine/        # DDP + AMP Trainer and constant-memory GeoInferencePipeline
├── deploy/        # ONNX export + verification, ORTPredictor, FastAPI service, Dockerfile
├── viz/           # RGB overlays for polygons, vertices, road graphs, and FFL frame fields
└── cli.py         # `earthvec` CLI: info, list, train, predict, eval, export, convert, serve
```

</details>

---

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

---

<a id="method-zoo"></a>

## Method Zoo

| Task | Model | Paper / Paradigm | Backbones | Config |
| :--- | :--- | :--- | :--- | :--- |
| Polygon | `holitracer` | [HoliTracer (ICCV'25)](https://github.com/vvangfaye/HoliTracer) · Multi-scale CAN `(1,3,6)` + MCR + VLR tracer | `swin_l/b/t`, `resnet*` | [`whu`](configs/polygon/holitracer_whubuilding.yaml) · [`glh`](configs/polygon/holitracer_glhwater.yaml) · [`vhr`](configs/polygon/holitracer_vhrroad.yaml) |
| Polygon | `hisup` | [HiSup (ISPRS'23)](https://github.com/SarahwXU/HiSup) · Pure-Python AFM + ECA + convex/concave junctions | `hrnet48/32/18`, `resnet*` | [`crowdai`](configs/polygon/hisup_crowdai.yaml) · [`inria`](configs/polygon/hisup_inria.yaml) |
| Polygon | `ffl` | [FFL (CVPR'21)](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) · Complex $(c_0, c_2)$ frame field + `simple`/`acm`/`asm` | `resnet50/101`, `unet`, `timm` | [`crowdai`](configs/polygon/ffl_crowdai.yaml) · [`inria`](configs/polygon/ffl_inria.yaml) |
| Polygon | `polyworld` | PolyWorld (CVPR'22) · Vertex NMS + AttentionalGNN + Sinkhorn cycles | `resnet*`, shared | [`crowdai`](configs/polygon/polyworld_crowdai.yaml) |
| Polygon | `polybuilding` | PolyBuilding (ISPRS'23) · DETR polygon queries + cyclic Hungarian matching | `resnet*`, shared | [`crowdai`](configs/polygon/polybuilding_crowdai.yaml) |
| Polygon | `seg_polygon` | Built-in · U-Net segmentation + optional orthogonal regularization | Any registered | — |
| Line / Graph | `sat2graph` | Sat2Graph (ECCV'20) · Dense Graph Tensor Encoding (GTE) | `resnet*`, shared | [`cityscale`](configs/line/sat2graph_cityscale.yaml) |
| Line / Graph | `sam_road` | SAM-Road (CVPR'24) · Dual mask decoder + TopoNet neighbor Transformer | `resnet*`, `swin_t`, `vit_tiny/base` | [`cityscale`](configs/line/sam_road_cityscale.yaml) |
| Line / Graph | `centerline_vec` | Built-in · Centerline + orientation $(\cos 2\theta, \sin 2\theta)$ + gap bridging | `resnet34`, `hrnet*` | [`spacenet3`](configs/line/centerline_spacenet.yaml) |
| Line / Graph | `graph_vec` | Built-in · Keypoint detector + pairwise edge adjacency classifier | `resnet34`, `swin*` | [`cityscale`](configs/line/graphvec_cityscale.yaml) |

<sub>12 registered models total (including stage-specific <code>holitracer_seg</code> and <code>holitracer_tracer</code>). All models support ONNX export of <code>forward_raw</code> with Python vector decoding; see the <a href="docs/source/models.md">Model Guide</a> for per-method details and deployment notes.</sub>

---

<a id="datasets--metrics"></a>

## Datasets & Metrics

| Domain | Registered Adapters & Metrics |
| :--- | :--- |
| **Buildings & Land Cover (15)** | `crowdai`, `coco_polygon`, `inria`, `spacenet_buildings`, `whu_building`, `whu_building_tiles`, `glh_water`, `vhr_road`, `massachusetts_buildings`, `xview2`, `airs`, `loveda`, `open_buildings`, `large_scene`, `holitracer_h5` |
| **Roads & Hydrography (9)** | `line_vector`, `spacenet3_roads`, `spacenet5_roads`, `deepglobe_roads`, `cityscale`, `global_scale`, `massachusetts_roads`, `vhr_road_centerline`, `river_centerline` |
| **Geospatial Algebra** | `GeoRasterDataset`, `GeoVectorDataset`, `IntersectionDataset (&)`, `UnionDataset (\|)`, `RandomGeoSampler`, `GridGeoSampler` |
| **Polygon Metrics** | `IoU`, `F1`, `Boundary IoU`, `COCO AP / AP50 / AP75 / APs / APm / APl / AR`, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction P/R/F1` |
| **Line / Graph Metrics** | `Buffer Precision / Recall / F1 / IoU`, `TOPO (P/R/F1)`, `APLS`, `Chamfer`, `Hausdorff` |

See the [Dataset Guide](docs/source/datasets.md) for expected directory layouts and format options.

---

<a id="cli--deployment"></a>

## CLI & Deployment

```bash
# Train (single GPU / CPU, or multi-GPU DDP via torchrun)
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# Sliding-window georeferenced inference
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ffl.pth \
    --input ortho.tif --output buildings.gpkg --tile-size 512 --overlap 128

# Evaluate polygons or road graphs
earthvec eval --pred preds.geojson --gt labels.geojson --raster ortho.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta

# Export to ONNX & run with ONNXRuntime
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input ortho.tif --output buildings.gpkg

# Convert between Shapefile / GeoJSON / GeoPackage / COCO / Mask
earthvec convert --input labels.shp --raster ortho.tif --output labels.coco.json

# Serve as a FastAPI endpoint
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --port 8000
```

<details>
<summary>Docker microservice</summary>

```bash
docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
docker run -p 8000:8000 -v $PWD/weights:/weights \
    -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
    -e EARTHVEC_WEIGHTS=/weights/hisup.pth \
    earthvec:latest

curl -F "file=@tile.tif" "http://localhost:8000/predict?format=gpkg" -o buildings.gpkg
```

</details>

---

<a id="citation"></a>

## Citation

```bibtex
@inproceedings{wang2025holitracer,
  title     = {HoliTracer: Holistic Vectorization of Geographic Objects from Large-Size Remote Sensing Imagery},
  author    = {Wang, Yu and others},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025}
}

@misc{earthvec2026,
  title        = {EarthVec: A PyTorch-Native Foundation Library for Remote Sensing Imagery Vectorization},
  author       = {EarthVec Contributors},
  howpublished = {\url{https://github.com/vvangfaye/EarthVec}},
  year         = {2026}
}
```

## Contributing & License

Issues, pull requests, and new method or dataset adapters are welcome (`wangfaye@whu.edu.cn`). Released under the [MIT License](LICENSE).
