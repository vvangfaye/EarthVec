<div align="center">

<img src="assets/hero_banner.jpg" width="100%" alt="EarthVec — Remote Sensing Imagery Vectorization" />

<br />

<h1>🌍 EarthVec</h1>

<p>
  <strong>From Pixels to Geographic Vectors — A PyTorch-Native Foundation Library for Remote Sensing Imagery Vectorization</strong>
</p>

<p>
  Turn arbitrarily large satellite & aerial imagery into clean, georeferenced <strong>Polygons</strong>, <strong>Polylines</strong>, and <strong>Planar Road / River Graphs</strong> — bridging deep learning (<code>PyTorch</code>) and GIS production (<code>Rasterio</code> · <code>Shapely</code> · <code>GeoPandas</code>).
</p>

<p>
  <a href="https://github.com/vvangfaye/EarthVec/stargazers"><img src="https://img.shields.io/github/stars/vvangfaye/EarthVec?style=flat-square&logo=github&color=0ea5e9" alt="GitHub Stars" /></a>
  <img src="https://img.shields.io/badge/version-0.2.0-10b981?style=flat-square" alt="Version 0.2.0" />
  <img src="https://img.shields.io/badge/python-3.9%2B-3b82f6?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/tests-347%20passed-22c55e?style=flat-square&logo=pytest&logoColor=white" alt="Tests 347 passed" />
  <a href="https://arxiv.org/abs/2507.16251"><img src="https://img.shields.io/badge/ICCV'25-HoliTracer-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="HoliTracer ICCV 2025" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8b5cf6?style=flat-square" alt="MIT License" /></a>
</p>

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#why-earthvec">Highlights</a> •
  <a href="#visual-pipeline">Pipeline</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#method-zoo">Method Zoo</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#cli-deploy">CLI & Deploy</a> •
  <a href="#datasets-metrics">Datasets & Metrics</a> •
  <a href="#roadmap">Roadmap</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

<a id="why-earthvec"></a>

## ✨ Why EarthVec?

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🛰️ Geo-First, Pixel-Compatible</h3>
      One unified abstraction (<code>GeoMeta</code> + <code>VectorCollection</code>) handles both <strong>50,000 × 50,000 GeoTIFF/COG</strong> orthophotos (preserving CRS, affine transforms, multi-band & 16-bit data) and standard <code>PNG/JPG + COCO</code> patch benchmarks without glue scripts.
    </td>
    <td width="50%" valign="top">
      <h3>🧩 Unified Polygon & Line Zoo</h3>
      Pluggable <code>BaseVectorizer</code> + <code>Registry</code> with <strong>12 model registrations</strong>: HoliTracer (including its two stages), HiSup, FFL, SegPolygon, <strong>PolyWorld</strong>, <strong>PolyBuilding</strong>, CenterlineVec, GraphVec, <strong>Sat2Graph</strong>, and lightweight <strong>SAM-Road</strong> — no custom C++/CUDA extensions.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🗺️ Dual Spatial Data Layer</h3>
      Combine TorchGeo-style geographic set algebra (<code>GeoRasterDataset & GeoVectorDataset</code>, <code>|</code>) with <strong>24 registered dataset adapters</strong> for buildings, land cover, water, roads, and river centerlines and image–vector synchronized augmentations.
    </td>
    <td width="50%" valign="top">
      <h3>🚀 Research Metrics to Production</h3>
      Constant-memory sliding-window streaming + seamless <code>PolygonStitcher</code> / <code>LineStitcher</code>, pure-Python <strong>PoLiS / C-IoU / COCO AP / MTA / TOPO / APLS</strong> evaluators, verified <strong>ONNX export</strong>, unified <code>earthvec</code> CLI, and <strong>FastAPI + Docker</strong> serving.
    </td>
  </tr>
</table>

---

<a id="visual-pipeline"></a>

## 🖼️ Visual Pipeline

<div align="center">
  <img src="assets/pipeline_showcase.png" width="100%" alt="EarthVec End-to-End Vectorization Pipeline Showcase" />
  <br />
  <sub>
    <i>Rendered directly with <code>earthvec.models</code> (HiSup AFM + FFL complex frame field), <code>earthvec.core.GraphFeature</code>, and <code>earthvec.viz</code> — illustrating sliding-window tiling, geometric field representations, crisp corner-preserving polygons (including holes & rotated footprints), and topological road graphs.</i>
  </sub>
</div>

---

<a id="architecture"></a>

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Input["Geospatial & Patch Data"]
        R["Large GeoTIFF / COG / PNG"]
        V["Shapefile / GPKG / GeoJSON / COCO"]
        DS["GeoDataset (& |) · PatchDataset · TiledDataset
Synced Transforms · TargetEncoders"]
        R --> DS
        V --> DS
    end

    subgraph Models["Method Zoo (BaseVectorizer)"]
        BB["Shared Backbones
Swin · HRNetV2 · ResNet · UNet · timm"]
        PM["Polygon Methods
HoliTracer · HiSup · FFL · SegPolygon
PolyWorld · PolyBuilding"]
        LM["Line & Graph Methods
CenterlineVec · GraphVec · Sat2Graph
SAM-Road (CNN / Swin / mini ViT)"]
        BB --> PM
        BB --> LM
    end

    subgraph Post["Geometry & Stitching"]
        DEC["MCR+PST · AFM-Corner · ACM/ASM
Sinkhorn Cycles · Query Polygons · GTE
Skeleton-to-Graph · Neighbor Topology"]
        ST["PolygonStitcher (Union / NMS)
LineStitcher (Seam Snapping)"]
        DEC --> ST
    end

    subgraph Out["Outputs, Metrics & Deploy"]
        GIS["GIS Export
.gpkg · .shp · .geojson · COCO"]
        MET["Pure-Python Metrics
AP · PoLiS · C-IoU · MTA · TOPO · APLS"]
        DEP["Production
earthvec CLI · ONNX/ORT · FastAPI · Docker"]
    end

    DS --> Models --> Post --> Out
```

<details>
<summary><b>📂 Click to inspect the package layout</b></summary>

```text
EarthVec/
├── earthvec/
│   ├── core/          # GeoMeta, BoundingBox, PolygonFeature / LineFeature / GraphFeature, VectorCollection, Registry, YAML Config
│   ├── geo/           # Windowed RasterReader, VectorIO (GeoJSON/SHP/GPKG/COCO), CRS helpers, TileGrid (incl. multi-scale 1,3,6)
│   ├── datasets/      # GeoRasterDataset & GeoVectorDataset (&, |), Samplers, Synchronised Transforms, TargetEncoders, polygon/ & line/
│   ├── models/        # Shared Backbones + polygon/ (HoliTracer, HiSup, FFL, SegPolygon, PolyWorld, PolyBuilding) + line/ (CenterlineVec, GraphVec, Sat2Graph, SAM-Road)
│   ├── postprocess/   # Mask polygonization, orthogonal regularization, skeleton-graph extraction, PolygonStitcher & LineStitcher
│   ├── metrics/       # Pure-Python Polygon (IoU, COCO AP/AR, C-IoU, PoLiS, MTA, Junction) & Line (Buffer F1, TOPO, APLS, Chamfer)
│   ├── engine/        # Unified DDP + AMP Trainer & constant-memory GeoInferencePipeline
│   ├── deploy/        # ONNX exporter + numerical verifier, ORTPredictor, FastAPI service & Dockerfile
│   ├── viz/           # RGB overlays for polygons, vertices, lines, road graphs & FFL frame fields
│   └── cli.py         # `earthvec` CLI: info, list, train, predict, eval, export, convert, serve
├── configs/           # 13 YAML configs for polygon & line benchmarks
├── examples/          # End-to-end GeoTIFF inference, polygon training & road-graph training scripts
├── docs/              # Sphinx user guide & API reference
└── tests/             # 347 unit & integration tests (all runnable on CPU)
```

</details>

---

<a id="method-zoo"></a>

## 🧠 Method Zoo

| Task | Model (`MODELS`) | Reference | Paradigm & Geometric Representation | Backbones | ONNX | Configs |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Polygon** | `holitracer` | [HoliTracer (ICCV'25)](https://github.com/vvangfaye/HoliTracer) | 2-Stage Multi-Scale CAN `(1,3,6)` → MCR → VLR Sequence Tracer *(legacy ckpt compatible)* | `swin_l/b/t`, `resnet*` | ✅ | [`whu`](configs/polygon/holitracer_whubuilding.yaml) · [`glh`](configs/polygon/holitracer_glhwater.yaml) · [`vhr`](configs/polygon/holitracer_vhrroad.yaml) |
| **Polygon** | `hisup` | [HiSup (ISPRS'23)](https://github.com/SarahwXU/HiSup) | 1-Stage Pure-Python Attraction Field Map + ECA + Concave/Convex Junction Polygonization *(official ckpt compatible)* | `hrnet48/32/18`, `resnet*` | ✅ | [`crowdai`](configs/polygon/hisup_crowdai.yaml) · [`inria`](configs/polygon/hisup_inria.yaml) |
| **Polygon** | `ffl` | [FFL (CVPR'21)](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) | 1-Stage Complex $(c_0, c_2)$ Frame Field + Alignment/Smooth/Coupling Loss + `simple` / `acm` / `asm` | `resnet50/101`, `unet`, `timm` | ✅ | [`crowdai`](configs/polygon/ffl_crowdai.yaml) · [`inria`](configs/polygon/ffl_inria.yaml) |
| **Polygon** | `seg_polygon` | Built-in | U-Net Segmentation (CE + Dice) + Optional Right-Angle Building Regularization | Any backbone | ✅ | Quick baseline |
| **Polygon** | `polyworld` | PolyWorld (CVPR 2022) | Vertex Detector + AttentionalGNN + Pure-Torch Sinkhorn → Directed Polygon Cycles | `resnet34/18`, shared backbones | Raw | [`crowdai`](configs/polygon/polyworld_crowdai.yaml) |
| **Polygon** | `polybuilding` | PolyBuilding (ISPRS 2023) | DETR Queries → Normalized Polygon Coordinates + Corners; Cyclic Hungarian Matching | `resnet34/18`, shared backbones | Raw | [`crowdai`](configs/polygon/polybuilding_crowdai.yaml) |
| **Line / Graph** | `centerline_vec` | Built-in | Centerline + Orientation Field $(\cos 2\theta, \sin 2\theta)$ + Junctions → Skeleton Graph + Gap Bridging | `resnet34`, `hrnet*` | ✅ | [`spacenet3`](configs/line/centerline_spacenet.yaml) |
| **Line / Graph** | `graph_vec` | Built-in | Keypoint / Junction Detector + Pairwise Edge Adjacency Classifier → Planar `GraphFeature` | `resnet34`, `swin*` | ✅ | [`cityscale`](configs/line/graphvec_cityscale.yaml) |
| **Line / Graph** | `sat2graph` | Sat2Graph (ECCV 2020) | Dense Graph Tensor Encoding: Vertices, Offsets, Directional Edges & Vectors | `resnet34/18`, shared backbones | Raw | [`cityscale`](configs/line/sat2graph_cityscale.yaml) |
| **Line / Graph** | `sam_road` | SAM-Road (CVPR 2024-inspired) | Lightweight Keypoint + Road Dense Decoder; Neighbor Transformer Topology Classifier | `resnet18/34`, `swin_t`; mini `vit_tiny/base` | Raw | [`cityscale`](configs/line/sam_road_cityscale.yaml) |

**Registry count:** 12 names, including `holitracer_seg` and `holitracer_tracer` alongside `holitracer`. The four new method configs use `pretrained: false` for offline initialization; training data and a trained checkpoint are still required. These are EarthVec implementations, not claims of official checkpoint compatibility, SAM weight loading, or paper-level reproduction.

**ONNX scope:** all four new methods export `forward_raw` tensors, with vector decoding in Python. **PolyWorld and SAM-Road also need the SAME TRAINED PyTorch checkpoint alongside ONNX**: their learned GNN/topology decoding heads are not included in the raw exported tensors. See the [model guide](docs/source/models.md) for targets, parameters, and deployment boundaries.

---

<a id="quickstart"></a>

## ⚡ Quickstart

### 1. Installation

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

# Core library (PyTorch + pure-Python vectorization & metrics)
pip install -e .

# Recommended: geospatial I/O (GeoTIFF, Shapefile, GeoPackage, CRS reprojection)
pip install -e ".[geo]"

# Full stack (ONNX/ORT, FastAPI serving, H5 caches & dev tools)
pip install -e ".[geo,deploy,h5,dev]"
```

Verify installation and inspect all registered models, backbones, datasets, and metrics:

```bash
earthvec info
earthvec list
```

### 2. Vectorize a Large GeoTIFF in 5 Lines

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(
    model, tile_size=512, overlap=128, stitch_mode="union", device="cuda"
)
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # Preserves CRS; also supports .shp / .geojson / .coco.json
```

### 3. TorchGeo-Style Geo Algebra & Patch Datasets

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# Georeferenced GeoTIFF + GeoPackage spatial intersection (&) with online sampling
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(
    paired, RandomGeoSampler(paired, size=512, length=2000), target_encoder="hisup"
)

# Patch-based benchmark with automatic method-specific target encoding
patch_ds = build_dataset(
    {"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl"
)
```

<details>
<summary><b>🔁 Loading Existing HoliTracer & Official HiSup Pretrained Weights</b></summary>

```python
from earthvec.models.polygon.holitracer import load_legacy_holitracer_checkpoint
from earthvec.models.polygon.hisup import HiSupVectorizer

# Load legacy HoliTracer two-stage checkpoints directly into EarthVec v0.2
holi = load_legacy_holitracer_checkpoint(
    seg_path="whu_seg_best.pth",
    tracer_path="whu_tracer_best.pth",
    backbone="swin_l",
)

# Load official HiSup CrowdAI / Inria weights (bit-exact forward parity)
hisup = HiSupVectorizer(backbone="hrnet48").load_checkpoint("crowdai_hrnet48_e100.pth")
```

</details>

---

<a id="cli-deploy"></a>

## 🛠️ CLI & Deployment

EarthVec ships with a unified `earthvec` CLI covering the full train → evaluate → export → serve lifecycle:

```bash
# 1. Train (single GPU / CPU, or multi-GPU DDP with torchrun)
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# 2. Constant-memory sliding-window inference on large GeoTIFFs
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ffl.pth \
    --input ortho_30k.tif --output buildings.gpkg --tile-size 512 --overlap 128

# 3. Evaluate polygons or road networks directly from vector files
earthvec eval --pred preds.geojson --gt labels.geojson --raster ortho_30k.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta
earthvec eval --pred roads_pred.geojson --gt roads_gt.geojson --raster ortho_30k.tif --task line

# 4. Export to ONNX (auto-verified vs PyTorch) & run with ONNXRuntime
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input ortho_30k.tif --output buildings.gpkg

# 5. Convert between Shapefile / GeoJSON / GeoPackage / COCO / Mask GeoTIFF
earthvec convert --input labels.shp --raster ortho_30k.tif --output labels.coco.json

# 6. Launch HTTP vectorization microservice (FastAPI / Docker)
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --port 8000
```

<details>
<summary><b>🐳 Docker Microservice Usage</b></summary>

```bash
docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
docker run -p 8000:8000 -v $PWD/weights:/weights \
    -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
    -e EARTHVEC_WEIGHTS=/weights/hisup.pth \
    earthvec:latest

# Upload any GeoTIFF and receive georeferenced GeoJSON or GeoPackage
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=geojson" -o buildings.geojson
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=gpkg"    -o buildings.gpkg
```

</details>

---

<a id="datasets-metrics"></a>

## 📊 Datasets & Metrics

<details open>
<summary><b>📦 24 Registered Dataset Adapters & Pure-Python Evaluation Suite</b></summary>

| Category | Registered Components |
| :--- | :--- |
| **Polygon: Generic / Cache** | `coco_polygon`, `large_scene`, `holitracer_h5` |
| **Polygon: Buildings / Damage** | `crowdai`, `inria`, `spacenet_buildings`, `whu_building`, `whu_building_tiles`, `massachusetts_buildings`, `xview2`, `airs`, `open_buildings` |
| **Polygon: Land Cover / Water / Road Area** | `loveda`, `glh_water`, `vhr_road` |
| **Line: Generic / Road Networks** | `line_vector`, `spacenet3_roads`, `spacenet5_roads`, `deepglobe_roads`, `massachusetts_roads`, `cityscale`, `global_scale`, `vhr_road_centerline` |
| **Line: Rivers** | `river_centerline` |
| **Geo Algebra** | `GeoRasterDataset`, `GeoVectorDataset`, `IntersectionDataset (&)`, `UnionDataset (\|)`, `RandomGeoSampler`, `GridGeoSampler` |
| **Polygon Metrics (`METRICS["polygon"]`)** | `IoU`, `F1/Dice`, `Boundary IoU`, `COCO AP / AP50 / AP75 / APs / APm / APl / AR` *(no pycocotools required)*, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction P/R/F1` |
| **Line & Graph Metrics (`METRICS["line"]`)** | `Buffer Precision / Recall / F1 / IoU`, `TOPO (P/R/F1)`, `APLS` *(overpass-aware shortest-path similarity)*, `Chamfer`, `Hausdorff` |

</details>

Input layouts and adapter options are listed in the [dataset guide](docs/source/datasets.md). Adapters use local data; CityScale/Global-Scale pickle graphs must come from trusted sources. `open_buildings` pairs local GeoTIFFs with confidence-filtered WKT CSV/GIS footprints and CRS reprojection; `spacenet5_roads` preserves `speed_mph`/`lanes`/`bridge`; `river_centerline` accepts vectors or water masks via `medial_axis` with `mean_width_px`.

---

<a id="roadmap"></a>

## 🗺️ Roadmap

- [x] **HoliTracer** refactored into unified architecture with multi-scale `(1,3,6)` streaming & legacy checkpoint support
- [x] **Georeferenced Raster & Vector Support** (GeoTIFF/COG streaming, CRS/Affine preservation, GeoPackage/Shapefile/GeoJSON/COCO)
- [x] **HiSup & Frame Field Learning (FFL)** integrated in pure PyTorch/NumPy (exact AFM, complex frame-field losses, `simple`/`acm`/`asm` polygonizers)
- [x] **Patch-Based & Geo-Algebra Datasets** (`CrowdAI`, `Inria`, `SpaceNet`, `WHU`, `GLH`, `VHR`, `GeoRasterDataset & GeoVectorDataset`)
- [x] **Line & Road-Network Vectorization** (`LineFeature`/`GraphFeature`, `CenterlineVec`, `GraphVec`, skeleton-graph post-processing, `TOPO`/`APLS`)
- [x] **Deployment & Tooling** (`earthvec` CLI, verified ONNX/ORT pipeline, FastAPI server, Dockerfile, Sphinx docs & 347 tests)
- [x] **Four Additional Methods**: PolyWorld, PolyBuilding, Sat2Graph, and CVPR 2024-inspired lightweight SAM-Road; raw ONNX export with Python decoding
- [x] **Ten Additional Dataset Adapters**: WHU tiles, Massachusetts buildings/roads, xView2, AIRS, LoveDA, Open Buildings, Global-Scale, SpaceNet 5 roads, and river centerlines (24 total)
- [ ] **Next Wave**: Autoregressive / foundation road & polygon vectorizers (`RNGDet++`, `Pix2Poly`), TensorRT export, and QGIS plugin

---

<a id="citation"></a>

## 📖 Citation

If EarthVec or HoliTracer helps your research or engineering projects, please consider giving a ⭐ and citing:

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

## 🤝 Contributing & License

Contributions, issues, new methods, and dataset adapters are warmly welcome! Feel free to open an issue / PR or contact 📧 `wangfaye@whu.edu.cn`.

Released under the [MIT License](LICENSE).
