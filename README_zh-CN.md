<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
  <img src="assets/logo-light.svg" height="66" alt="EarthVec" />
</picture>

<br />

<p>
  <strong>PyTorch 原生遥感影像矢量化基础库 —— 将遥感栅格转化为结构化多边形、折线与平面路网图</strong>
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
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#architecture">架构设计</a> &nbsp;·&nbsp;
  <a href="#quickstart">快速开始</a> &nbsp;·&nbsp;
  <a href="#method-zoo">方法库</a> &nbsp;·&nbsp;
  <a href="#datasets--metrics">数据与指标</a> &nbsp;·&nbsp;
  <a href="#cli--deployment">CLI 与部署</a> &nbsp;·&nbsp;
  <a href="#citation">引用</a>
</p>

<br />

<img src="assets/hero_banner.jpg" width="100%" alt="高分正射遥感城景过渡至带坐标系的建筑多边形、角点与拓扑路网图" />

</div>

<br />

**EarthVec** 打通 PyTorch 深度学习与 GIS 生产生态（`Rasterio`、`Shapely`、`GeoPandas`），提供从原始遥感正射影像到拓扑合法、保留坐标参考的地理矢量数据的一体化基础库。

- **地理优先，像素兼容** — 统一的 `GeoMeta` 与 `VectorCollection`（`PolygonFeature`、`LineFeature`、`GraphFeature`）同时支持 50,000 × 50,000 GeoTIFF/COG（保留 CRS、仿射变换、Worldfile 与 16-bit 多波段）及普通 `PNG/JPG + COCO` 基准。
- **12 个模型，纯 PyTorch 实现** — 通过 `BaseVectorizer` + `Registry` 统一封装两阶段（`HoliTracer`）、几何场（`HiSup`、`FFL`）、图与查询（`PolyWorld`、`PolyBuilding`）以及路网图（`Sat2Graph`、`SAM-Road`、`CenterlineVec`、`GraphVec`）方法，零自定义 C++/CUDA 扩展编译。
- **24 套数据集 + 空间代数** — 融合类 TorchGeo 地理集合运算（`GeoRasterDataset & GeoVectorDataset`、`&`/`|`）、覆盖建筑/地物/水体/路网/河道的 24 套内置数据集与图像-矢量同步增强。
- **科研评测到工程部署** — 恒定内存流式滑窗推理 + 跨瓦片 `PolygonStitcher`/`LineStitcher`，纯 Python `AP`/`PoLiS`/`C-IoU`/`MTA`/`TOPO`/`APLS` 评测、`earthvec` 统一 CLI、ONNX/ORT 导出及 FastAPI + Docker 服务化模板。

---

<a id="architecture"></a>

## 架构设计

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-light.svg" width="100%" alt="EarthVec 四层架构图" />
  </picture>
</div>

<details>
<summary>查看包目录结构</summary>

```text
earthvec/
├── core/          # GeoMeta、BoundingBox、Polygon/Line/GraphFeature、VectorCollection、Registry、YAML 配置
├── geo/           # 窗口流式 RasterReader、VectorIO (GPKG/SHP/GeoJSON/COCO)、CRS 工具、TileGrid
├── datasets/      # GeoDataset (&, |)、采样器、同步增强、13 类 TargetEncoder、24 套面/线数据集
├── models/        # 20 个共享骨干网络 + 12 个面/线/路网矢量化模型
├── postprocess/   # 掩膜多边形化、建筑直角规则化、骨架图提取、PolygonStitcher & LineStitcher
├── metrics/       # 纯 Python 面指标 (IoU/COCO AP/C-IoU/PoLiS/MTA/Junction) 与线指标 (Buffer F1/TOPO/APLS)
├── engine/        # DDP + AMP 训练器与恒定内存 GeoInferencePipeline
├── deploy/        # ONNX 导出与校验、ORTPredictor、FastAPI 微服务与 Dockerfile
├── viz/           # 多边形、顶点、路网图与 FFL 帧场可视化叠加
└── cli.py         # 统一命令行 `earthvec`: info / list / train / predict / eval / export / convert / serve
```

</details>

---

<a id="quickstart"></a>

## 快速开始

### 安装

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

pip install -e .                  # 核心库（PyTorch + 纯 Python 矢量化与评测）
pip install -e ".[geo]"           # + 地理空间 I/O（GeoTIFF、Shapefile、GeoPackage、CRS 重投影）
pip install -e ".[geo,deploy,h5]" # + ONNX/ORT、FastAPI 部署与 HDF5 缓存
```

验证环境并查看全部已注册组件：

```bash
earthvec info && earthvec list
```

### 五行代码完成大尺寸 GeoTIFF 矢量化

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(model, tile_size=512, overlap=128, stitch_mode="union")
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # 保留原始 CRS，亦支持 .shp / .geojson / .coco.json
```

### 地理空间代数与分块数据集

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# 在 GeoTIFF 影像与 GeoPackage 标签的空间交集上在线采样
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(paired, RandomGeoSampler(paired, size=512, length=2000), target_encoder="hisup")

# 分块数据集并自动挂载对应方法的目标编码器
patch_ds = build_dataset({"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl")
```

<details>
<summary>加载旧版 HoliTracer 与官方 HiSup 预训练权重</summary>

```python
from earthvec.models.polygon.holitracer import load_legacy_holitracer_checkpoint
from earthvec.models.polygon.hisup import HiSupVectorizer

# 严格加载已有两阶段 HoliTracer 权重
holi = load_legacy_holitracer_checkpoint(
    seg_path="whu_seg_best.pth",
    tracer_path="whu_tracer_best.pth",
    backbone="swin_l",
)

# 加载官方 HiSup CrowdAI / Inria 权重
hisup = HiSupVectorizer(backbone="hrnet48").load_checkpoint("crowdai_hrnet48_e100.pth")
```

</details>

---

<a id="method-zoo"></a>

## 方法库

| 任务 | 注册模型 | 论文 / 范式 | 骨干网络 | 配置文件 |
| :--- | :--- | :--- | :--- | :--- |
| 多边形 | `holitracer` | [HoliTracer (ICCV'25)](https://github.com/vvangfaye/HoliTracer) · 多尺度 CAN `(1,3,6)` + MCR + VLR 序列追踪 | `swin_l/b/t`, `resnet*` | [`whu`](configs/polygon/holitracer_whubuilding.yaml) · [`glh`](configs/polygon/holitracer_glhwater.yaml) · [`vhr`](configs/polygon/holitracer_vhrroad.yaml) |
| 多边形 | `hisup` | [HiSup (ISPRS'23)](https://github.com/SarahwXU/HiSup) · 纯 Python 吸引场 AFM + ECA + 凹凸角点 | `hrnet48/32/18`, `resnet*` | [`crowdai`](configs/polygon/hisup_crowdai.yaml) · [`inria`](configs/polygon/hisup_inria.yaml) |
| 多边形 | `ffl` | [FFL (CVPR'21)](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) · 复数 $(c_0, c_2)$ 帧场 + `simple`/`acm`/`asm` | `resnet50/101`, `unet`, `timm` | [`crowdai`](configs/polygon/ffl_crowdai.yaml) · [`inria`](configs/polygon/ffl_inria.yaml) |
| 多边形 | `polyworld` | PolyWorld (CVPR'22) · 角点检测 + AttentionalGNN + Sinkhorn 置换环 | `resnet*`, 共享骨干 | [`crowdai`](configs/polygon/polyworld_crowdai.yaml) |
| 多边形 | `polybuilding` | PolyBuilding (ISPRS'23) · DETR 多边形查询 + 循环匈牙利匹配 | `resnet*`, 共享骨干 | [`crowdai`](configs/polygon/polybuilding_crowdai.yaml) |
| 多边形 | `seg_polygon` | 内置基线 · U-Net 分割 + 可选建筑直角规则化 | 任意已注册骨干 | — |
| 线 / 路网 | `sat2graph` | Sat2Graph (ECCV'20) · 稠密图张量编码 (GTE) | `resnet*`, 共享骨干 | [`cityscale`](configs/line/sat2graph_cityscale.yaml) |
| 线 / 路网 | `sam_road` | SAM-Road (CVPRW'24) · 双路掩膜解码 + TopoNet 邻域 Transformer | `resnet*`, `swin_t`, `vit_tiny/base` | [`cityscale`](configs/line/sam_road_cityscale.yaml) |
| 线 / 路网 | `centerline_vec` | 内置基线 · 中心线 + 方向场 $(\cos 2\theta, \sin 2\theta)$ + 断线桥接 | `resnet34`, `hrnet*` | [`spacenet3`](configs/line/centerline_spacenet.yaml) |
| 线 / 路网 | `graph_vec` | 内置基线 · 关键节点检测 + 候选边邻接分类 | `resnet34`, `swin*` | [`cityscale`](configs/line/graphvec_cityscale.yaml) |

<sub>共注册 12 个模型（含分阶段 <code>holitracer_seg</code> 与 <code>holitracer_tracer</code>）。全部模型均支持导出 <code>forward_raw</code> 至 ONNX 并搭配 Python 矢量解码，详细参数与部署说明见 <a href="docs/source/models.md">模型指南</a>。</sub>

### 七篇论文的复现配置

| 方法 | 数据集 / YAML | 架构 | 参数量 | 权重加载入口 |
| :--- | :--- | :--- | ---: | :--- |
| HiSup | [CrowdAI](configs/polygon/hisup_crowdai.yaml) · [Inria](configs/polygon/hisup_inria.yaml) | HRNetV2-W48 | 74.29M | `HiSupVectorizer.from_official(dataset)` |
| FFL | [CrowdAI](configs/polygon/ffl_crowdai.yaml) / [Inria](configs/polygon/ffl_inria_unet16.yaml) | UResNet-101 / UNet16 | 74.64M / 1.97M | `FFLVectorizer.from_official(path)` |
| HoliTracer | [WHU](configs/polygon/holitracer_whubuilding.yaml) · [GLH](configs/polygon/holitracer_glhwater.yaml) · [VHR](configs/polygon/holitracer_vhrroad.yaml) | 2 × Swin-L | 506.97M | `load_legacy_holitracer_checkpoint(seg_path, tracer_path)` |
| PolyWorld | [CrowdAI](configs/polygon/polyworld_crowdai_paper.yaml) | R2U-Net | 39.44M | `PolyWorldVectorizer.from_official(directory)` |
| PolyBuilding | [CrowdAI](configs/polygon/polybuilding_crowdai_paper.yaml) · [Inria](configs/polygon/polybuilding_inria_paper.yaml) | ResNet-50 · 四尺度 Deformable DETR | 40.44M | `load_state_dict` (EarthVec 训练权重) |
| Sat2Graph | [CityScale](configs/line/sat2graph_cityscale_paper.yaml) · [SpaceNet](configs/line/sat2graph_spacenet_paper.yaml) | DLA · 19ch GTE | 55.28M | `load_state_dict` (EarthVec 训练权重) |
| SAM-Road | [CityScale](configs/line/sam_road_cityscale_paper.yaml) / [SpaceNet](configs/line/sam_road_spacenet_paper.yaml) | SAM ViT-B · `sam_vit_b` (512 / 256 px) | 87.82M / 87.21M | `SAMRoadVectorizer.from_official(path)` · `load_sam_backbone(path)` (仅编码器) |

[注册表](tools/reproduce/paper_registry.py)中的论文目标值仅供参考。实际评测需提供对应的带标注数据划分与权重。在仓库根目录运行[复现工具](tools/reproduce/README.md)。

```bash
export EARTHVEC_DATA_ROOT=/path/to/data EARTHVEC_WEIGHTS_ROOT=/path/to/models
python tools/reproduce/check_readiness.py --output-md readiness.md --output-json readiness.json
python tools/reproduce/eval_paper.py --paper holitracer --dataset whu_building --split test \
  --seg-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/seg/best_model.pth" \
  --tracer-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/vector/best_model.pth" \
  --device cpu --output-json whu.json
```

大内存 Linux 主机出现内存碎片、NumPy 2.x 因透明大页产生延迟抖动时，可在启动 Python 前执行 `export NUMPY_MADVISE_HUGEPAGE=0`。

#### 六篇论文的真实数据全量评测 · 2026-12-16

HiSup、PolyWorld、FFL 和 SAM-Road 使用官方 PyTorch 权重。Sat2Graph 和 PolyBuilding 在两张 RTX 6000 Ada 上用 EarthVec 从头训练，未加载已有的任务权重。全量评测分数均为百分数。

**建筑轮廓** · CrowdAI `val` 含 60,317 张图、515,364 栋标注建筑，Inria `val` 含 25 景。FFL 在两个数据集上均使用 UResNet-101。

| 方法 | 验证集与推理设置 | 指标 | EarthVec | 论文 |
| :--- | :--- | :--- | :--- | :--- |
| HiSup (ISPRS 2023) | CrowdAI | AP / AP50 / AP75 | **79.25 / 91.44 / 85.03** | 79.4 / 92.7 / 85.3 |
| HiSup | Inria | 像素 IoU / F1 / Acc | **79.43 / 88.53 / 96.89** | — |
| PolyWorld (CVPR 2022) | CrowdAI · `.train()` BN, B=6 | AP / AP50 / AP75 | **66.27 / 88.94 / 73.35** | 63.3 / 88.6 / 70.5 |
| FFL (CVPR 2021) | CrowdAI · `simple` | AP / AP50 / AP75 | **61.61 / 87.16 / 71.25** | 61.3 / — / — |
| FFL | Inria · 单通道 EDT 融合 | 多边形 IoU / F1 / Acc | **76.63 / 86.77 / 96.18** | — |
| PolyBuilding (ISPRS 2023) | CrowdAI · 96 点完整轮廓 | AP / AP50 / AP75 | **58.47 / 92.76 / 68.97** | 78.7 / 96.3 / 89.2 |
| PolyBuilding | CrowdAI · 一维角点 NMS | AP / AP50 / AP75 | **49.46 / 89.04 / 53.08** | 78.7 / 96.3 / 89.2 |

**PolyBuilding** · 两行使用同一份权重。YAML 默认启用一维角点 NMS，设置 `score_threshold=0.10`、`corner_threshold=0.05`。要输出完整轮廓，设置 `score_threshold=0.05`、`corner_threshold=0.0`、`corner_nms=false`。

训练采用 DDP 和 ImageNet 预训练的 ResNet-50，使用 CrowdAI 全部 28 万张训练图，先训练轮廓 20 轮，再精修角点 10 轮。完整轮廓的 AP50 达 92.76%，但在 IoU 0.85–0.95 时精度下降。与论文的 AP 差距可能与训练周期较短（30 轮对 150 轮）、每个查询使用固定参考点且解码层间缺少框与顶点的迭代精修，以及单查询角点头采用未加权 BCE 有关。

**路网** · 完整 `test` 划分。Go 风格 APLS 和 EarthVec 调和平均 APLS 使用同一批预测，论文列为 APLS。

| 方法 | 测试集 | Go 风格 APLS | EarthVec APLS | TOPO-F1 | Buffer-F1 | 论文 APLS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SAM-Road (CVPRW 2024) | CityScale · 27 景 | **65.19** | 61.26 | 80.20 | 82.40 | 68.37 |
| SAM-Road | SpaceNet 1 m · 382 景 | **68.65** | 61.65 | 80.71 | 81.16 | 71.6 |
| Sat2Graph (ECCV 2020) | SpaceNet 1 m · 382 景 | **69.31** | 63.14 | 75.36 | 81.16 | 64.43 |
| Sat2Graph | CityScale · 27 景 | **63.25** | 58.37 | 73.86 | 81.10 | 63.14 |

- **SAM-Road** 在两个数据集上均使用 `sam_road_scene()` 两阶段全图推理，设置 `--patches-per-edge 16`。公开的 CityScale 划分含 27 景测试图，SAM-Road 论文报告 29 景。
- **Sat2Graph** 在 SpaceNet 和 CityScale 上分别从头训练 250 轮和 180 轮。设置 `vertex_threshold=0.008`、`edge_threshold=0.08` 后，Go 风格 APLS 与论文值的差分别为 **+4.88** 和 **+0.11 个百分点**。SpaceNet 全部 382 景均完成推理，其中 380 景计入 Go 风格 APLS。

**CrowdAI 子集** · `val-small` 含 1,820 张图。FFL `acm` 单独抽取 200 张图评测。横线表示未列出该指标。

| 方法 | AP (%) | IoU (%) | PoLiS (px) | CIoU (%) | MTA (°) | N-ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HiSup | — | — | 0.697 | 88.29 | 31.54 | 1.023 |
| PolyWorld | — | — | 0.929 | 86.78 | 30.85 | 0.899 |
| FFL · `acm` | 61.72 | — | 1.935 | 72.22 | 33.30 | — |
| PolyBuilding · 96 点完整轮廓 | 57.70 | 77.14 | 2.61 | — | — | — |
| PolyBuilding · 一维角点 NMS | — | 76.52 | 2.87 | 54.77 | 42.18 | 1.84 |

**HoliTracer（ICCV 2025）** · 官方权重 6/6 均通过 `strict=True` 加载，并在 [WHU-Building 两个代表性场景](#whu-spot-check)上完成端到端验证。全部 40 景的评测不在本次复现范围内。

---

<a id="datasets--metrics"></a>

## 数据与指标

| 类别 | 已注册数据集与指标 |
| :--- | :--- |
| **建筑与地物面 (15)** | `crowdai`, `coco_polygon`, `inria`, `spacenet_buildings`, `whu_building`, `whu_building_tiles`, `glh_water`, `vhr_road`, `massachusetts_buildings`, `xview2`, `airs`, `loveda`, `open_buildings`, `large_scene`, `holitracer_h5` |
| **路网与水系线 (9)** | `line_vector`, `spacenet3_roads`, `spacenet5_roads`, `deepglobe_roads`, `cityscale`, `global_scale`, `massachusetts_roads`, `vhr_road_centerline`, `river_centerline` |
| **地理集合代数** | `GeoRasterDataset`, `GeoVectorDataset`, `IntersectionDataset (&)`, `UnionDataset (\|)`, `RandomGeoSampler`, `GridGeoSampler` |
| **多边形评测指标** | `IoU`, `F1`, `Boundary IoU`, `COCO AP / AP50 / AP75 / APs / APm / APl / AR`, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction P/R/F1` |
| **线与路网指标** | `Buffer Precision / Recall / F1 / IoU`, `TOPO (P/R/F1)`, `APLS`, `Chamfer`, `Hausdorff` |

各数据集期望目录结构与参数详见 [数据集指南](docs/source/datasets.md)。

---

<a id="cli--deployment"></a>

## CLI 与部署

```bash
# 训练（单卡 / CPU，或 torchrun 多卡 DDP 分布式）
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# 大尺寸 GeoTIFF 流式滑窗推理与无缝拼接
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ffl.pth \
    --input ortho.tif --output buildings.gpkg --tile-size 512 --overlap 128

# 多边形 / 路网矢量评测
earthvec eval --pred preds.geojson --gt labels.geojson --raster ortho.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta

# ONNX 导出与 ONNXRuntime 推理
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input ortho.tif --output buildings.gpkg

# Shapefile / GeoJSON / GeoPackage / COCO / Mask 互转
earthvec convert --input labels.shp --raster ortho.tif --output labels.coco.json

# 启动 FastAPI HTTP 推理服务
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --port 8000
```

<details>
<summary>Docker 微服务部署</summary>

```bash
docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
docker run -p 8000:8000 -v $PWD/weights:/weights \
    -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
    -e EARTHVEC_WEIGHTS=/weights/hisup.pth \
    earthvec:latest

curl -F "file=@tile.tif" "http://localhost:8000/predict?format=gpkg" -o buildings.gpkg
```

</details>

### ORTPredictor GPU 推理

使用与 ONNX 导出相同的模型配置和权重。以下示例将 `forward_raw` 输出留在 CUDA 上，供 GPU 后处理使用。第二个会话优先使用 TensorRT，CUDA 和 CPU 作为回退。[TensorRT EP 选项](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

```python
from earthvec import build_model
from earthvec.core.config import load_config
from earthvec.deploy import ORTPredictor

cfg = load_config("configs/polygon/hisup_crowdai.yaml")
model = build_model(cfg.model.to_dict(), checkpoint="hisup.pth", pretrained=False).to("cuda:0")
fallback = ["CUDAExecutionProvider", "CPUExecutionProvider"]
options = dict(use_iobinding=True, cudnn_conv_algo_search="HEURISTIC", use_tf32=False)

cuda = ORTPredictor("hisup.onnx", model, providers=fallback, **options)
trt = ORTPredictor(
    "hisup.onnx",
    model,
    providers=[
        ("TensorrtExecutionProvider", {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "./trt-cache/hisup",
        }),
        *fallback,
    ],
    **options,
)
```

### 部署性能实测

**2026-12-11 · NVIDIA L20 48 GB · `6eda810` · PyTorch 2.6.0 / ONNX Runtime 1.23.2 / TensorRT 10.16。** 每格为 512 × 512 合成输入下 `forward_raw` 的 **B=1 平均延迟（ms）/ B=4 吞吐（瓦片/秒）**。HoliTracer 每个瓦片使用三个视图。计时排除引擎构建、矢量解码、拼接及栅格 I/O。**—** 表示原始数据中无 TensorRT 测量值。

| 方法 | 骨干网络 | PyTorch AMP FP16 | ORT CUDA FP32 + IOBinding | TensorRT EP FP16 + IOBinding |
| :--- | :--- | ---: | ---: | ---: |
| `seg_polygon` | `resnet34` | 3.230 / 428.64 | 3.764 / 305.60 | 1.233 / 1051.79 |
| `hisup` | `hrnet48` | 20.589 / 97.91 | 17.940 / 61.23 | 6.864 / 195.03 |
| `ffl` | `resnet101` | 8.025 / 170.40 | 8.604 / 116.75 | 2.741 / 426.97 |
| `holitracer_swin_t` | `swin_t` | 27.129 / 67.68 | 31.781 / 35.03 | 8.652 / 128.48 |
| `holitracer_swin_l` | `swin_l` | 54.062 / 20.81 | 85.102 / 11.51 | 23.425 / 44.75 |
| `polybuilding` | `resnet18` | 3.862 / 1003.31 | 1.858 / 1081.68 | 0.811 / 2986.30 |
| `polyworld` | `resnet18` | 1.939 / 1377.30 | 1.707 / 1005.05 | — |
| `centerline_vec` | `resnet34` | 4.549 / 238.21 | 6.226 / 152.71 | — |
| `graph_vec` | `resnet34` | 4.638 / 228.69 | 6.538 / 145.81 | 2.047 / 559.08 |
| `sat2graph` | `resnet18` | 1.888 / 1399.28 | 1.687 / 1016.22 | — |
| `sam_road` | `vit_tiny` | 1.465 / 2729.03 | 0.847 / 2550.35 | 0.454 / 6823.65 |

- **CUDA 计算图验证** · 两个 HoliTracer 变体及 PolyBuilding 经 CUDA EP 优化后的计算图均有零个 `Memcpy` 节点。HiSup、FFL 和 PolyBuilding 也已在 `HEURISTIC` 和 `use_tf32=False` 下验证 B=1 和 B=4。
- **RTX 6000 Ada 扩展性** · 两张 48 GB 卡在每卡 B=4 时的合计吞吐约为单卡的 **1.98×**（HiSup 1.977×、FFL 1.978×）。单卡 B=1 的 ORT CUDA IOBinding 相比 16 线程 ORT CPU 实现了 14.61–39.09× 加速。
- **CPU 拼接与流式处理** · `PolygonStitcher` 在 32 × 32 网格（1,024 个瓦片）上耗时 **1.00 秒**。STRtree `LineStitcher` 在 64 × 64 网格（4,096 个瓦片）上耗时 **1.51 秒**，比 `329f0c8` 快 **4.06×**。使用阈值检测器对 8,192 × 8,192 合成 GeoTIFF 进行窗口流式处理，结束时的 RSS 为 **503.3 MB**。

### 论文配置在 RTX 6000 Ada 上的实测

**2026-12-12 · NVIDIA RTX 6000 Ada · B=1 · ONNX opset 17.** 按各配置的实际输入尺寸记录前向延迟（毫秒）。这批数据采集于 SAM 相对位置索引优化之前。

| 配置 | 输入（像素） | PyTorch AMP | ORT CUDA FP32 + IOBinding |
| :--- | ---: | ---: | ---: |
| `ffl_inria_unet16` | 512 × 512 | 1.70 | 2.08 |
| `polyworld_crowdai_paper` | 320 × 320 | 4.34 | 12.63 |
| `sat2graph_cityscale_paper` | 352 × 352 | 6.37 | 8.98 |
| `ffl_crowdai` | 300 × 300 | 6.83 | 8.72 |
| `sam_road_cityscale_paper` | 512 × 512 | 7.80 | 14.67 |
| `polybuilding_crowdai_paper` | 320 × 320 | 14.79 | 10.23 |

<a id="whu-spot-check"></a>

### HoliTracer（ICCV 2025）在 WHU-Building 上的抽样校验

使用发布权重进行**两景抽样校验**，覆盖 `150000_340000.jpg`（1,330 栋）和 `150000_220000.jpg`（446 栋），共 1,776 栋建筑。仅论文行覆盖全部 40 景。

| 来源 | PoLiS (px) ↓ | CIoU ↑ | AP ↑ | IoU ↑ | F1 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| EarthVec · 2 景 | 3.56 | 81.53% | 59.91% | 92.55% | 96.12% |
| [论文 Table 1](https://arxiv.org/abs/2507.16251) · 40 景 | 3.63 | 82.30% | 61.07% | 91.60% | 95.41% |

---

<a id="citation"></a>

## 引用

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

## 贡献与协议

欢迎提交 Issue、PR 或新方法/数据集适配（`wangfaye@whu.edu.cn`）。基于 [MIT License](LICENSE) 开源。
