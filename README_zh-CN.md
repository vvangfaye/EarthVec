<div align="center">

<img src="assets/hero_banner.jpg" width="100%" alt="EarthVec — 遥感影像矢量化基础库" />

<br />

<h1>🌍 EarthVec</h1>

<p>
  <strong>从像素到地理矢量 —— PyTorch 原生遥感影像矢量化基础库</strong>
</p>

<p>
  将任意大尺寸卫星与航空遥感影像一键转化为带坐标参考的结构化 <strong>多边形 (Polygon)</strong>、<strong>折线 (Polyline)</strong> 与 <strong>平面路网/水系图 (Graph)</strong>，打通深度学习科研（<code>PyTorch</code>）与 GIS 生产部署（<code>Rasterio</code> · <code>Shapely</code> · <code>GeoPandas</code>）。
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
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p>
  <a href="#why-earthvec">核心亮点</a> •
  <a href="#visual-pipeline">管线效果</a> •
  <a href="#architecture">架构设计</a> •
  <a href="#method-zoo">方法库</a> •
  <a href="#quickstart">快速开始</a> •
  <a href="#cli-deploy">CLI 与部署</a> •
  <a href="#datasets-metrics">数据与评测</a> •
  <a href="#roadmap">路线图</a> •
  <a href="#citation">引用</a>
</p>

</div>

---

<a id="why-earthvec"></a>

## ✨ 为什么选择 EarthVec？

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🛰️ 地理优先，像素兼容</h3>
      用统一的 <code>GeoMeta</code> + <code>VectorCollection</code> 抽象同时驾驭 <strong>50,000 × 50,000 GeoTIFF/COG</strong> 正射影像（完整保留 CRS、仿射变换、多波段与 16-bit 信息）以及常规 <code>PNG/JPG + COCO</code> 分块数据集，告别繁琐胶水脚本。
    </td>
    <td width="50%" valign="top">
      <h3>🧩 面/线统一的可插拔方法库</h3>
      基于轻量 <code>BaseVectorizer</code> + <code>Registry</code>，提供 <strong>12 个模型注册项</strong>：HoliTracer（含两个独立阶段）、HiSup、FFL、SegPolygon、<strong>PolyWorld</strong>、<strong>PolyBuilding</strong>、CenterlineVec、GraphVec、<strong>Sat2Graph</strong> 与轻量 <strong>SAM-Road</strong>，无需自定义 C++/CUDA 扩展。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🗺️ 双轨空间数据层</h3>
      融合类 TorchGeo 地理数据集代数运算（<code>GeoRasterDataset & GeoVectorDataset</code>、<code>|</code>）与 <strong>24 个已注册数据集适配器</strong>，覆盖建筑、土地覆盖、水体、道路与河流中心线，内置图像-矢量同步增强。
    </td>
    <td width="50%" valign="top">
      <h3>🚀 从论文指标到生产部署</h3>
      恒定内存流式滑窗推理 + 跨瓦片无缝 <code>PolygonStitcher</code> / <code>LineStitcher</code>，纯 Python <strong>PoLiS / C-IoU / COCO AP / MTA / TOPO / APLS</strong> 评测套件，经数值校验的 <strong>ONNX 导出</strong>、统一 <code>earthvec</code> CLI 与 <strong>FastAPI + Docker</strong> 服务化部署。
    </td>
  </tr>
</table>

---

<a id="visual-pipeline"></a>

## 🖼️ 可视化效果

<div align="center">
  <img src="assets/pipeline_showcase.png" width="100%" alt="EarthVec 端到端遥感矢量化管线可视化" />
  <br />
  <sub>
    <i>上图由 EarthVec 内置的 <code>HiSup AFM</code>、<code>FFL 复数帧场</code>、<code>GraphFeature</code> 与 <code>earthvec.viz</code> 直接渲染生成：依次展示大影像滑窗分块、几何场表示、带孔洞与旋转建筑的角点规整多边形，以及拓扑连通的 GIS 建筑与路网图。</i>
  </sub>
</div>

---

<a id="architecture"></a>

## 🏗️ 总体架构

```mermaid
flowchart LR
    subgraph Input["地理空间与分块数据层"]
        R["大尺寸 GeoTIFF / COG / PNG"]
        V["Shapefile / GPKG / GeoJSON / COCO"]
        DS["GeoDataset (& |) · PatchDataset · TiledDataset
图像-矢量同步增强 · 方法级 TargetEncoders"]
        R --> DS
        V --> DS
    end

    subgraph Models["统一方法库 (BaseVectorizer)"]
        BB["共享骨干网络
Swin · HRNetV2 · ResNet · UNet · timm"]
        PM["多边形矢量化方法
HoliTracer · HiSup · FFL · SegPolygon
PolyWorld · PolyBuilding"]
        LM["线与路网图方法
CenterlineVec · GraphVec · Sat2Graph
SAM-Road (CNN / Swin / mini ViT)"]
        BB --> PM
        BB --> LM
    end

    subgraph Post["几何解码与跨瓦片拼接"]
        DEC["MCR+PST · AFM角点引导 · ACM/ASM
Sinkhorn 环 · 查询多边形 · GTE
骨架图提取 · 邻域拓扑分类"]
        ST["PolygonStitcher (融合 / NMS)
LineStitcher (接缝端点吸附)"]
        DEC --> ST
    end

    subgraph Out["地理导出、评测与部署"]
        GIS["GIS 矢量导出
.gpkg · .shp · .geojson · COCO"]
        MET["纯 Python 评测体系
AP · PoLiS · C-IoU · MTA · TOPO · APLS"]
        DEP["工程部署
earthvec CLI · ONNX/ORT · FastAPI · Docker"]
    end

    DS --> Models --> Post --> Out
```

<details>
<summary><b>📂 点击展开完整代码目录结构</b></summary>

```text
EarthVec/
├── earthvec/
│   ├── core/          # GeoMeta、BoundingBox、Polygon/Line/GraphFeature、VectorCollection、Registry、YAML 配置
│   ├── geo/           # 窗口流式 RasterReader、VectorIO (GeoJSON/SHP/GPKG/COCO)、CRS 工具、TileGrid (含多尺度 1,3,6)
│   ├── datasets/      # GeoRasterDataset & GeoVectorDataset (&, |)、采样器、同步增强、TargetEncoders、polygon/ 与 line/
│   ├── models/        # 共享骨干 + polygon/ (HoliTracer/HiSup/FFL/SegPolygon/PolyWorld/PolyBuilding) + line/ (CenterlineVec/GraphVec/Sat2Graph/SAM-Road)
│   ├── postprocess/   # 掩膜多边形化、建筑直角规则化、骨架图提取与桥接、PolygonStitcher & LineStitcher
│   ├── metrics/       # 纯 Python 面指标 (IoU/COCO AP/C-IoU/PoLiS/MTA/Junction) 与线指标 (Buffer F1/TOPO/APLS/Chamfer)
│   ├── engine/        # 统一 DDP + AMP Trainer 与恒定内存 GeoInferencePipeline
│   ├── deploy/        # ONNX 导出与一致性校验、ORTPredictor、FastAPI 微服务与 Dockerfile
│   ├── viz/           # 多边形、顶点、折线、路网图与 FFL 帧场可视化叠加
│   └── cli.py         # 统一命令行 `earthvec`: info / list / train / predict / eval / export / convert / serve
├── configs/           # 13 套面/线标准 YAML 配置
├── examples/          # GeoTIFF 推理、多边形训练与路网图训练示例脚本
├── docs/              # Sphinx 用户指南与 API 文档
└── tests/             # 347 项单元与集成测试（CPU 全量可跑）
```

</details>

---

<a id="method-zoo"></a>

## 🧠 方法库 (Method Zoo)

| 任务 | 注册名称 (`MODELS`) | 论文与出处 | 范式与几何建模特性 | 骨干网络 | ONNX | 配置文件 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **多边形** | `holitracer` | [HoliTracer (ICCV'25)](https://github.com/vvangfaye/HoliTracer) | 两阶段多尺度上下文 CAN `(1,3,6)` → MCR → VLR 序列追踪 *(兼容原版权重)* | `swin_l/b/t`, `resnet*` | ✅ | [`whu`](configs/polygon/holitracer_whubuilding.yaml) · [`glh`](configs/polygon/holitracer_glhwater.yaml) · [`vhr`](configs/polygon/holitracer_vhrroad.yaml) |
| **多边形** | `hisup` | [HiSup (ISPRS'23)](https://github.com/SarahwXU/HiSup) | 单阶段纯 Python 吸引场 AFM + ECA 融合 + 凹凸角点引导多边形化 *(兼容官方权重)* | `hrnet48/32/18`, `resnet*` | ✅ | [`crowdai`](configs/polygon/hisup_crowdai.yaml) · [`inria`](configs/polygon/hisup_inria.yaml) |
| **多边形** | `ffl` | [FFL (CVPR'21)](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) | 单阶段复数 $(c_0, c_2)$ 帧场 + 对齐/平滑/耦合损失 + `simple` / `acm` / `asm` 解码 | `resnet50/101`, `unet`, `timm` | ✅ | [`crowdai`](configs/polygon/ffl_crowdai.yaml) · [`inria`](configs/polygon/ffl_inria.yaml) |
| **多边形** | `seg_polygon` | 内置基线 | U-Net 分割 (CE + Dice) + 可选建筑直角规则化 | 任意已注册骨干 | ✅ | 快速基线 |
| **多边形** | `polyworld` | PolyWorld (CVPR 2022) | 顶点检测 + AttentionalGNN + 纯 Torch Sinkhorn → 有向多边形环 | `resnet34/18`、共享骨干 | Raw | [`crowdai`](configs/polygon/polyworld_crowdai.yaml) |
| **多边形** | `polybuilding` | PolyBuilding (ISPRS 2023) | DETR 查询 → 归一化多边形坐标与角点；循环 Hungarian 匹配 | `resnet34/18`、共享骨干 | Raw | [`crowdai`](configs/polygon/polybuilding_crowdai.yaml) |
| **线 / 路网** | `centerline_vec` | 内置基线 | 中心线 + 方向场 $(\cos 2\theta, \sin 2\theta)$ + 交叉点 → 骨架图提取与断线桥接 | `resnet34`, `hrnet*` | ✅ | [`spacenet3`](configs/line/centerline_spacenet.yaml) |
| **线 / 路网** | `graph_vec` | 内置基线 | 关键节点检测 + 候选节点对边邻接分类 → 直接输出平面 `GraphFeature` | `resnet34`, `swin*` | ✅ | [`cityscale`](configs/line/graphvec_cityscale.yaml) |
| **线 / 路网** | `sat2graph` | Sat2Graph (ECCV 2020) | 稠密图张量编码：顶点、偏移、方向边与边向量 | `resnet34/18`、共享骨干 | Raw | [`cityscale`](configs/line/sat2graph_cityscale.yaml) |
| **线 / 路网** | `sam_road` | SAM-Road（受 CVPR 2024 方法启发） | 轻量关键点与道路稠密解码器；邻域 Transformer 拓扑分类器 | `resnet18/34`、`swin_t`；迷你 `vit_tiny/base` | Raw | [`cityscale`](configs/line/sam_road_cityscale.yaml) |

**注册数为 12**：除 `holitracer` 外，还包含 `holitracer_seg` 与 `holitracer_tracer`。四个新增方法配置均使用 `pretrained: false`，可离线初始化，但仍需训练数据与训练后的 checkpoint。它们是 EarthVec 实现，不宣称兼容官方 checkpoint、加载 SAM 权重或达到论文复现效果。

**ONNX 范围**：四个新增方法均导出 `forward_raw` 原始张量，矢量解码在 Python 中进行。**PolyWorld 与 SAM-Road 必须同时使用与 ONNX 完全相同的已训练 PyTorch checkpoint**：学习式 GNN/拓扑解码头不包含在原始导出张量中。监督目标、参数与部署边界见[模型指南](docs/source/models.md)。

---

<a id="quickstart"></a>

## ⚡ 快速开始

### 1. 安装

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

# 核心基础库（PyTorch + 纯 Python 矢量化与评测）
pip install -e .

# 推荐：包含地理空间 I/O（GeoTIFF、Shapefile、GeoPackage、坐标重投影）
pip install -e ".[geo]"

# 完整安装（含 ONNX/ORT、FastAPI 部署、H5 缓存与开发测试工具）
pip install -e ".[geo,deploy,h5,dev]"
```

验证安装并查看所有已注册的模型、骨干、数据集与评测指标：

```bash
earthvec info
earthvec list
```

### 2. 五行代码完成大尺寸 GeoTIFF 矢量化

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(
    model, tile_size=512, overlap=128, stitch_mode="union", device="cuda"
)
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # 自动保留原始 CRS，亦支持 .shp / .geojson / .coco.json
```

### 3. 类 TorchGeo 地理空间代数与分块数据集

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# 地理影像与矢量标签自动空间求交 (&) 并在线采样
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(
    paired, RandomGeoSampler(paired, size=512, length=2000), target_encoder="hisup"
)

# 标准分块数据集（自动挂载对应方法的监督编码器）
patch_ds = build_dataset(
    {"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl"
)
```

<details>
<summary><b>🔁 加载原有 HoliTracer 与官方 HiSup 预训练权重</b></summary>

```python
from earthvec.models.polygon.holitracer import load_legacy_holitracer_checkpoint
from earthvec.models.polygon.hisup import HiSupVectorizer

# 直接加载旧版 HoliTracer 两阶段权重到 EarthVec v0.2
holi = load_legacy_holitracer_checkpoint(
    seg_path="whu_seg_best.pth",
    tracer_path="whu_tracer_best.pth",
    backbone="swin_l",
)

# 加载官方 HiSup CrowdAI / Inria 预训练权重（前向逐元素严格对齐）
hisup = HiSupVectorizer(backbone="hrnet48").load_checkpoint("crowdai_hrnet48_e100.pth")
```

</details>

---

<a id="cli-deploy"></a>

## 🛠️ 命令行与部署

EarthVec 提供统一的 `earthvec` CLI，贯通「训练 → 评测 → 导出 → 服务化部署」全流程：

```bash
# 1. 训练（单卡 / CPU，或使用 torchrun 多卡 DDP 分布式训练）
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# 2. 超大 GeoTIFF 恒定内存流式滑窗推理与无缝拼接
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ffl.pth \
    --input ortho_30k.tif --output buildings.gpkg --tile-size 512 --overlap 128

# 3. 直接对预测矢量文件执行多边形 / 路网评测
earthvec eval --pred preds.geojson --gt labels.geojson --raster ortho_30k.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta
earthvec eval --pred roads_pred.geojson --gt roads_gt.geojson --raster ortho_30k.tif --task line

# 4. ONNX 导出（自动校验数值一致性）与 ONNXRuntime 推理
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input ortho_30k.tif --output buildings.gpkg

# 5. Shapefile / GeoJSON / GeoPackage / COCO / Mask 栅格互转
earthvec convert --input labels.shp --raster ortho_30k.tif --output labels.coco.json

# 6. 启动 HTTP 矢量化微服务（FastAPI / Docker）
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights hisup.pth --port 8000
```

<details>
<summary><b>🐳 Docker 推理服务部署示例</b></summary>

```bash
docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
docker run -p 8000:8000 -v $PWD/weights:/weights \
    -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
    -e EARTHVEC_WEIGHTS=/weights/hisup.pth \
    earthvec:latest

# 上传任意 GeoTIFF 即可获取带坐标系的 GeoJSON 或 GeoPackage 矢量结果
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=geojson" -o buildings.geojson
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=gpkg"    -o buildings.gpkg
```

</details>

---

<a id="datasets-metrics"></a>

## 📊 数据集与评测指标

<details open>
<summary><b>📦 24 个已注册数据集适配器 & 纯 Python 全套评测指标</b></summary>

| 类别 | 已注册组件 |
| :--- | :--- |
| **多边形：通用 / 缓存** | `coco_polygon`, `large_scene`, `holitracer_h5` |
| **多边形：建筑 / 损毁** | `crowdai`, `inria`, `spacenet_buildings`, `whu_building`, `whu_building_tiles`, `massachusetts_buildings`, `xview2`, `airs`, `open_buildings` |
| **多边形：土地覆盖 / 水体 / 道路面** | `loveda`, `glh_water`, `vhr_road` |
| **线：通用 / 路网** | `line_vector`, `spacenet3_roads`, `spacenet5_roads`, `deepglobe_roads`, `massachusetts_roads`, `cityscale`, `global_scale`, `vhr_road_centerline` |
| **线：河流** | `river_centerline` |
| **地理代数数据层** | `GeoRasterDataset`, `GeoVectorDataset`, `IntersectionDataset (&)`, `UnionDataset (\|)`, `RandomGeoSampler`, `GridGeoSampler` |
| **多边形指标 (`METRICS["polygon"]`)** | `IoU`, `F1/Dice`, `Boundary IoU`, `COCO AP / AP50 / AP75 / APs / APm / APl / AR` *(免 pycocotools)*, `C-IoU`, `N-ratio`, `PoLiS`, `MTA`, `Junction P/R/F1` |
| **线与路网指标 (`METRICS["line"]`)** | `Buffer Precision / Recall / F1 / IoU`, `TOPO (P/R/F1)`, `APLS` *(支持立交桥切向区分的最短路径相似度)*, `Chamfer`, `Hausdorff` |

</details>

输入布局与选项详见[数据集指南](docs/source/datasets.md)。适配器读取本地数据；CityScale/Global-Scale 的 pickle 图必须来自可信来源。`open_buildings` 将本地 GeoTIFF 与按置信度筛选的 WKT CSV/GIS 建筑轮廓配对并重投影 CRS；`spacenet5_roads` 保留 `speed_mph`/`lanes`/`bridge`；`river_centerline` 支持矢量或水体掩膜，通过 `medial_axis` 提取中心线并记录 `mean_width_px`。

---

<a id="roadmap"></a>

## 🗺️ 路线图

- [x] **HoliTracer** 重构接入统一架构，支持 `(1,3,6)` 多尺度流式滑窗与原版权重兼容
- [x] **地理坐标栅格与矢量支持**（GeoTIFF/COG 窗口流式读取、CRS/仿射变换保持、GPKG/SHP/GeoJSON/COCO）
- [x] **HiSup 与 Frame Field Learning (FFL)** 纯 PyTorch/NumPy 完整实现（精确 AFM、复数帧场损失、`simple`/`acm`/`asm`）
- [x] **分块与地理代数数据集**（`CrowdAI`、`Inria`、`SpaceNet`、`WHU`、`GLH`、`VHR`、`GeoRasterDataset & GeoVectorDataset`）
- [x] **线与路网矢量化模块**（`LineFeature`/`GraphFeature`、`CenterlineVec`、`GraphVec`、骨架图提取桥接、`TOPO`/`APLS`）
- [x] **工程化部署与工具链**（`earthvec` CLI、ONNX/ORT 流水线、FastAPI 服务、Dockerfile、Sphinx 文档与 347 项单测）
- [x] **新增四个方法**：PolyWorld、PolyBuilding、Sat2Graph 与受 CVPR 2024 启发的轻量 SAM-Road；原始张量 ONNX 导出与 Python 解码
- [x] **新增十个数据集适配器**：WHU 分块、Massachusetts 建筑/道路、xView2、AIRS、LoveDA、Open Buildings、Global-Scale、SpaceNet 5 路网与河流中心线（共 24 个）
- [ ] **下一阶段规划**：自回归/基础模型线面矢量化方法（`RNGDet++`、`Pix2Poly`）、TensorRT 加速与 QGIS 插件

---

<a id="citation"></a>

## 📖 引用

如果 EarthVec 或 HoliTracer 对你的研究或工程有所帮助，欢迎点亮 ⭐ 并引用：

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

## 🤝 贡献与开源协议

非常欢迎提交 Issue、PR、新方法或数据集适配！也可以直接联系 📧 `wangfaye@whu.edu.cn`。

本项目基于 [MIT License](LICENSE) 开源。
