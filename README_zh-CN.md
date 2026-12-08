# EarthVec

[English](README.md) | 中文

**EarthVec** 是一个基于 PyTorch 原生构建的遥感影像矢量化基础库，致力于将遥感栅格影像转化为结构化地理矢量数据（**多边形 Polygon**、**折线 Polyline** 与 **平面路网/水系图 Graph**），打通深度学习训练评测（`PyTorch`）与地理信息生产流程（`Rasterio` / `Shapely` / `GeoPandas`）。

## 核心特性

- **地理优先，像素兼容**：统一的 `GeoMeta` 与 `VectorCollection`（`PolygonFeature`、`LineFeature`、`GraphFeature`）原语，既支持带 CRS/仿射坐标的超大 GeoTIFF/COG 正射影像，也无缝兼容常规 PNG/JPG 分块数据集。
- **多边形与线矢量化统一方法库**：基于轻量 `BaseVectorizer` 与 `Registry` 插件机制，内置 **HoliTracer**、**HiSup**、**Frame Field Learning (FFL)**、**SegPolygon** 以及线/图方法 **CenterlineVec**、**GraphVec**；全纯 PyTorch/NumPy 实现，无需脆弱的自定义 C++/CUDA 编译扩展。
- **双轨统一数据层**：同时支持类 TorchGeo 的地理空间数据集代数运算（`GeoRasterDataset & GeoVectorDataset` 交集/并集与 R-tree 空间索引）、分块 Patch 数据集（`CrowdAI`、`COCO`、`SpaceNet`）与大尺寸场景流式读取（`WHU-Building`、`GLH-Water`、`VHR-Road`、`Inria`、`DeepGlobe`、`CityScale`），并内置图像-矢量同步增强与按方法解耦的 `TargetEncoder`。
- **超大遥感影像流式推理与无缝拼接**：基于 `rasterio.windows.Window` 的恒定内存滑窗读取，支持 HoliTracer 多尺度上下文窗口 `(1, 3, 6)`，并内置跨瓦片 `PolygonStitcher`（融合/NMS 与接缝共线清理）与 `LineStitcher`（核心区边界端点吸附与图拓扑重建）。
- **科研评测到工程部署一体化**：纯 Python 多边形指标（`IoU`、`F1`、`COCO AP/AR`、`C-IoU`、`N-ratio`、`PoLiS`、`MTA`、`Junction F1`）与线/路网指标（`Buffer F1`、`TOPO`、`APLS`、`Chamfer`、`Hausdorff`），统一 `earthvec` CLI、经数值一致性校验的 ONNX 导出与 `ORTPredictor`，以及 FastAPI + Docker 推理微服务模板。

## 路线图

多边形矢量化方法与数据集：
- [x] 添加 [HoliTracer](https://github.com/vvangfaye/HoliTracer) 方法（重构至统一架构 `earthvec.models.polygon.holitracer`，兼容原有权重加载）。
- [x] 支持大尺寸图像的训练与推理（窗口化流式读取、多尺度上下文与跨瓦片无缝拼接）。
- [x] 支持带有坐标信息的栅格与矢量格式（GeoTIFF/COG + CRS/仿射变换 + GeoPackage/Shapefile/GeoJSON/COCO）。
- [x] 改进文档和使用流程（中英文 README、Sphinx 文档、示例脚本与统一 CLI）。
- [x] 添加 [HiSup](https://github.com/SarahwXU/HiSup) 与 [FFL](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning) 方法（纯 PyTorch/NumPy 吸引场 AFM、复数帧场损失、Simple/ACM/ASM 多边形化）。
- [x] 支持基于分块的数据集（`CrowdAI`、`COCO`、`Inria`、`SpaceNet`）以及地理数据集空间组合（`&` / `|`）。
- [x] 添加部署工具和脚本（`earthvec` 命令行工具、ONNX 导出与 ONNXRuntime 推理器、FastAPI 微服务与 Dockerfile）。

线矢量化方法与数据集：
- [x] 支持线/图矢量化基础抽象（`LineFeature`、`GraphFeature`、`BaseLineVectorizer`）、数据集预设（`SpaceNet3`、`DeepGlobe`、`CityScale`、`VHR-Road`）、基线模型（`CenterlineVec`、`GraphVec`）、骨架图后处理与拓扑评测指标（`TOPO`、`APLS`、`Buffer F1`、`Chamfer`/`Hausdorff`）。

## 总体目录结构

```text
earthvec/
├── core/          # GeoMeta、BoundingBox、Polygon/Line/Graph Feature、VectorCollection、Registry、YAML 配置
├── geo/           # 窗口流式 RasterReader、VectorIO (GeoJSON/SHP/GPKG/COCO)、CRS 工具、TileGrid
├── datasets/      # GeoRasterDataset & GeoVectorDataset、Patch/LargeScene 数据集、同步变换、TargetEncoder、polygon/ 与 line/ 预设
├── models/        # 共享骨干网络 (ResNet/Swin/HRNetV2/UNet/timm) + polygon/ (HoliTracer/HiSup/FFL/SegPolygon)
│                  # + line/ (CenterlineVec/GraphVec)
├── postprocess/   # 掩膜多边形化、直角规则化、骨架图提取与断线桥接、PolygonStitcher & LineStitcher
├── metrics/       # 纯 Python 面指标 (IoU/COCO AP/C-IoU/PoLiS/MTA/Junction) 与线指标 (Buffer F1/TOPO/APLS)
├── engine/        # 统一 DDP+AMP Trainer 与恒定内存 GeoInferencePipeline
├── deploy/        # ONNX 导出、ONNXRuntime 推理封装、FastAPI 服务与 Dockerfile
├── viz/           # 多边形、顶点、折线、路网图与帧场可视化叠加
└── cli.py         # `earthvec` 统一命令行入口: info / list / train / predict / eval / export / convert / serve
```

## 安装说明

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

# 核心基础库（PyTorch + 纯 Python 矢量化与评测）
pip install -e .

# 推荐：包含地理空间读写依赖（rasterio, geopandas, pyproj, fiona, rtree）
pip install -e ".[geo]"

# 完整安装（含 ONNX/FastAPI 部署、H5 与开发测试工具）
pip install -e ".[geo,deploy,h5,dev]"
```

验证安装并查看已注册的组件：

```bash
earthvec info
earthvec list
```

## 快速开始

### 1. 五行代码完成大尺寸 GeoTIFF 矢量化

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(
    model, tile_size=512, overlap=128, stitch_mode="union", device="cuda"
)
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # 同步保留原始 CRS，亦支持 .shp / .geojson / .coco.json
```

### 2. 数据集：地理空间组合与分块数据集

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
    build_dataset,
)

# 地理影像与矢量标签自动空间求交采样
paired = GeoRasterDataset("data/tifs/") & GeoVectorDataset("data/buildings.gpkg")
geo_ds = GeoSampleDataset(paired, RandomGeoSampler(paired, size=512, length=1000), target_encoder="hisup")

# 标准分块数据集（CrowdAI / COCO）
patch_ds = build_dataset({"type": "crowdai", "root": "data/crowdai", "split": "train"}, target_encoder="ffl")
```

### 3. 统一命令行 (`earthvec`)

```bash
# 单卡 / CPU 训练
earthvec train --config configs/polygon/hisup_crowdai.yaml --override train.batch_size=8

# 多卡 DDP 分布式训练
torchrun --nproc_per_node=4 -m earthvec.cli train --config configs/polygon/holitracer_whubuilding.yaml

# 大尺寸地理影像滑窗推理与无缝拼接
earthvec predict --config configs/polygon/ffl_inria.yaml --weights ckpt.pth \
    --input large_ortho.tif --output buildings.gpkg --tile-size 512 --overlap 128

# 多边形 / 线矢量化评测
earthvec eval --pred preds.geojson --gt labels.geojson --raster large_ortho.tif \
    --task polygon --metrics iou,f1,ap,ciou,polis,mta
earthvec eval --pred roads_pred.geojson --gt roads_gt.geojson --raster large_ortho.tif --task line

# ONNX 导出与 ONNXRuntime 推理
earthvec export --config configs/polygon/hisup_crowdai.yaml --weights ckpt.pth --output hisup.onnx
earthvec predict --config configs/polygon/hisup_crowdai.yaml --onnx hisup.onnx \
    --input large_ortho.tif --output buildings.gpkg

# 矢量 / 栅格格式互转
earthvec convert --input labels.shp --raster large_ortho.tif --output labels.coco.json

# 启动 FastAPI HTTP 推理服务
earthvec serve --config configs/polygon/hisup_crowdai.yaml --weights ckpt.pth --port 8000
```

## 已支持方法一览

| 任务 | 注册名称 (`MODELS`) | 默认骨干 | 核心特性 | 配置文件 |
|---|---|---|---|---|
| 多边形 | `holitracer` (`holitracer_seg`, `holitracer_tracer`) | `swin_l` | 多尺度上下文 `(1,3,6)` CAN + MCR + VLR 序列追踪；兼容原版权重 | `configs/polygon/holitracer_*.yaml` |
| 多边形 | `hisup` | `hrnet48` | 纯 Python 吸引场 AFM + ECA 融合 + 凹凸角点引导多边形化；兼容官方权重 | `configs/polygon/hisup_*.yaml` |
| 多边形 | `ffl` | `resnet50` / `unet` | 复数 `(c0, c2)` 帧场 + 对齐/平滑/耦合损失 + `simple`/`acm`/`asm` 多边形化 | `configs/polygon/ffl_*.yaml` |
| 多边形 | `seg_polygon` | `resnet34` | 轻量分割+多边形化基线，支持可选建筑直角规则化 | — |
| 线 / 路网 | `centerline_vec` | `resnet34` | 中心线 + 方向场 $(\cos 2\theta, \sin 2\theta)$ + 交叉点 → 骨架图提取、剪枝与断线桥接 | `configs/line/centerline_spacenet.yaml` |
| 线 / 路网 | `graph_vec` | `resnet34` | 关键节点检测 + 候选节点对边邻接分类 → 直接输出平面 `GraphFeature` | `configs/line/graphvec_cityscale.yaml` |

## 运行测试

```bash
pytest
```

## 贡献与联系

欢迎提交 Issue、PR 或功能建议！也可以直接邮件联系：`wangfaye@whu.edu.cn`。

## 许可证

MIT License，详见 [LICENSE](LICENSE)。
