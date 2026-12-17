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
  <img src="https://img.shields.io/badge/tests-500%20passed-059669?style=flat" alt="500 tests passed" />
  <a href="https://arxiv.org/abs/2507.16251"><img src="https://img.shields.io/badge/ICCV'25-HoliTracer-0284c7?style=flat" alt="HoliTracer ICCV 2025" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-475569?style=flat" alt="MIT License" /></a>
</p>

<p>
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#architecture">架构设计</a> &nbsp;·&nbsp;
  <a href="#quickstart">快速开始</a> &nbsp;·&nbsp;
  <a href="#method-zoo">方法库</a> &nbsp;·&nbsp;
  <a href="#benchmarks">基准结果</a> &nbsp;·&nbsp;
  <a href="#datasets--metrics">数据与指标</a> &nbsp;·&nbsp;
  <a href="#citation">引用</a>
</p>

<br />

<img src="assets/hero_banner.jpg" width="100%" alt="高分正射遥感城景过渡至带坐标系的建筑多边形、角点与拓扑路网图" />

</div>

**EarthVec** 将卫星影像转为 GIS 矢量图层，保留原始坐标参考系。

- **大幅影像** · 流式读取 50,000 × 50,000 的 GeoTIFF，跨瓦片拼接多边形与路网图。
- **12 个 PyTorch 模型** · 统一训练与评测接口，无需编译自定义 C++ 或 CUDA 扩展。
- **24 个数据集适配器** · 按空间位置匹配影像与矢量标注，也可直接加载 PNG/JPEG 切片与 COCO 标注。
- **部署** · 导出 ONNX，用 ONNX Runtime 或 TensorRT 推理，通过 FastAPI 提供服务。

<a id="architecture"></a>

## 架构设计

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-light.svg" width="100%" alt="EarthVec 四层架构图" />
  </picture>
</div>

<a id="quickstart"></a>

## 快速开始

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec
pip install -e ".[geo,deploy]"
earthvec info
```

用 HiSup 权重提取 GeoTIFF 中的建筑轮廓，保存为 GeoPackage。

```python
import earthvec as ev
model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(model, tile_size=512, overlap=128, stitch_mode="union")
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # 保留原始 CRS，亦支持 .shp / .geojson / .coco.json
```

### 命令行

```bash
earthvec train --config configs/polygon/hisup_crowdai.yaml
earthvec predict -c configs/polygon/hisup_crowdai.yaml -w hisup_crowdai.pth -i city_0.3m.tif --output buildings.gpkg
earthvec eval --pred buildings.gpkg --gt labels.gpkg --raster city_0.3m.tif --metrics iou,f1,ap
earthvec export -c configs/polygon/hisup_crowdai.yaml -w hisup_crowdai.pth --output hisup.onnx
```

[使用指南](docs/GUIDE.md) · 空间代数、官方权重加载、`ORTPredictor`、FastAPI 与 Docker 部署。

<a id="method-zoo"></a>

## 方法库

| 输出 | 方法 |
| :--- | :--- |
| 建筑轮廓 | [HiSup](configs/polygon/hisup_crowdai.yaml) · [FFL](configs/polygon/ffl_crowdai.yaml) · [PolyWorld](configs/polygon/polyworld_crowdai_paper.yaml) · [PolyBuilding](configs/polygon/polybuilding_crowdai_paper.yaml) |
| 通用多边形 | [HoliTracer](configs/polygon/holitracer_whubuilding.yaml) · `holitracer_seg` · `holitracer_tracer` · `seg_polygon` |
| 中心线 | [CenterlineVec](configs/line/centerline_spacenet.yaml) |
| 路网图 | [Sat2Graph](configs/line/sat2graph_cityscale_paper.yaml) · [SAM-Road](configs/line/sam_road_cityscale_paper.yaml) · [GraphVec](configs/line/graphvec_cityscale.yaml) |

<a id="benchmarks"></a>

## 基准结果

建筑 AP 覆盖 CrowdAI 验证集全部 60,317 张影像，路网 APLS 使用 CityScale 和 SpaceNet 1 m 测试集。分数均为百分比。

| 方法 | 权重 | 数据集 · 指标 | EarthVec | 论文 |
| :--- | :--- | :--- | ---: | ---: |
| HiSup | 官方 | CrowdAI · AP | **79.25** | 79.4 |
| PolyWorld | 官方 | CrowdAI · AP | **66.27** | 63.3 |
| FFL | 官方 | CrowdAI · AP（`simple`） | **61.61** | 61.3 |
| SAM-Road | 官方 | CityScale / SpaceNet · APLS | **65.19 / 68.65** | 68.37 / 71.6 |
| Sat2Graph | 从头训练 | CityScale / SpaceNet · APLS | **63.25 / 69.31** | 63.14 / 64.43 |
| PolyBuilding | 从头训练¹ | CrowdAI · AP（96 个顶点） | **58.47** | 78.7 |
| HoliTracer | 官方 · 6/6 严格加载 | [WHU-Building 抽样核验](docs/BENCHMARKS.md#whu-spot-check) | 2 景 | 40 景 |

- **APLS** 采用 Go 评分口径。详表同时给出同一批预测的 EarthVec 调和 APLS。
- **测试集** · CityScale 公开划分含 27 景（SAM-Road 论文为 29 景）。Sat2Graph 处理了 SpaceNet 全部 382 景，Go 评分器计入 380 景。
- **¹ PolyBuilding** 使用 ImageNet 预训练主干，任务头从头训练。解码器参考点固定、训练周期较短（30 轮，论文为 150 轮）可能影响 AP。默认角点 NMS 的 AP 为 49.46%。

[复现命令](docs/BENCHMARKS.md#reproduction) · [完整结果与 `val-small` 几何指标](docs/BENCHMARKS.md#results) · [L20 ORT/TensorRT 吞吐量](docs/BENCHMARKS.md#deployment-benchmarks) · [RTX 6000 Ada 延迟](docs/BENCHMARKS.md#paper-configurations-on-rtx-6000-ada)

<a id="datasets--metrics"></a>

## 数据与指标

运行 `earthvec list` 查看[全部 24 个数据集](docs/GUIDE.md#datasets--metrics)，按[目录说明](docs/source/datasets.md)准备数据。

- **多边形** · 用 IoU 和 COCO AP 衡量重叠与检测效果，PoLiS 和 MTA 衡量边界精度，N-ratio 衡量顶点数量比。
- **线与路网图** · 用 Buffer-F1 衡量空间吻合度，TOPO-F1 衡量局部连通性，APLS 衡量路径相似度。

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

欢迎提交 Issue、PR 或新方法/数据集适配（`wangfaye@whu.edu.cn`）。基于 [MIT License](LICENSE) 开源。
