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
  <img src="https://img.shields.io/badge/tests-500%20passed-059669?style=flat" alt="500 tests passed" />
  <a href="https://arxiv.org/abs/2507.16251"><img src="https://img.shields.io/badge/ICCV'25-HoliTracer-0284c7?style=flat" alt="HoliTracer ICCV 2025" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-475569?style=flat" alt="MIT License" /></a>
</p>

<p>
  <strong>English</strong> &nbsp;·&nbsp; <a href="README_zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#method-zoo">Methods</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#datasets--metrics">Datasets</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<br />

<img src="assets/hero_banner.jpg" width="100%" alt="Satellite orthophoto transitioning into georeferenced building polygons, vertices, and road network graphs" />

</div>

**EarthVec** turns satellite imagery into GIS layers with the source coordinate system intact.

- **Large rasters** · Stream 50,000 × 50,000 GeoTIFFs and stitch polygons and road graphs across tiles.
- **12 PyTorch models** · Train and evaluate through one API without compiling custom C++ or CUDA extensions.
- **24 dataset adapters** · Pair imagery with vector labels by location or load PNG/JPEG tiles with COCO annotations.
- **Deployment** · Export to ONNX, run with ONNX Runtime or TensorRT, and serve predictions with FastAPI.

<a id="architecture"></a>

## Architecture

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-light.svg" width="100%" alt="EarthVec four-layer architecture diagram" />
  </picture>
</div>

<a id="quickstart"></a>

## Quickstart

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec
pip install -e ".[geo,deploy]"
earthvec info
```

With a HiSup checkpoint, vectorize a GeoTIFF and save the footprints to GeoPackage.

```python
import earthvec as ev
model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(model, tile_size=512, overlap=128, stitch_mode="union")
vectors = pipeline.predict_raster("city_0.3m.tif")
vectors.save("buildings.gpkg")  # Preserves CRS; also supports .shp, .geojson, .coco.json
```

### Command line

```bash
earthvec train --config configs/polygon/hisup_crowdai.yaml
earthvec predict -c configs/polygon/hisup_crowdai.yaml -w hisup_crowdai.pth -i city_0.3m.tif --output buildings.gpkg
earthvec eval --pred buildings.gpkg --gt labels.gpkg --raster city_0.3m.tif --metrics iou,f1,ap
earthvec export -c configs/polygon/hisup_crowdai.yaml -w hisup_crowdai.pth --output hisup.onnx
```

[User guide](docs/GUIDE.md) · Geo algebra, official checkpoints, `ORTPredictor`, FastAPI and Docker.

<a id="method-zoo"></a>

## Method Zoo

| Output | Methods |
| :--- | :--- |
| Building footprints | [HiSup](configs/polygon/hisup_crowdai.yaml) · [FFL](configs/polygon/ffl_crowdai.yaml) · [PolyWorld](configs/polygon/polyworld_crowdai_paper.yaml) · [PolyBuilding](configs/polygon/polybuilding_crowdai_paper.yaml) |
| General polygons | [HoliTracer](configs/polygon/holitracer_whubuilding.yaml) · `holitracer_seg` · `holitracer_tracer` · `seg_polygon` |
| Centerlines | [CenterlineVec](configs/line/centerline_spacenet.yaml) |
| Road graphs | [Sat2Graph](configs/line/sat2graph_cityscale_paper.yaml) · [SAM-Road](configs/line/sam_road_cityscale_paper.yaml) · [GraphVec](configs/line/graphvec_cityscale.yaml) |

<a id="benchmarks"></a>

## Benchmarks

Building AP uses all 60,317 CrowdAI validation images. Road APLS uses the CityScale and SpaceNet 1 m test splits. Scores are percentages.

| Method | Weights | Dataset · metric | EarthVec | Paper |
| :--- | :--- | :--- | ---: | ---: |
| HiSup | Official | CrowdAI · AP | **79.25** | 79.4 |
| PolyWorld | Official | CrowdAI · AP | **66.27** | 63.3 |
| FFL | Official | CrowdAI · AP (`simple`) | **61.61** | 61.3 |
| SAM-Road | Official | CityScale / SpaceNet · APLS | **65.19 / 68.65** | 68.37 / 71.6 |
| Sat2Graph | From scratch | CityScale / SpaceNet · APLS | **63.25 / 69.31** | 63.14 / 64.43 |
| PolyBuilding | From scratch¹ | CrowdAI · AP (96 vertices) | **58.47** | 78.7 |
| HoliTracer | Official · 6/6 strict loads | [WHU-Building spot check](docs/BENCHMARKS.md#whu-spot-check) | 2 scenes | 40 scenes |

- **APLS** uses the Go-style scorer. The detailed tables also report EarthVec harmonic APLS on the same predictions.
- **Splits** · The public CityScale split has 27 test scenes (SAM-Road reports 29). Sat2Graph processed all 382 SpaceNet scenes and the Go-style scorer included 380.
- **¹ PolyBuilding** used an ImageNet-pretrained backbone. Fixed decoder references and a shorter schedule (30 vs. 150 epochs) may contribute to the AP gap. Default corner NMS yields 49.46% AP.

[Reproduction commands](docs/BENCHMARKS.md#reproduction) · [Full results and `val-small` geometry](docs/BENCHMARKS.md#results) · [L20 ORT/TensorRT throughput](docs/BENCHMARKS.md#deployment-benchmarks) · [RTX 6000 Ada latency](docs/BENCHMARKS.md#paper-configurations-on-rtx-6000-ada)

<a id="datasets--metrics"></a>

## Datasets & Metrics

Run `earthvec list` to browse [all 24 datasets](docs/GUIDE.md#datasets--metrics) and check the [expected layouts](docs/source/datasets.md).

- **Polygons** · IoU and COCO AP measure overlap and detection quality. PoLiS and MTA assess boundaries, and N-ratio compares vertex counts.
- **Lines and graphs** · Measure alignment with Buffer-F1, local connectivity with TOPO-F1, and route similarity with APLS.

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

Issues, pull requests, and new method or dataset adapters are welcome (`wangfaye@whu.edu.cn`). Released under the [MIT License](LICENSE).
