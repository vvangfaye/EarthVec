# EarthVec benchmarks and reproduction

[EarthVec](../README.md) · [Setup and datasets](GUIDE.md) · [Reproduction](#reproduction) · [Full results](#results) · [WHU spot check](#whu-spot-check) · [CLI and deployment](#cli--deployment) · [L20](#deployment-benchmarks) · [RTX 6000 Ada](#paper-configurations-on-rtx-6000-ada)

## Reproduction

### Reproducing the Seven Papers

| Method | Dataset / YAML | Architecture | Parameters | Checkpoint loader |
| :--- | :--- | :--- | ---: | :--- |
| HiSup | [CrowdAI](../configs/polygon/hisup_crowdai.yaml) · [Inria](../configs/polygon/hisup_inria.yaml) | HRNetV2-W48 | 74.29M | `HiSupVectorizer.from_official(dataset)` |
| FFL | [CrowdAI](../configs/polygon/ffl_crowdai.yaml) / [Inria](../configs/polygon/ffl_inria_unet16.yaml) | UResNet-101 / UNet16 | 74.64M / 1.97M | `FFLVectorizer.from_official(path)` |
| HoliTracer | [WHU](../configs/polygon/holitracer_whubuilding.yaml) · [GLH](../configs/polygon/holitracer_glhwater.yaml) · [VHR](../configs/polygon/holitracer_vhrroad.yaml) | 2 × Swin-L | 506.97M | `load_legacy_holitracer_checkpoint(seg_path, tracer_path)` |
| PolyWorld | [CrowdAI](../configs/polygon/polyworld_crowdai_paper.yaml) | R2U-Net | 39.44M | `PolyWorldVectorizer.from_official(directory)` |
| PolyBuilding | [CrowdAI](../configs/polygon/polybuilding_crowdai_paper.yaml) · [Inria](../configs/polygon/polybuilding_inria_paper.yaml) | ResNet-50 · 4-scale Deformable DETR | 40.44M | `load_state_dict` (EarthVec-trained) |
| Sat2Graph | [CityScale](../configs/line/sat2graph_cityscale_paper.yaml) · [SpaceNet](../configs/line/sat2graph_spacenet_paper.yaml) | DLA · 19ch GTE | 55.28M | `load_state_dict` (EarthVec-trained) |
| SAM-Road | [CityScale](../configs/line/sam_road_cityscale_paper.yaml) / [SpaceNet](../configs/line/sam_road_spacenet_paper.yaml) | SAM ViT-B · `sam_vit_b` (512 / 256 px) | 87.82M / 87.21M | `SAMRoadVectorizer.from_official(path)` · `load_sam_backbone(path)` (encoder only) |

The [registry](../tools/reproduce/paper_registry.py) lists published targets for reference. To measure a model, supply the matching labeled split and weights. Run the [evaluation tools](../tools/reproduce/README.md) from the repository root.

```bash
export EARTHVEC_DATA_ROOT=/path/to/data EARTHVEC_WEIGHTS_ROOT=/path/to/models
python tools/reproduce/check_readiness.py --output-md readiness.md --output-json readiness.json
python tools/reproduce/eval_paper.py --paper holitracer --dataset whu_building --split test \
  --seg-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/seg/best_model.pth" \
  --tracer-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/vector/best_model.pth" \
  --device cpu --output-json whu.json
```

On large Linux hosts with fragmented memory, try `export NUMPY_MADVISE_HUGEPAGE=0` before starting Python if transparent huge pages cause latency spikes with NumPy 2.x.

<details>
<summary>Dataset roots, checkpoint layout and readiness states</summary>

The data root can contain dataset registry names or the original HoliTracer
`datasets/` and `v6_raw/` directories. The scanner looks for nonempty model
files under `<paper>/<dataset>/best_model.pth`, `<paper>/<dataset>.ckpt` or
`<paper>_<dataset>.pt` (the three extensions are interchangeable). It also
recognizes the original HiSup names, the PolyWorld three-file release and the
HoliTracer stage pairs under `{whubuilding,glhwater,vhrroad}/{seg,vector}/best_model.pth`.
The scanner also recognizes `ffl/ffl_{crowdai,inria}_uresnet101.tar` and
`sam_road/{cityscale_vitb_512_e10,spacenet_vitb_256_e10}.ckpt`. The Inria
UNet16 field-only release lacks the segmentation head required for evaluation.
Pass other paths explicitly to the evaluation command.

- `ready_eval` indicates a labeled split and the expected files. Evaluation
  strictly checks model keys and tensor shapes.
- `missing_dataset` takes precedence when the requested labeled split is
  unavailable. The JSON includes the underlying error and any detected weights.
- `missing_checkpoint` indicates that compatible published weights are available.
- `needs_training` indicates no known compatible release for that benchmark.
  The SpaceNet 5 entries are transfer experiments without published targets.

</details>

<a id="results"></a>

#### Six papers evaluated on full datasets · 2026-12-16

HiSup, PolyWorld, FFL and SAM-Road used official PyTorch weights. We trained Sat2Graph and PolyBuilding in EarthVec on two RTX 6000 Ada GPUs without task-specific checkpoints. Full-dataset scores are percentages.

**Building footprints** · CrowdAI `val` contains 60,317 images and 515,364 annotated buildings. Inria `val` covers 25 scenes. FFL used UResNet-101 on both datasets.

| Method | Validation split and protocol | Metrics | EarthVec | Paper |
| :--- | :--- | :--- | :--- | :--- |
| HiSup (ISPRS 2023) | CrowdAI | AP / AP50 / AP75 | **79.25 / 91.44 / 85.03** | 79.4 / 92.7 / 85.3 |
| HiSup | Inria | Pixel IoU / F1 / Acc | **79.43 / 88.53 / 96.89** | — |
| PolyWorld (CVPR 2022) | CrowdAI · `.train()` BN, B=6 | AP / AP50 / AP75 | **66.27 / 88.94 / 73.35** | 63.3 / 88.6 / 70.5 |
| FFL (CVPR 2021) | CrowdAI · `simple` | AP / AP50 / AP75 | **61.61 / 87.16 / 71.25** | 61.3 / — / — |
| FFL | Inria · 1-channel EDT fusion | Polygon IoU / F1 / Acc | **76.63 / 86.77 / 96.18** | — |
| PolyBuilding (ISPRS 2023) | CrowdAI · 96-vertex boundary | AP / AP50 / AP75 | **58.47 / 92.76 / 68.97** | 78.7 / 96.3 / 89.2 |
| PolyBuilding | CrowdAI · 1D corner NMS | AP / AP50 / AP75 | **49.46 / 89.04 / 53.08** | 78.7 / 96.3 / 89.2 |

**PolyBuilding** · Both rows use the same checkpoint. The YAML defaults use 1D corner NMS with `score_threshold=0.10` and `corner_threshold=0.05`. For the full boundary, set `score_threshold=0.05`, `corner_threshold=0.0` and `corner_nms=false`.

We trained PolyBuilding on the full CrowdAI training set (280k images) using DDP and an ImageNet-pretrained ResNet-50. We ran 20 epochs for boundaries and 10 for corner refinement. The full boundary reached 92.76% AP50, but precision fell at IoU 0.85–0.95. Likely contributors to the AP gap include the shorter schedule (30 vs. 150 epochs), a fixed reference per query without iterative box or vertex refinement across decoder layers, and a single-query corner head trained with unweighted BCE.

**Road networks** · Full `test` splits. Go-style APLS and EarthVec harmonic APLS use the same predictions. The paper column reports APLS.

| Method | Test split | Go-style APLS | EarthVec APLS | TOPO-F1 | Buffer-F1 | Paper APLS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SAM-Road (CVPRW 2024) | CityScale · 27 scenes | **65.19** | 61.26 | 80.20 | 82.40 | 68.37 |
| SAM-Road | SpaceNet 1 m · 382 scenes | **68.65** | 61.65 | 80.71 | 81.16 | 71.6 |
| Sat2Graph (ECCV 2020) | SpaceNet 1 m · 382 scenes | **69.31** | 63.14 | 75.36 | 81.16 | 64.43 |
| Sat2Graph | CityScale · 27 scenes | **63.25** | 58.37 | 73.86 | 81.10 | 63.14 |

- **SAM-Road** used two-pass `sam_road_scene()` with `--patches-per-edge 16` on both datasets. The released CityScale split has 27 test scenes. The SAM-Road paper reports 29.
- **Sat2Graph** trained from scratch for 250 epochs on SpaceNet and 180 on CityScale. With `vertex_threshold=0.008` and `edge_threshold=0.08`, Go-style APLS differed from the published values by **+4.88** and **+0.11 percentage points**, respectively. The SpaceNet run processed all 382 scenes and the Go-style scorer included 380.

**CrowdAI subsets** · `val-small` contains 1,820 images. FFL `acm` used a separate 200-image sample. A dash means the metric is omitted.

| Method | AP (%) | IoU (%) | PoLiS (px) | CIoU (%) | MTA (°) | N-ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HiSup | — | — | 0.697 | 88.29 | 31.54 | 1.023 |
| PolyWorld | — | — | 0.929 | 86.78 | 30.85 | 0.899 |
| FFL · `acm` | 61.72 | — | 1.935 | 72.22 | 33.30 | — |
| PolyBuilding · 96-vertex boundary | 57.70 | 77.14 | 2.61 | — | — | — |
| PolyBuilding · 1D corner NMS | — | 76.52 | 2.87 | 54.77 | 42.18 | 1.84 |

**HoliTracer (ICCV 2025)** · All 6/6 official checkpoints loaded with `strict=True`. We verified [two representative WHU-Building scenes](#whu-spot-check) end to end. The full 40-scene evaluation was outside the scope of this run.

<a id="whu-spot-check"></a>

### HoliTracer (ICCV 2025) on WHU-Building

**Two-scene spot check** with released weights on `150000_340000.jpg` (1,330 buildings) and `150000_220000.jpg` (446), totaling 1,776 buildings. Only the paper row covers all 40 scenes.

| Source | PoLiS (px) ↓ | CIoU ↑ | AP ↑ | IoU ↑ | F1 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| EarthVec · 2 scenes | 3.56 | 81.53% | 59.91% | 92.55% | 96.12% |
| [Paper Table 1](https://arxiv.org/abs/2507.16251) · 40 scenes | 3.63 | 82.30% | 61.07% | 91.60% | 95.41% |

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

### GPU Inference with ORTPredictor

Use the same model config and checkpoint as the ONNX export. These examples keep `forward_raw` outputs on CUDA for the GPU postprocessor. The second session gives TensorRT priority, with CUDA and CPU as fallbacks. [TensorRT EP options](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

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

### Deployment Benchmarks

**2026-12-11 · NVIDIA L20 48 GB · `6eda810` · PyTorch 2.6.0 / ONNX Runtime 1.23.2 / TensorRT 10.16.** Each cell reports **B=1 mean latency (ms) / B=4 throughput (tiles/s)** on synthetic 512 × 512 inputs to `forward_raw`. HoliTracer uses three views per tile. Timing excludes engine build, vector decoding, stitching, and raster I/O. **—** indicates no TensorRT measurement in the raw data.

| Method | Backbone | PyTorch AMP FP16 | ORT CUDA FP32 + IOBinding | TensorRT EP FP16 + IOBinding |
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

- **CUDA graph checks** · Optimized CUDA EP graphs for both HoliTracer variants and PolyBuilding contained zero `Memcpy` nodes. HiSup, FFL, and PolyBuilding also ran with `HEURISTIC` and `use_tf32=False` at B=1 and B=4.
- **RTX 6000 Ada scaling** · Two 48 GB GPUs at B=4 per GPU reached approximately **1.98×** aggregate throughput over one GPU (HiSup 1.977×, FFL 1.978×). On one GPU, B=1 ORT CUDA IOBinding was 14.61–39.09× faster than 16-thread ORT CPU across the models.
- **CPU stitching and streaming** · `PolygonStitcher` took **1.00 s** on a 32 × 32 grid (1,024 tiles). STRtree `LineStitcher` took **1.51 s** on a 64 × 64 grid (4,096 tiles), **4.06×** faster than `329f0c8`. The windowed pipeline with a threshold-based detector on a synthetic 8,192 × 8,192 GeoTIFF finished at **503.3 MB RSS**.

### Paper Configurations on RTX 6000 Ada

**2026-12-12 · NVIDIA RTX 6000 Ada · B=1 · ONNX opset 17.** Forward latency in milliseconds at each configuration’s own input size. These runs predate the SAM relative position index optimization.

| Configuration | Input (px) | PyTorch AMP | ORT CUDA FP32 + IOBinding |
| :--- | ---: | ---: | ---: |
| `ffl_inria_unet16` | 512 × 512 | 1.70 | 2.08 |
| `polyworld_crowdai_paper` | 320 × 320 | 4.34 | 12.63 |
| `sat2graph_cityscale_paper` | 352 × 352 | 6.37 | 8.98 |
| `ffl_crowdai` | 300 × 300 | 6.83 | 8.72 |
| `sam_road_cityscale_paper` | 512 × 512 | 7.80 | 14.67 |
| `polybuilding_crowdai_paper` | 320 × 320 | 14.79 | 10.23 |
