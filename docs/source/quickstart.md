# Quickstart

## Installation

```bash
git clone https://github.com/vvangfaye/EarthVec.git
cd EarthVec

# Core library (PyTorch + pure-Python vectorization & metrics)
pip install -e .

# With geospatial I/O (GeoTIFF, Shapefile, GeoPackage, CRS reprojection)
pip install -e ".[geo]"

# With deployment tools (ONNX, ONNXRuntime, FastAPI)
pip install -e ".[geo,deploy]"
```

Verify the installation and inspect registered components:

```bash
earthvec info
earthvec list
```

## 5-Line GeoTIFF Vectorization

```python
import earthvec as ev

model = ev.build_model("hisup", backbone="hrnet48", checkpoint="hisup_crowdai.pth")
pipeline = ev.GeoInferencePipeline(
    model, tile_size=512, overlap=128, stitch_mode="union", device="cuda"
)
vectors = pipeline.predict_raster("city_ortho.tif")
vectors.save("buildings.gpkg")  # also supports .shp, .geojson, .coco.json
```

## Training via CLI

```bash
# Single GPU / CPU
earthvec train --config configs/polygon/hisup_crowdai.yaml --work-dir runs/hisup

# Multi-GPU DDP with torchrun
torchrun --nproc_per_node=4 -m earthvec.cli train \
    --config configs/polygon/ffl_inria.yaml \
    --override train.batch_size=8 train.lr=1e-4
```

## Evaluation

```bash
# Polygon metrics (IoU, F1, COCO AP, C-IoU, PoLiS, MTA, Junction F1)
earthvec eval --pred preds.geojson --gt labels.geojson \
    --raster city_ortho.tif --task polygon --metrics iou,f1,ap,ciou,polis,mta

# Line / road-network metrics (Buffer F1, TOPO, APLS, Chamfer, Hausdorff)
earthvec eval --pred roads_pred.geojson --gt roads_gt.geojson \
    --raster city_ortho.tif --task line
```
