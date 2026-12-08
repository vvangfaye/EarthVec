# Deployment, ONNX Export & CLI

## ONNX Export & ONNXRuntime Inference

Every model's tensor core (`forward_raw`) can be exported to ONNX and numerically verified
against PyTorch. A `<model>.onnx.json` sidecar stores metadata so `ORTPredictor` plugs straight
into `GeoInferencePipeline` with the exact same Python post-processor:

```bash
earthvec export --config configs/polygon/hisup_crowdai.yaml \
    --weights hisup.pth --output hisup.onnx --tile-size 512

earthvec predict --config configs/polygon/hisup_crowdai.yaml \
    --onnx hisup.onnx --input city.tif --output buildings.gpkg
```

## FastAPI Microservice & Docker

Start an HTTP vectorization endpoint locally:

```bash
earthvec serve --config configs/polygon/hisup_crowdai.yaml \
    --weights hisup.pth --host 0.0.0.0 --port 8000
```

Query it with `curl`:

```bash
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=geojson" -o buildings.geojson
curl -F "file=@tile.tif" "http://localhost:8000/predict?format=gpkg" -o buildings.gpkg
```

Or build the bundled container image (`earthvec/deploy/Dockerfile`):

```bash
docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
docker run -p 8000:8000 -v $PWD/weights:/weights \
    -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
    -e EARTHVEC_WEIGHTS=/weights/hisup.pth earthvec:latest
```

## Format Conversion CLI

```bash
# GeoJSON / Shapefile -> COCO pixel annotations
earthvec convert --input labels.shp --raster ortho.tif --output labels.coco.json

# Mask GeoTIFF -> GeoPackage polygons
earthvec convert --input mask.tif --output polygons.gpkg --simplify 1.0
```
