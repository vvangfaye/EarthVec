# Large-Size Georeferenced Inference & Tile Stitching

`GeoInferencePipeline` processes arbitrarily large GeoTIFF / COG rasters in constant memory:

1. **Windowed Streaming (`RasterReader`)**: reads tiles via `rasterio.windows.Window` with
   boundless padding, band selection, nodata masking, and 16-bit percentile/minmax/ImageNet
   normalization.
2. **Multi-Scale Context Windows (`TileGrid`)**: automatically extracts centered `(1, 3, 6)`
   context crops for `HoliTracerVectorizer` without loading the whole scene into RAM.
3. **Cross-Tile Vector Stitching**:
   - `PolygonStitcher`: preserves complete interior polygons with cross-tile NMS deduplication
     and merges border-truncated fragments via spatial R-tree grouping + `unary_union` +
     collinear seam cleanup (`mode="union"` or `mode="nms"`).
   - `LineStitcher`: clips each tile to its non-overlapping core, snaps endpoints across core
     seams within `snap_distance`, and reconstructs a topologically connected `GraphFeature`.
4. **Coordinate Preservation**: converts pixel coordinates to the raster's CRS via
   `GeoMeta.pixel_to_geo` and exports directly to `.gpkg`, `.shp`, `.geojson`, or `.coco.json`.

```python
import earthvec as ev

model = ev.build_model("ffl", backbone="resnet50", polygonize_method="acm", checkpoint="ffl.pth")
pipe = ev.GeoInferencePipeline(
    model,
    tile_size=512,
    overlap=128,
    batch_size=4,
    normalize="imagenet",
    stitch_mode="union",
)
vectors = pipe.predict_raster("ortho_30k.tif", output="buildings.gpkg")
```
