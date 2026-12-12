# Datasets & Geospatial Data Layer

EarthVec unifies three remote sensing data regimes behind one sample format
(`{"image": Tensor, "vectors": VectorCollection, "meta": GeoMeta, **targets}`):

## 1. Georeferenced Datasets (`GeoDataset`)

Inspired by TorchGeo, `GeoRasterDataset` and `GeoVectorDataset` index files by geographic
`BoundingBox` (with R-tree / STRtree spatial indices) and support set algebra:

```python
from earthvec.datasets import (
    GeoRasterDataset,
    GeoVectorDataset,
    GeoSampleDataset,
    RandomGeoSampler,
)

rasters = GeoRasterDataset("data/tifs/")
labels = GeoVectorDataset("data/buildings.gpkg")

# Spatial intersection: only sample where both imagery and labels exist
paired = rasters & labels
sampler = RandomGeoSampler(paired, size=512, length=2000)
train_ds = GeoSampleDataset(paired, sampler, target_encoder="hisup")
```

## 2. Patch-Based Datasets

For pre-tiled datasets (CrowdAI, custom COCO JSON chips):

```python
from earthvec.datasets import build_dataset

train_ds = build_dataset(
    {"type": "crowdai", "root": "data/crowdai", "split": "train"},
    target_encoder="ffl",
)
```

Patch adapters include `coco_polygon`, `crowdai`, `whu_building_tiles`, and `xview2`;
large orthophotos and mask benchmarks use tiled adapters. The table below lists all
**24 registered dataset names** (15 polygon, 9 line/graph), including the 10 new adapters.

## 3. Large-Scene Tiled & Multi-Scale Context Datasets

`TiledRasterVectorDataset` streams windows from 10,000 × 10,000+ GeoTIFF scenes on the fly
with constant RAM usage. Passing `multiscale_factors=(1, 3, 6)` automatically yields
`[S, C, H, W]` context stacks for **HoliTracer**.

## 4. Line & Road-Network Datasets

`LineVectorDataset` loads pairs of rasters and GeoJSON / Shapefile / GeoPackage / graph JSON /
CityScale pickle / binary road masks, clipping graphs cleanly to crop windows.
Road/river adapters accept local labels and produce pixel-space line or graph features.
**Only load trusted local pickle graphs**: Python pickle can execute code when loaded.
Graph JSON uses `{"nodes": [[x, y], ...], "edges": [[i, j], ...]}`; a GIS GeoJSON
FeatureCollection is a different format.

### All Registered Adapters

Paths below are relative to `root` unless an explicit path parameter is shown; `<split>`
usually means `train`/`val`/`test`. New adapters also accept flat layouts where supported.
Mask/image pairs are matched by stem unless a benchmark-specific prefix rule is noted.
These adapters do not download imagery or annotations.

| Task | Registered name | Input layout / labels | Important options |
|---|---|---|---|
| Polygon | `coco_polygon` | Explicit `image_dir` + `ann_file` COCO polygon JSON | `category_ids`, `skip_empty`, `max_images`, `tile_size` |
| Polygon | `crowdai` | `<split>/images/*.jpg` + `<split>/annotation.json` | `split`, `small` selects `annotation-small.json` |
| Polygon | `large_scene` | `<split>/img/` + `mask/`, GIS vectors, or COCO JSON | `image_dir`, `label_dir`, `label_type`, `coco_file`, `vector_file`, `category_field` |
| Polygon | `holitracer_h5` | HDF5 `image1/2/3` + `label` (or `image` + `label`); vector `sample_*` groups | `path` or `root`/`split`, `mode="seg"/"vector"`, `crop_size`; requires `h5py` |
| Polygon | `inria` | `train/images/*.tif` + `train/gt/*.tif` binary masks | `split="train"/"val"`, `val_ids` (default first five tile IDs), `tile_size` |
| Polygon | `spacenet_buildings` | `<split>/images/*.tif` + `geojson/*.geojson` | `tile_size`; georeferenced footprints converted to pixel coordinates |
| Polygon | `whu_building` | `<split>/img/` + `mask/` large WHU scenes | `tile_size`, `mode`, `multiscale_factors`; distinct from WHU tiles |
| Polygon | `glh_water` | `<split>/img/` + `mask/` large water scenes | `tile_size`, `mode`, `multiscale_factors` |
| Polygon | `vhr_road` | `<split>/img/` + `mask/` road-area polygons | `tile_size`, `mode`, `multiscale_factors` |
| Polygon | `whu_building_tiles` | `<split>/image/` + `label/` binary WHU tile masks; also `images/`, `masks/` | `image_dir`, `label_dir`, `min_mask_area`; lazy mask polygonization |
| Polygon | `massachusetts_buildings` | `<split>/tiff/*.tiff` + `tif/*.tif` binary masks; also `sat/map` or `images/masks` | `image_dir`, `label_dir`, `tile_size` (default 512), `mode` |
| Polygon | `xview2` | `<split>/images/*_{pre,post}_disaster.png` + matching `labels/*.json`; WKT in `features.xy` | `disaster_phase="all"/"pre"/"post"`, `damage_classes`, `ignore_unclassified`, directory overrides |
| Polygon | `airs` | `<split>/image/*.tif` + binary `label/` masks OR `label.json`/`annotations.json`/`annotation.json` COCO | `label_type="auto"/"mask"/"coco"`, `image_dir`, `label_dir`, `coco_file`, `tile_size` |
| Polygon | `loveda` | `<split>/{Urban,Rural}/images_png/` + `masks_png/`; also flat `images_png/masks_png` | `domains`, `target_classes=(2,)`, `remap_categories=True`, `tile_size` |
| Polygon | `open_buildings` | Local GeoTIFF `image_dir` (or `<split>/images/`) + `vector_file`: WKT `.csv`/`.csv.gz` or GeoJSON/GPKG/SHP | `vector_crs="EPSG:4326"`, `min_confidence=0.65`, `wkt_column`, `confidence_column`, `category_field`, `tile_size` |
| Line / Graph | `line_vector` | `<split>/images/` + `labels/`; or explicit `items`, `image_paths`/`label_paths`/`label_fn` | `label_type`, `crop_mode`, `tile_size`, `swap_pickle_xy`, mask extraction options, `as_lines` |
| Line / Graph | `spacenet3_roads` | `<split>/RGB-PanSharpen/` or `PS-RGB/` + `geojson_roads/`; official prefixes or matching stems | `image_dir`, `label_dir`, `tile_size`, `category_field` |
| Line / Graph | `deepglobe_roads` | `<split>/images/<id>_sat.jpg` + `masks/<id>_mask.png`; also flat official layout | Directory overrides, `tile_size`, `mask_prune_length`, `mask_simplify_tolerance` |
| Line / Graph | `cityscale` | 2048 imagery + trusted adjacency pickles/graph JSON: `<split>/images/graphs` or flat `20cities/`; optional `data_split.json` | `swap_xy=True` converts pickle `(row,col)` to `(x,y)`, directory overrides, `tile_size` |
| Line / Graph | `vhr_road_centerline` | `<split>/img/` + `vec/` GeoJSON/SHP/GPKG OR `mask/` binary road masks | `label_type="auto"/"vector"/"mask"`, directory overrides, `overlap`, mask pruning/simplification |
| Line / Graph | `massachusetts_roads` | `<split>/tiff/` imagery + `tif/` binary masks; also `sat/map` or `images/masks` | `image_dir`, `label_dir`, `tile_size`, `crop_mode`, mask extraction options |
| Line / Graph | `global_scale` | 2048 imagery + trusted local pickle graphs OR GeoJSON/graph JSON; split folders or flat `2048/`, `20cities/`, `tiles/`; optional `data_split.json` | `image_dir`, `label_dir`, `swap_xy=True` (pickles only), `tile_size`, `crop_mode` |
| Line / Graph | `spacenet5_roads` | GeoTIFF `PS-RGB/` or `RGB-PanSharpen/` + `geojson_roads_speed/` GeoJSON (or `images/geojson/`) | Directory overrides, `tile_size`, `category_field`; preserves `speed_mph`, `lanes`, `bridge` properties |
| Line / Graph | `river_centerline` | GeoTIFF `images/` or `img/` + GIS `vectors/vec/geojson/` OR water `masks/mask/water/` | `label_type="auto"/"vector"/"mask"`, directory overrides, `tile_size`, `as_lines`, mask threshold/pruning/simplification |

`xview2` preserves damage `subtype` and `uid` properties. With `damage_classes=True`,
no/minor/major damage and destroyed map to IDs 1/2/3/4; unclassified buildings are skipped
by default (ID 5 if retained). `loveda` masks use 0=nodata, 1=background, 2=building,
3=road, 4=water, 5=barren, 6=forest, 7=agriculture; `domains` filters Urban/Rural and
selected classes can be remapped to contiguous IDs.

`open_buildings` spatially queries footprints, filters available confidence values,
reprojects the vector CRS to each raster CRS, clips, and converts to pixel coordinates.
Provide correct CRS metadata rather than treating longitude/latitude as pixels.
`spacenet5_roads` retains speed/lanes/bridge as feature properties, not extra prediction
heads. In water-mask mode, `river_centerline` uses `medial_axis` and records
`mean_width_px` as twice the mean distance-transform radius per skeleton component;
it is a pixel-width estimate, not a physical-width measurement.

Common dataset controls include `transforms`, `target_encoder`, `bands`, and `normalize`.
Tiled polygon adapters use `mode="random"/"grid"`; line adapters use
`crop_mode="random"/"grid"/"center"`. `overlap` controls grid overlap and
`samples_per_epoch` controls random sampling length. Mask-derived vectors approximate
raster labels rather than recovering original annotated geometry.

## 5. Synchronised Transforms & Target Encoders

Every geometric augmentation in `earthvec.datasets.transforms` (`RandomFlip`, `RandomRotate90`,
`RandomRotate`, `RandomScale`, `RandomCrop`, `Resize`) transforms images and vector geometries
together so polygons, polylines, and graphs never drift out of alignment.

Target encoders (`ENCODERS` registry) generate method-specific supervision after geometric
transforms: `mask`, `holitracer_seg`, `holitracer_tracer`, `holitracer`, `hisup`, `ffl`,
`centerline`, `graph`, plus `polyworld`, `polybuilding`, `sat2graph`, and `sam_road`.

| New encoder | Targets | Key options / alignment |
|---|---|---|
| `polyworld` | `vertex_heatmap`, `vertex_offset`, `vertex_mask`, full-resolution `mask`; padded pixel `gt_vertices`, successor-index `gt_perm`, `gt_valid` | `target_stride=4`, `max_vertices=64`, `heatmap_sigma=1.0`; match model stride/vertex budget; exterior rings only |
| `polybuilding` | Per-instance `poly_coords [M,N,2]` normalized by `(width,height)`, `corner_targets [M,N]`, `poly_valid`, `vertex_valid` | `num_vertices=64`; clip and resample exterior rings, preserve corner labels; match model vertex count |
| `sat2graph` | `v_target`, `v_offset`, `v_mask`, `e_prob`, `e_vec`, `e_mask` on a stride grid, or `gte [19,H,W]` in `official_19ch` mode at stride 1 | `target_stride=4`, `num_directions=6`, `node_spacing=12.0`, `max_edge_len=24.0`; match model stride, directions, and vector scale |
| `sam_road` | GraphEncoder padded `graph_nodes`, `graph_edges`, `num_nodes`, `num_edges`, node heatmap/offset targets; `keypoint_heatmap` and full-resolution `road_mask` | `node_spacing`, `sigma`, `max_nodes`, `max_edges`, `line_width=3`; full-graph road rasterization; topology uses input-pixel coordinates |

Pass a name for defaults or a config dict for explicit options:

```python
from earthvec.datasets import build_dataset, collate_fn
from earthvec.models import build_model
from torch.utils.data import DataLoader

model = build_model({"type": "polyworld", "backbone": "resnet18", "pretrained": False,
                     "target_stride": 4, "max_vertices": 64})
dataset = build_dataset(
    {"type": "crowdai", "root": "data/crowdai", "split": "train"},
    target_encoder={"type": "polyworld", "target_stride": 4, "max_vertices": 64},
)
loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
```

The training CLI uses the YAML `encoder` section, falling back to
`model.default_encoder` when omitted; explicit non-default model parameters need matching
encoder settings. See [Models & Method Zoo](models.md) for losses, raw outputs, and configs.
