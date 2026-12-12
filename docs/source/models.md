# Models & Method Zoo

Every model inherits from `BaseVectorizer` (`BasePolygonVectorizer` or `BaseLineVectorizer`)
and implements three methods:

- `forward_raw(image) -> dict[str, Tensor]` (pure tensors, ONNX-exportable)
- `compute_loss(outputs, batch) -> dict[str, Tensor]` (must contain `"loss"`)
- `postprocess(outputs, batch) -> list[VectorCollection]` (pixel-space vectors)

There are **exactly 12 model registry entries**: `holitracer`, `holitracer_seg`,
`holitracer_tracer`, `hisup`, `ffl`, `seg_polygon`, `polyworld`, `polybuilding`,
`centerline_vec`, `graph_vec`, `sat2graph`, and `sam_road`. The separate HoliTracer
stages account for the difference between model registrations and method rows.

## Polygon Vectorization Methods

| Registered Name | Paper / Paradigm | Backbones | Key Features |
|---|---|---|---|
| `holitracer` (`holitracer_seg`, `holitracer_tracer`) | HoliTracer (ICCV 2025) — 2-stage CAN + MCR + VLR PST | `swin_l`, `swin_b`, `swin_t`, `resnet*` | Multi-scale context `(1,3,6)` for large scenes; legacy checkpoint loader |
| `hisup` | HiSup (ISPRS 2023) — Hierarchical Supervision + AFM | `hrnet48`, `hrnet32`, `hrnet18`, `resnet*` | Pure-PyTorch/NumPy AFM (no CUDA extension); ECA fusion; official weight loader |
| `ffl` | Frame Field Learning (CVPR 2021) — Complex `(c0, c2)` Field | `resnet50`, `unet`, `swin*`, `timm` | Full alignment/smoothness/coupling losses; `simple`, `acm`, and `asm` polygonizers |
| `seg_polygon` | Segmentation + Polygonization Baseline | Any registered backbone | Mask + Dice/CE + optional right-angle building regularization |
| `polyworld` | PolyWorld (CVPR 2022) | `r2unet`, shared backbones | Vertex detection, AttentionalGNN, Sinkhorn, Hungarian cycle decoding |
| `polybuilding` | PolyBuilding (ISPRS 2023) | `resnet50`, shared backbones | Standard or multi-scale deformable DETR, normalized polygons and corner scores |

## Line & Road-Network Vectorization Methods

| Registered Name | Paradigm | Outputs | Post-processing |
|---|---|---|---|
| `centerline_vec` | Multi-task Centerline + Orientation Field $(\cos 2\theta, \sin 2\theta)$ + Junction Heatmap | `centerline_logits`, `direction`, `junction_logits` | Skeletonization, junction clustering, spur pruning, direction-guided gap bridging, topology-preserving DP |
| `graph_vec` | Keypoint / Junction Detection + Pairwise Edge Adjacency Classifier | `node_logits`, `node_offset`, `embedding` + `score_edges()` | Node NMS, candidate radius pairing, graph edge classification → `GraphFeature` |
| `sat2graph` | Sat2Graph (ECCV 2020) | `v_logits`, `v_offset`, `e_logits`, `e_vec` or packed `gte` | Vertex NMS, projected edge-tip matching, graph compaction; optional polylines |
| `sam_road` | SAM-Road (CVPRW 2024), MiniViT or SAM ViT-B | `keypoint_logits`, `road_logits`, `image_embed` + `score_neighbors()` | Keypoint NMS, neighbor Transformer topology classification, undirected edge aggregation |

## Raw outputs, targets and training

The configurations under `configs/polygon/` describe architectures and training
settings. Published dataset scores require a separate evaluation.

### HiSup, FFL and HoliTracer

HiSup decodes junctions with the encoder stride, including partial boundary cells.
For FFL, `ffl_crowdai.yaml` and `ffl_inria_unet16.yaml` select the Lydorn bilinear
UResNet101 and UNet16 decoders. Set `model.official_decoder=false` to reuse earlier
EarthVec CrowdAI checkpoints. `FFLVectorizer.from_official(path)` infers the variant
and strictly loads the network. EarthVec disables decoder dropout in evaluation.
The edge/interior weight follows Eq. (8), `max(1 - interior, gradient_norm)`.
Call `model.calibrate_loss_norms(train_loader)` before optimization to freeze the
scales. With `normalize_losses=true`, skipping this call uses rolling estimates.

`holitracer_whubuilding_tracer.yaml` trains the segmentation and tracer heads
together. The separate tracer backbone starts from pretrained weights and stays
frozen. The joint config enables `model.tracer.loss.angle_loss_grad`. Its default
is false for historical runs. Both options retain the legacy sampling grid.

### PolyWorld

`polyworld_crowdai_paper.yaml` uses R2U-Net at stride 1, 64 channels and 256
vertex slots. Its dense outputs are `vertex_logits` and `vertex_embed`. Pass the
release's `trained_weights` directory to `PolyWorldVectorizer.from_official(path)`
to load `polyworld_backbone`, `polyworld_seg_head` and `polyworld_matching`.
The loader returns an evaluation-mode model using running BatchNorm statistics.
Decoding maximizes the sum of Sinkhorn probabilities using Hungarian assignment.
Use `decode_mode="argmax"` to reproduce the previous per-row decoding rule.
Optional `loss_weights.angle` and `loss_weights.smooth` penalize turn errors and
changes in offsets along ground-truth rings. Training uses jittered target vertices.

In the lightweight configuration, `forward_raw` returns `vertex_logits [B,1,Hs,Ws]`, bounded `vertex_offset [B,2,Hs,Ws]`,
`vertex_embed [B,D,Hs,Ws]`, and auxiliary `seg_logits [B,2,H,W]`, where
`Hs/Ws = ceil(H/W / target_stride)` and offsets are in `[-0.5,0.5]` grid-cell units.
NMS extracts vertices; `match_vertices()` samples embeddings, runs `AttentionalGNN`,
refines pixel coordinates, and applies pure-Torch log-Sinkhorn normalization. Directed
permutation cycles are converted to polygons in Python.

The `polyworld` encoder provides vertex heatmaps/offset masks, a segmentation mask,
padded `gt_vertices [K,2]`, successor indices `gt_perm [K]`, and `gt_valid [K]`.
Targets use exterior rings. Larger rings have priority when two vertices occupy
the same grid cell. Within a ring the first vertex wins. Rings with fewer than
three retained vertices or exceeding the remaining budget are skipped.
Training combines focal vertex detection, masked offset L1, segmentation CE,
permutation NLL, and refined-coordinate L1, including training-time vertex jitter.

Key parameters: `backbone`, `pretrained=False`, `in_channels`, `decoder_channels`,
`embed_dim`, `target_stride=4`, `gnn_layers=4`, `gnn_heads=4`, `sinkhorn_iters=20`,
`max_vertices=64`, `vertex_threshold=0.2`, `nms_kernel=3`, `min_cycle_len=3`,
`min_area=4.0`, `perm_threshold=0.1`, `train_vertex_jitter=1.0`, and `loss_weights`.
Match encoder `target_stride` and `max_vertices` to the model; config overrides may
use a larger budget or more Sinkhorn iterations than constructor defaults.

### PolyBuilding

`polybuilding_crowdai_paper.yaml` and `polybuilding_inria_paper.yaml` set
`architecture=deformable`. The 6+6 layers sample four levels at strides 8–64.
Each of the 300 queries predicts 96 vertices plus `pred_boxes` in normalized
`(cx, cy, width, height)` coordinates. Hungarian matching uses focal classification,
box L1 and GIoU costs. Uniform sampling preserves annotated corners by assignment.
Training with `aux_loss=true` adds `aux_outputs` for intermediate decoder layers.
Inference applies circular 1D NMS when `corner_nms=true`.

Start with `model.training_phase=1` and `train.epochs=100` to mark all samples
on matched buildings as positives. Start a second run with `--weights` pointing
to the phase-one checkpoint and the YAML defaults for 50 epochs of actual
corner supervision. Both runs train all regression heads.

With `architecture=standard`, learned queries predict per-instance polygons from the backbone's
coarsest feature map. `forward_raw` emits `class_logits [B,Q,2]` (background/foreground),
`poly_coords [B,Q,N,2]` normalized to `[0,1]`, `corner_logits [B,Q,N]`, and
`image_size [B,2]` containing `(height,width)` for decoding without an input batch.
Python decoding selects instances/corners and rescales coordinates by `(width,height)`.
The `polybuilding` encoder clips pixel-space polygons to the image,
resamples exterior rings to `num_vertices` points, and returns `poly_coords [M,N,2]`,
`corner_targets [M,N]`, `poly_valid [M]`, and `vertex_valid [M,N]`. Coordinates are
normalized by `(width,height)`; holes are not represented in these targets.
Cyclic Hungarian matching aligns predicted instances and ring starting points for
classification, coordinate regression, and corner supervision. Match encoder
`num_vertices` to the model and use EarthVec `collate_fn` for variable instance counts.
Key parameters: shared `backbone="resnet34"`, `pretrained=False`, `in_channels=3`,
`hidden_dim=128`, `num_queries=100`, `num_vertices=64`, `nheads=8`,
`num_encoder_layers=2`, `num_decoder_layers=3`, `dim_feedforward=512`, `dropout=0.1`,
`score_threshold=0.5`, `corner_threshold=0.5`, `min_area=4.0`, `category_id=1`,
`background_weight=0.1`, and `loss_weights` (class 1, coordinates 5, corners 1).
The query budget limits predictable instances; the vertex budget limits each ring's representation.

### Sat2Graph

The default `gte_mode="offset_21ch"` represents a graph on a grid with `S=target_stride`, `D=num_directions`,
`Hs=ceil(H/S)`, and `Ws=ceil(W/S)` (including partial boundary cells). Raw outputs are
`v_logits [B,1,Hs,Ws]`, `v_offset [B,2,Hs,Ws]`, `e_logits [B,D,Hs,Ws]`, and
`e_vec [B,2D,Hs,Ws]`. Offsets are relative to grid-cell centers; edge vectors are
normalized by `max_edge_len`, with both regressions bounded by `tanh`.

The `sat2graph` encoder densifies line/graph edges and supplies `v_target`, `v_offset`,
`v_mask`, `e_prob`, `e_vec [D,2,Hs,Ws]`, and `e_mask`. Losses combine vertex focal
(or BCE), masked offset L1, directional edge BCE, and masked edge-vector L1.
Python decoding performs vertex NMS, projects outgoing tips, matches nearby vertices,
prefers mutually supported edges, and compacts the graph.

Key parameters: shared `backbone` (default `resnet34`), `pretrained=False`,
`target_stride=4`, `num_directions=6`, `max_edge_len=24.0`,
`vertex_threshold=0.35`, `edge_threshold=0.35`, `nms_radius=2` (grid cells),
`match_radius=10.0` (pixels), `use_focal_loss`, `simplify_tolerance`, `as_lines`,
and `loss_weights`. Encoder stride, direction count, and vector scale must match;
`node_spacing=12.0` controls target densification.

The [CityScale](../../configs/line/sat2graph_cityscale_paper.yaml) and
[SpaceNet](../../configs/line/sat2graph_spacenet_paper.yaml) paper configs use
`gte_mode="official_19ch"`, a stride-one `dla_sat2graph` decoder and 352 px tiles.
The [Sat2Graph](https://arxiv.org/abs/2007.09547) representation packs one vertex
logit and six interleaved (edge logit, dx, dy) triples into `gte [B,19,H,W]`.
The two binary classifiers use a single logit per decision. The linear vectors
use a 25 px scale. The encoder places one positive per vertex, separates nearby
unconnected vertices and respects explicit graph IDs at overpasses. Use
`planarize: false` and imagery at 1 m/px for the configured spacing. Directional
matching combines endpoint error with forward and reciprocal cosine penalties.
This path uses graph supervision only and does not import TensorFlow weights.
For either layout, pass `image_size=(height, width)` to standalone `decode_gte`
when the grid includes padding. Model predictions use the input extent.

### SAM-Road

In the default `architecture="mini"` mode choose a pyramid backbone (such as `resnet18`, `resnet34`, or `swin_t`),
or the local mini `vit_tiny`/`vit_base` backbones. The latter are small convolution/ViT pyramids initialized without SAM
weights (`pretrained=True` is unsupported for mini ViTs).
`forward_raw` returns full-resolution `keypoint_logits [B,1,H,W]` and
`road_logits [B,1,H,W]`, plus stride-4 `image_embed [B,E,Hs,Ws]`.

The `sam_road` encoder extends GraphEncoder with `keypoint_heatmap` and `road_mask`;
padded `graph_nodes`, `graph_edges`, `num_nodes`, and `num_edges` supervise topology.
Training combines keypoint focal loss, road BCE, and balanced topology BCE.
`TopoNetEdgeClassifier` samples features along candidate segments and attends over
neighbors per source node. Its geometry uses **input-image pixel coordinates**, not
embedding-grid coordinates. Decoding uses keypoint NMS and `score_neighbors()`,
then aggregates directed scores into an undirected graph.

Key parameters: `backbone="vit_tiny"`, `pretrained=False`, `decoder_channels`,
`feat_channels`, `embed_dim`, `edge_hidden`, `num_sample_pts=5`, `edge_radius=40.0`,
`max_neighbors=8`, `num_heads=4`, `num_layers=2`, `max_nodes=512`,
`max_train_nodes=512`, `node_threshold=0.3`, `nms_radius=4.0`,
`edge_threshold=0.5`, `node_jitter`, `as_lines`, and `loss_weights`.
Encoder `node_spacing`, `sigma`, node/edge budgets, and `line_width` control targets.
The [CityScale](../../configs/line/sam_road_cityscale_paper.yaml) and
[SpaceNet](../../configs/line/sam_road_spacenet_paper.yaml) paper configs use
`architecture="official"` with SAM ViT-B at 512 and 256 px. The dataset normalizes
RGB before `forward_raw`. The decoder upsamples stride-16 features into keypoint
and road masks, cropping right/bottom padding. TopoNet samples the padded feature
grid at both endpoints and encodes their displacement. Training and inference
both use at most 16 neighbors within 64 pixels. The loss adds mean mask BCE and
valid-pair BCE. ONNX export covers the encoder and pixel decoder. Topology scoring
uses the PyTorch model with the matching trained weights.

```python
from earthvec.models.line.sam_road import SAMRoadVectorizer

# Initialize just the image encoder from Meta SAM.
model = SAMRoadVectorizer(architecture="official", image_size=512)
model.load_sam_backbone("sam_vit_b_01ec64.pth")

# Alternatively, load all three modules at the checkpoint's trained resolution.
model = SAMRoadVectorizer.from_official("sam_road.ckpt")
```

The Meta loader resizes absolute positions and global relative positions with
bicubic interpolation by default. Pass `interpolation="bilinear"` for the
[htcr/sam_road](https://github.com/htcr/sam_road) initialization rule. The full
loader expects the standard ViT-B, two-channel map decoder and TopoNet weights.
Pass the dataset-specific detection thresholds from the corresponding YAML when
loading weights directly.

## Building from Config & Training

Examples under `configs/polygon/` and `configs/line/` support offline initialization.

| Method | Config |
|---|---|
| `polyworld` | [polyworld_crowdai.yaml](../../configs/polygon/polyworld_crowdai.yaml) |
| `polybuilding` | [polybuilding_crowdai.yaml](../../configs/polygon/polybuilding_crowdai.yaml) |
| `sat2graph` | [sat2graph_cityscale.yaml](../../configs/line/sat2graph_cityscale.yaml) |
| `sam_road` | [sam_road_cityscale.yaml](../../configs/line/sam_road_cityscale.yaml) |

```python
import torch
from earthvec.models import build_model

# Offline construction only: random weights are not useful predictions.
model = build_model({"type": "polyworld", "backbone": "resnet18", "pretrained": False})
outputs = model.forward_raw(torch.randn(1, 3, 128, 128))
# With an encoded batch: losses = model.compute_loss(outputs, batch)
# For inference: model.eval(); vectors = model.postprocess(outputs, batch)
```

Set `data.train`/`data.val` to local dataset roots, choose matching parameters in the
`model` and `encoder` sections, and configure optimizer/epochs/batch size in `train`.
The CLI falls back to `model.default_encoder` if `encoder` is omitted; this selects
encoder defaults, not automatic synchronization of every model parameter.
Use `collate_fn` from `earthvec.datasets` for custom DataLoaders.

```bash
earthvec train --config configs/polygon/polyworld_crowdai.yaml
earthvec train --config configs/polygon/polybuilding_crowdai.yaml
earthvec train --config configs/line/sat2graph_cityscale.yaml
earthvec train --config configs/line/sam_road_cityscale.yaml
```

See [Datasets & Geospatial Data Layer](datasets.md) for target encoder details.

## ONNX Deployment Boundary

All four new methods export **`forward_raw` only**; polygon/graph reconstruction stays
in Python. PolyBuilding query decoding and Sat2Graph GTE decoding consume the raw
predictions. **PolyWorld and SAM-Road require the SAME TRAINED PyTorch checkpoint
alongside ONNX**: their learned `AttentionalGNN`/matching and `TopoNet` topology heads
are not included in the raw exported tensors. A freshly initialized postprocessor can
run but cannot reproduce the trained model's vectors.

```bash
earthvec export --config configs/polygon/polyworld_crowdai.yaml \
    --weights polyworld_trained.pth --output polyworld.onnx
earthvec predict --config configs/polygon/polyworld_crowdai.yaml \
    --onnx polyworld.onnx --weights polyworld_trained.pth \
    --input city.tif --output buildings.gpkg
```

For Python deployment, pass the checkpoint-loaded CPU model as `ORTPredictor`'s
postprocessor; use the same config and weights that produced the ONNX file.
Raw-output numerical verification does not establish accuracy or paper reproduction.
GraphVec likewise exports `embedding`, not a `node_embed` tensor, and its learned edge
classifier is used by Python post-processing.

## Registering a Custom Method

```python
from earthvec.core.registry import MODELS
from earthvec.models.base import BasePolygonVectorizer

@MODELS.register("my_vectorizer")
class MyVectorizer(BasePolygonVectorizer):
    default_encoder = "mask"
    ...
```
