# Models & Method Zoo

Every model inherits from `BaseVectorizer` (`BasePolygonVectorizer` or `BaseLineVectorizer`)
and implements three methods:

- `forward_raw(image) -> dict[str, Tensor]` (pure tensors, ONNX-exportable)
- `compute_loss(outputs, batch) -> dict[str, Tensor]` (must contain `"loss"`)
- `postprocess(outputs, batch) -> list[VectorCollection]` (pixel-space vectors)

## Polygon Vectorization Methods

| Registered Name | Paper / Paradigm | Backbones | Key Features |
|---|---|---|---|
| `holitracer` (`holitracer_seg`, `holitracer_tracer`) | HoliTracer (ICCV 2025) — 2-stage CAN + MCR + VLR PST | `swin_l`, `swin_b`, `swin_t`, `resnet*` | Multi-scale context `(1,3,6)` for large scenes; legacy checkpoint loader |
| `hisup` | HiSup (ISPRS 2023) — Hierarchical Supervision + AFM | `hrnet48`, `hrnet32`, `hrnet18`, `resnet*` | Pure-PyTorch/NumPy AFM (no CUDA extension); ECA fusion; official weight loader |
| `ffl` | Frame Field Learning (CVPR 2021) — Complex `(c0, c2)` Field | `resnet50`, `unet`, `swin*`, `timm` | Full alignment/smoothness/coupling losses; `simple`, `acm`, and `asm` polygonizers |
| `seg_polygon` | Segmentation + Polygonization Baseline | Any registered backbone | Mask + Dice/CE + optional right-angle building regularization |

## Line & Road-Network Vectorization Methods

| Registered Name | Paradigm | Outputs | Post-processing |
|---|---|---|---|
| `centerline_vec` | Multi-task Centerline + Orientation Field $(\cos 2\theta, \sin 2\theta)$ + Junction Heatmap | `centerline_logits`, `direction`, `junction_logits` | Skeletonization, junction clustering, spur pruning, direction-guided gap bridging, topology-preserving DP |
| `graph_vec` | Keypoint / Junction Detection + Pairwise Edge Adjacency Classifier | `node_logits`, `node_offset`, `node_embed` + `score_edges()` | Node NMS, candidate radius pairing, graph edge classification → `GraphFeature` |

## Registering a Custom Method

```python
from earthvec.core.registry import MODELS
from earthvec.models.base import BasePolygonVectorizer

@MODELS.register("my_vectorizer")
class MyVectorizer(BasePolygonVectorizer):
    default_encoder = "mask"
    ...
```
