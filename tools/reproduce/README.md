# Paper evaluation

Run these commands from the EarthVec checkout. The registry in
[paper_registry.py](paper_registry.py) links each method to its paper, target
tables, weight source, dataset protocol and model YAML. All commands default to
CPU. They use local weights and do not download or train anything.

## Inspect the inputs

```bash
export EARTHVEC_DATA_ROOT=/path/to/data
export EARTHVEC_WEIGHTS_ROOT=/path/to/models
python tools/reproduce/check_readiness.py --output-md readiness.md --output-json readiness.json
```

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

## Evaluate

```bash
python tools/reproduce/eval_paper.py --paper holitracer --dataset whu_building \
  --split test --device cpu --batch-size 1 --max-images 1 \
  --seg-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/seg/best_model.pth" \
  --tracer-checkpoint "$EARTHVEC_WEIGHTS_ROOT/whubuilding/vector/best_model.pth" \
  --output-json whu.json --save-coco whu_predictions.json

python tools/reproduce/eval_paper.py --paper polyworld --dataset crowdai \
  --data-root data/crowdai --checkpoint weights/trained_weights --split val \
  --output-json polyworld.json

python tools/reproduce/eval_paper.py --paper sam_road --dataset cityscale \
  --data-root data/cityscale --checkpoint weights/cityscale.ckpt --split test \
  --output-json cityscale.json
```

Only use trusted checkpoint and pickle graph files. Set `--config` to override
the registry YAML. Remove `--max-images` for a complete split. The limit counts
**full scenes**. Batch size controls windows or small chips and the VLR tracer
batch. A full HoliTracer scene can require thousands of encoder windows.

## Benchmark protocols

```bash
python tools/reproduce/check_readiness.py --small
python tools/reproduce/eval_paper.py --paper hisup --dataset crowdai --small
python tools/reproduce/eval_paper.py --paper polyworld --dataset crowdai --small
python tools/reproduce/eval_paper.py --paper ffl --dataset crowdai --small
python tools/reproduce/eval_paper.py --paper ffl --dataset inria --polygonize-method asm
python tools/reproduce/eval_paper.py --paper sam_road --dataset spacenet3_roads
```

**CrowdAI** uses `val/annotation.json` (60,317 images). Both commands accept
`--small` for `val/annotation-small.json` (1,820 images). Single-class labels
and predictions use category 1 in the metrics and exported COCO files. Source
annotations retain their original IDs. Install `pycocotools` for standard mask AP.

**PolyWorld** uses 320 px RGB chips divided by 255. With released weights,
`--bn-mode auto` selects training mode under `torch.no_grad()` and a default
batch size of 6. Batch composition affects the predictions. Native EarthVec
checkpoints default to evaluation mode. Use `--bn-mode eval` or
`--bn-mode train` and `--batch-size` to override these settings.

**FFL** standardizes each RGB channel over the full image after scaling to
[0, 1]. CrowdAI keeps its native 300 px grid. Inria blends segmentation
probabilities and frame fields from 1024 px windows with 200 px overlap using
[distance-to-border weights](https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning/blob/master/frame_field_learning/inference.py).
Polygonization runs once per scene. The YAML selects the method unless
`--polygonize-method simple`, `acm` or `asm` overrides it. For mask-labeled
building scenes, `overall_pixel_IoU`, `overall_pixel_F1` and `overall_pixel_Acc`
pool pixel counts over all scenes using every predicted polygon. Standard
COCO AP retains its limit of 100 detections per image.

**SAM-Road** in official mode averages overlapping mask probabilities, extracts
nodes once per scene, then scores neighbors in batches using cached embeddings.
The evaluator averages both directions and all observations of each undirected
edge before thresholding. [CityScale](https://github.com/htcr/sam_road/blob/main/config/toponet_vitb_512_cityscale.yaml)
uses 16 windows per axis and a 64 px margin. For 400 px SpaceNet scenes the
default is 2 windows per axis with no margin. Set `--patches-per-edge 16` for
the denser [upstream SpaceNet grid](https://github.com/htcr/sam_road/blob/main/config/toponet_vitb_256_spacenet.yaml).
The JSON records the grid and edge aggregation. APLS and TOPO-F1 use EarthVec metrics.

**HoliTracer** uses reflected RGB context, bilinear resampling, half-window steps,
and classification after averaging full-scene logits. The WHU context factors
are 1, 3 and 6. GLH and VHR use 1, 5 and 10. The release inference spacing is
25 px for WHU and 50 px for GLH and VHR. A custom YAML controls tracer spacing
directly. The CLI scores Stage 1 against the pixel mask. It reconstructs
contours once on the full image, then scores Stage 2 against
`coco_label_with_inter.json` when present. Without that file the CLI derives
ground truth polygons from masks. Predictions preserve the source image IDs.

The JSON separates measurements from published targets. Scores use percentage
points except for PoLiS (px), MTA (degrees) and N-ratio. Undefined measurements
are null. HoliTracer AP uses the legacy detection limits of 500, 1000 and 2000.
With pycocotools, `COCO_AP`, `COCO_AP50` and `COCO_AP75` use standard COCO limits.
The fallback uses EarthVec polygon overlap and rasterization, so AP can differ
from COCO mask AP. The legacy PoLiS convention reports zero if there are no
nonzero matches. Inspect AP and coverage before interpreting a zero distance.

Raw AWS SpaceNet 3 training chips do not define a paper test split. For the
released 1 m benchmark, place `data_split.json` alongside `RGB_1.0_meter/`
containing `<id>__rgb.png` and `<id>__gt_graph.p`. The CLI also accepts explicit
labeled `test/` or `val/` directories. For raw AWS layouts use
`aois: [AOI_2_Vegas, AOI_3_Paris]` in the dataset configuration to restrict
cities. SpaceNet adapters warn and skip images with unfinished aria2 downloads.
Road training with labeled AOI directories skips unmatched chips. Supply the
paper's exact split and scale before comparing EarthVec APLS or TOPO scores
with a published result.
