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

HoliTracer uses reflected RGB context, bilinear resampling, half-window steps,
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
