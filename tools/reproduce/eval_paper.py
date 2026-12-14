"""Run a paper configuration over a labeled split, one complete scene at a time.

Example:
  python tools/reproduce/eval_paper.py --paper holitracer --dataset whu_building \
    --data-root data --seg-checkpoint seg.pth --tracer-checkpoint vector.pth \
    --device cpu --output-json results.json --save-coco predictions.json

Only use trusted legacy checkpoints and pickle graphs. The CLI never downloads
weights. Reported overlap, F1, APLS and AP scores are percentage points.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from earthvec.core.config import load_config
from earthvec.core.structures import GeoMeta, VectorCollection
from earthvec.datasets.base import mask_to_vectors
from earthvec.engine.predictor import GeoInferencePipeline
from earthvec.geo.raster import RasterReader
from earthvec.geo.tiling import TileGrid
from earthvec.metrics import LineMetrics, PolygonMetrics, mask_metrics, pixel_metrics, polis
from earthvec.metrics.polygon import _binary_counts, _binary_scores
from earthvec.models import build_model
from earthvec.models.line.sam_road import SAMRoadVectorizer
from earthvec.models.polygon.ffl.model import FFLVectorizer
from earthvec.models.polygon.holitracer import (
    LEGACY_OFFSET,
    load_legacy_holitracer_checkpoint,
    mask_contour_reconstruction,
)
from earthvec.models.polygon.polyworld.model import PolyWorldVectorizer
from earthvec.postprocess.line_extract import compact_graph, graph_to_collection
from earthvec.postprocess.polygonize import rasterize_polygons
from tools.reproduce.check_readiness import checkpoint_files, scenes, write
from tools.reproduce.paper_registry import DATASETS, PAPERS, ROOT, resolve_root
from tools.reproduce.sam_road import graph_points, patch_origins, score_edges

HOLI_LIMITS = [500, 1000, 2000]
HOLI_AREAS = [[0, 1e10], [0, 128**2], [128**2, 512**2], [512**2, 1e10]]


def _official_polyworld(source, params):
    model = PolyWorldVectorizer.from_official(source, **params)
    # Distinguish release bundles from native EarthVec states using the same architecture.
    model.official_polyworld_weights = True
    return model


def load_model(paper, config, checkpoints):
    """Dispatch full EarthVec states and the supported official releases strictly."""
    params = dict(config)
    if params.pop("type") != paper:
        raise ValueError("The model type in --config does not match --paper")
    params["pretrained"] = False
    if len(checkpoints) == 2 and paper == "holitracer":
        return load_legacy_holitracer_checkpoint(*checkpoints, strict=True, **params)
    if len(checkpoints) != 1:
        raise ValueError("Provide --checkpoint or both HoliTracer stage checkpoints")
    path = Path(checkpoints[0])
    if paper == "hisup":
        model = build_model(dict(type=paper, **params))
        model.load_checkpoint(str(path), strict=True)
        return model
    if paper == "sam_road" and params.get("architecture") == "official":
        return SAMRoadVectorizer.from_official(path, **params)
    if paper == "polyworld" and (
        path.is_dir() or path.name in {"polyworld_backbone", "polyworld_matching", "polyworld_seg_head"}
    ):
        return _official_polyworld(path, params)
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model", "net"):
        if paper == "polyworld" and key == "model" and "matching" in state:
            break
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if paper == "ffl" and any(k.startswith(("seg_module.", "crossfield_module.")) for k in state):
        params.pop("official_decoder", None)
        params.pop("backbone", None)
        return FFLVectorizer.from_official(state, **params)
    if paper == "polyworld" and any(
        k.partition(".")[0]
        in {"polyworld_backbone", "polyworld_matching", "polyworld_seg_head", "seg_head", "head_ver"}
        for k in state
    ):
        return _official_polyworld(state, params)
    model = build_model(dict(type=paper, **params))
    model.load_state_dict(state, strict=True)
    return model


def _starts(length, size):
    # Match seg/engine/infer_img.py including the repeated final window when
    # length is a multiple of half the field of view.
    if length < size:
        return [0]
    step = size // 2
    return [min(i, length - size) for i in range(0, length - step + 1, step)]


def _normalize(rgb):
    # Same float32 mean/std and OpenCV operations as normalize_function_mm.
    data = rgb.astype(np.float32)
    mean = np.array([[123.675, 116.28, 103.53]], np.float32).astype(np.float64)
    std = np.array([[58.395, 57.12, 57.375]], np.float32).astype(np.float64)
    cv2.subtract(data, mean, data)
    cv2.multiply(data, 1 / std, data)
    return torch.from_numpy(data).permute(2, 0, 1)


@torch.no_grad()
def whole_mask(model, rgb, size, batch_size, device, amp):
    """Average raw logits over overlapping windows, then compute full-image probabilities."""
    factors = tuple(model.multiscale_factors)
    if size < 2 or factors[0] != 1 or any(f < 1 for f in factors):
        raise ValueError("Expected a positive view size >=2 and a fine view followed by context scales")
    h, w = rgb.shape[:2]
    margin = (max(factors) - 1) * size // 2
    padded = np.pad(
        rgb, ((margin, margin + max(0, size - h)), (margin, margin + max(0, size - w)), (0, 0)), mode="reflect"
    )
    coords = [(y, x) for y in _starts(h, size) for x in _starts(w, size)]
    total = np.zeros((2, h, w), np.float32)
    count = np.zeros((h, w), np.float32)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        inputs = []
        for y, x in chunk:
            views = []
            for f in factors:
                side = size * f
                start = margin - (side - size) // 2
                crop = padded[y + start : y + start + side, x + start : x + start + side]
                views.append(_normalize(cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)))
            inputs.append(torch.stack(views))
        with torch.autocast(device.type, enabled=amp):
            outputs = model.forward_raw(torch.stack(inputs).to(device))["seg_logits"]
        for (y, x), logits in zip(chunk, outputs.float().cpu().numpy()):
            if logits.shape[0] != 2:
                raise ValueError("HoliTracer paper evaluation requires two logits")
            if logits.shape[1:] != (size, size):
                logits = cv2.resize(logits.transpose(1, 2, 0), (size, size)).transpose(2, 0, 1)
            total[:, y : y + size, x : x + size] += logits[:, : min(h, size), : min(w, size)]
            count[y : y + size, x : x + size] += 1
    total /= count
    # At threshold 0.5, strict greater-than reproduces argmax's tie to background.
    threshold = model.seg_model.score_threshold
    if threshold == 0.5:
        return total[1] > total[0]
    return torch.from_numpy(total).softmax(dim=0)[1].numpy() > threshold


@torch.no_grad()
def holitracer_scene(model, path, size, batch_size, device, amp):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable image {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    del bgr
    mask = whole_mask(model, rgb, size, batch_size, device, amp)
    polygons = [p for p, _ in mask_contour_reconstruction(mask, min_area=model.min_area)]
    if model.tracer_model is None:
        raise ValueError("Full HoliTracer evaluation requires Stage 2")
    # Omit scores so refine_polygons uses the legacy area-based confidence.
    with torch.autocast(device.type, enabled=amp):
        features = model.tracer_model.refine_polygons(_normalize(rgb).to(device), polygons) if polygons else []
    return VectorCollection(features, GeoMeta(*mask.shape)), mask


def _legacy_vector_scores(images, truth, predictions, use_coco):
    """Mirror tools/eval/vector_evaluation.py, including its nonzero PoLiS mean.

    The script counts raw first-ring coordinates (including a repeated closing
    point) and computes C-IoU only over annotated images. Merging RLEs avoids
    allocating a full 12,800-square bitmap per instance.
    """
    if use_coco:
        from pycocotools import mask as coco_mask

    def group(annotations):
        grouped = defaultdict(list)
        for a in annotations:
            grouped[a["image_id"]].append(a["segmentation"][0])
        return grouped

    def exterior(rings):
        return VectorCollection.from_coco_annotations([{"segmentation": [ring]} for ring in rings])

    def union(rings, h, w):
        return coco_mask.merge(coco_mask.frPyObjects(rings, h, w))

    gt, dt = group(truth), group(predictions)
    distances, rows = [], []
    for image in images:
        key = image["id"]
        if not gt[key]:
            continue
        h, w = image["height"], image["width"]
        pred, ref = exterior(dt[key]), exterior(gt[key])
        if dt[key]:
            distance = polis(pred, ref)
            if math.isfinite(distance) and distance != 0:
                distances.append(distance)
        if not use_coco:
            scores = pixel_metrics(pred, ref, h, w)
            iou, f1 = scores["iou"], scores["f1"]
        elif not dt[key]:
            iou = f1 = 0.0
        else:
            a, b = union(dt[key], h, w), union(gt[key], h, w)
            inter = float(coco_mask.area(coco_mask.merge([a, b], intersect=True)))
            area = float(coco_mask.area(a)) + float(coco_mask.area(b))
            iou = inter / (area - inter + 1e-9) if area > inter else 1.0
            f1 = 2 * inter / (area + 1e-9) if area else 1.0
        n = sum(len(r) // 2 for r in dt[key])
        m = sum(len(r) // 2 for r in gt[key])
        rows.append((iou, f1, iou * (1 - abs(n - m) / (n + m + 1e-9))))
    means = np.mean(rows, axis=0) if rows else [float("nan")] * 3
    return dict(polis=float(np.mean(distances)) if distances else 0.0, iou=means[0], f1=means[1], ciou=means[2])


def _coco_ap(images, truth, predictions, legacy=False):
    """COCO segmentation precision. Compute from the precision tensor so a
    custom maxDets[-1] does not hit COCOeval.summarize's hard-coded 100.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(
            images=images,
            annotations=[dict(a, category_id=1) for a in truth],
            categories=[{"id": 1, "name": "foreground"}],
            info={},
        )
        gt.createIndex()
        if predictions:
            dt = gt.loadRes([dict(a, category_id=1) for a in predictions])
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "segm")
        ev.params.catIds = [1]
        if legacy:
            ev.params.maxDets = HOLI_LIMITS
            ev.params.areaRng = HOLI_AREAS
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]
    result = {}
    for key, threshold in (("AP", None), ("AP50", 0.5), ("AP75", 0.75)):
        values = precision if threshold is None else precision[np.isclose(ev.params.iouThrs, threshold)]
        valid = values[values >= 0]
        result[key] = float(valid.mean()) if valid.size else float("nan")
    return result


def _percent(x):
    return 100 * x if x >= 0 else None


def _polygon_scores(evaluator, images, truth, predictions, pixels, holi):
    standard = _coco_ap(images, truth, predictions)
    ap = _coco_ap(images, truth, predictions, True) if holi and standard is not None else standard
    requested = ["mta"] if holi else ["ciou", "f1", "polis", "mta"]
    scores = evaluator.compute(requested if ap is not None else [*requested, "ap"])
    if holi:
        scores.update(_legacy_vector_scores(images, truth, predictions, standard is not None))

        def vertices(annotations):
            rings = (a["segmentation"][0] for a in annotations)
            return sum(len(r) // 2 - int(r[:2] == r[-2:]) for r in rings)

        n_gt = vertices(truth)
        scores["n_ratio"] = vertices(predictions) / n_gt if n_gt else float("nan")
    ap = scores if ap is None else ap
    metrics = {k: _percent(ap[k]) for k in ("AP", "AP50", "AP75")}
    metrics.update(
        {
            "PoLiS": scores["polis"],
            "CIoU": _percent(scores["ciou"]),
            "MTA": scores["mta"],
            "N-ratio": scores["n_ratio"],
            "IoU": _percent(scores["iou"]),
            "F1": _percent(scores["f1"]),
        }
    )
    if pixels:
        metrics.update(vector_IoU=metrics["IoU"], vector_F1=metrics["F1"])
        for key in ("IoU", "F1"):
            metrics[key] = _percent(float(np.mean([m[key.lower()] for m in pixels])))
    if standard is not None:
        metrics.update({"COCO_" + k: _percent(v) for k, v in standard.items()})
    return metrics, "pycocotools" if standard is not None else "earthvec.metrics"


def _ffl_input(rgb):
    """Lydorn channel statistics on the entire RGB image, before tiling."""
    data = rgb.astype(np.float32) / 255.0
    mean, std = cv2.meanStdDev(data)
    data -= mean.ravel().astype(np.float32)
    data /= np.maximum(std.ravel().astype(np.float32), 1e-6)
    return torch.from_numpy(data).permute(2, 0, 1).contiguous()


@torch.no_grad()
def ffl_scene(pipeline, rgb):
    """Blend segmentation probabilities and frame fields, then polygonize once."""
    h, w = rgb.shape[:2]
    image = _ffl_input(rgb)
    size = pipeline.tile_size
    tiles = TileGrid(h, w, size, pipeline.overlap)
    # The external zero border gives each boundary pixel positive weight.
    ph, pw = min(h, size), min(w, size)
    weight = distance_transform_edt(np.pad(np.ones((ph, pw), bool), 1))[1:-1, 1:-1]
    weight = torch.from_numpy(weight).float()
    total = torch.zeros(h, w)
    fused = {}
    for start in range(0, len(tiles), pipeline.batch_size):
        chunk = tiles[start : start + pipeline.batch_size]
        windows = [(slice(t.row_off, t.row_off + ph), slice(t.col_off, t.col_off + pw)) for t in chunk]
        inputs = torch.stack([image[:, y, x] for y, x in windows]).to(pipeline.device)
        with torch.autocast(pipeline.device.type, enabled=pipeline.amp):
            outputs = pipeline.model.forward_raw(inputs)
        for y, x in windows:
            total[y, x] += weight
        for name, tensor in outputs.items():
            if name not in fused:
                fused[name] = torch.zeros(1, tensor.shape[1], h, w)
            for (y, x), values in zip(windows, tensor.float().cpu()):
                fused[name][0, :, y, x].addcmul_(values, weight)
    for tensor in fused.values():
        tensor.div_(total)
    return pipeline.model.postprocess(fused, {"meta": [GeoMeta(h, w)]})[0]


@torch.no_grad()
def sam_road_scene(pipeline, rgb, patches_per_edge, sample_margin=0):
    """Fuse overlapping SAM masks, then query cached embeddings with one global node set."""
    model, size, device = pipeline.model, pipeline.tile_size, pipeline.device
    h, w = rgb.shape[:2]
    origins = patch_origins(h, w, size, patches_per_edge, sample_margin)
    image = pipeline._to_tensor(rgb, None)
    if min(h, w) < size:
        image = torch.nn.functional.pad(image, (0, max(0, size - w), 0, max(0, size - h)))
    maps = torch.zeros(2, *image.shape[-2:])
    counts = torch.zeros_like(maps[0])
    batches = []
    for start in range(0, len(origins), pipeline.batch_size):
        chunk = origins[start : start + pipeline.batch_size]
        inputs = torch.stack([image[:, y : y + size, x : x + size] for x, y in chunk])
        with torch.autocast(device.type, enabled=pipeline.amp):
            raw = model.forward_raw(inputs.to(device))
        batches.append((chunk, raw["image_embed"].cpu()))
        masks = torch.cat([raw["keypoint_logits"], raw["road_logits"]], dim=1).float().sigmoid().cpu()
        for (x, y), mask in zip(chunk, masks):
            maps[:, y : y + size, x : x + size] += mask
            counts[y : y + size, x : x + size] += 1
    # Margins excluded by the official sampling grid remain background.
    maps.div_(counts.clamp_min_(1))
    points = graph_points(maps[:, :h, :w].numpy(), model)
    edges, scores = score_edges(model, points, batches, size, device)
    points, edges = compact_graph(points, edges)
    return graph_to_collection(points, edges, scores, GeoMeta(h, w), model.as_lines)


def _crowd_batch(pipeline, items, transforms, *, ffl=False):
    """Apply the validation resize once and map predictions back to native chip coordinates."""
    size = next(((t["width"], t["height"]) for t in transforms if t["type"] == "resize"), None)
    inputs, metas, originals = [], [], []
    for scene in items:
        with RasterReader(scene.path) as reader:
            rgb = reader.read()
            originals.append(reader.meta)
        if size and not ffl:
            rgb = cv2.resize(rgb, size)
        inputs.append(_ffl_input(rgb) if ffl else pipeline._to_tensor(rgb, None))
        metas.append(GeoMeta(*rgb.shape[:2]))
    results = pipeline._run(torch.stack(inputs), metas)
    for pred, src, dst in zip(results, metas, originals):
        pred = pred.scale(dst.width / src.width, dst.height / src.height)
        pred.meta = dst
        yield pred


def evaluate(args):
    paper, dataset = args.paper, args.dataset
    if dataset not in PAPERS[paper].benchmarks:
        raise ValueError(f"{paper} has no registered protocol for {dataset}")
    bench = PAPERS[paper].benchmarks[dataset]
    split = args.split or DATASETS[dataset].split
    config_path = args.config or ROOT / bench.config
    cfg = load_config(str(config_path)).to_dict()
    infer = cfg.get("infer", {})
    data = cfg.get("data", {})
    size = int(infer.get("tile_size", data.get("tile_size", 512)))
    ffl = paper == "ffl"
    sam = paper == "sam_road" and cfg["model"].get("architecture") == "official"
    if args.small and (dataset != "crowdai" or split != "val"):
        raise ValueError("--small applies only to CrowdAI validation")
    if args.polygonize_method:
        if not ffl:
            raise ValueError("--polygonize-method applies only to FFL")
        cfg["model"]["polygonize_method"] = args.polygonize_method
    if args.patches_per_edge and not sam:
        raise ValueError("--patches-per-edge requires official SAM-Road")
    if sam:
        patches_per_edge = args.patches_per_edge or infer.get("patches_per_edge", 2)
        sample_margin = infer.get("sample_margin", 0)
    root = resolve_root(args.data_root, dataset)
    holi = paper == "holitracer"
    if args.seg_checkpoint or args.tracer_checkpoint:
        if not (holi and args.seg_checkpoint and args.tracer_checkpoint and not args.checkpoint):
            raise ValueError("Use both stage checkpoints for HoliTracer, without --checkpoint")
        paths = [args.seg_checkpoint, args.tracer_checkpoint]
    elif args.checkpoint:
        paths = [args.checkpoint]
    else:
        paths = checkpoint_files(args.weights_root, paper, dataset)
    if not paths:
        raise ValueError("No checkpoint found. Supply trained weights before evaluation.")
    records, roads = scenes(root, dataset, split, args.max_images, small=args.small)
    if roads and args.save_coco:
        raise ValueError("--save-coco requires a polygon model")
    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires --device cuda")
    if holi and dataset == "vhr_road" and Path(config_path).resolve() == (ROOT / bench.config).resolve():
        # configs/vector_config/vhrroad_infer.yaml uses 50, training uses 25.
        cfg["model"]["tracer"]["d"] = 50.0
    model = load_model(paper, cfg["model"], paths).to(device).eval()
    official_polyworld = getattr(model, "official_polyworld_weights", False)
    batch_size = args.batch_size or (6 if official_polyworld else 1)
    bn_mode = args.bn_mode
    if bn_mode == "auto":
        bn_mode = "train" if official_polyworld else "eval"
    if holi:
        if not model.requires_multiscale_context or model.tracer_model is None:
            raise ValueError("HoliTracer requires context and a tracer")
        model.tracer_model.tracer_batch_size = batch_size
    else:
        pipeline = GeoInferencePipeline(
            model,
            tile_size=size,
            overlap=infer.get("overlap", size // 4),
            device=args.device,
            batch_size=batch_size,
            normalize=data.get("normalize", "imagenet"),
            snap_distance=infer.get("snap_distance", 4),
            amp=args.amp,
            skip_empty=False,
        )
    # GeoInferencePipeline sets eval() in its constructor. Apply the release mode last.
    model.train(bn_mode == "train")
    evaluator = (
        LineMetrics(compute_distances=False)
        if roads
        else PolygonMetrics(**({"max_dets": HOLI_LIMITS, "area_ranges": HOLI_AREAS} if holi else {}))
    )
    images, truth, predictions, pixels = [], [], [], []
    pixel_counts = np.zeros(4, dtype=np.int64)
    for i, scene in enumerate(records):
        if dataset == "crowdai":
            if i % batch_size == 0:
                chips = _crowd_batch(pipeline, records[i : i + batch_size], data.get("val_transforms", []), ffl=ffl)
            pred = next(chips)
        elif holi:
            pred, mask = holitracer_scene(model, scene.path, size, batch_size, device, args.amp)
        elif sam or ffl:
            with RasterReader(scene.path) as reader:
                rgb = reader.read()
            if sam:
                pred = sam_road_scene(pipeline, rgb, patches_per_edge, sample_margin)
            else:
                pred = ffl_scene(pipeline, rgb)
        else:
            pred = pipeline.predict_raster(scene.path, to_geo=False)
        meta = pred.meta
        if roads:
            gt = roads._full_vectors(i)
            if Path(scene.path).parent.name == "RGB_1.0_meter":
                # htcr SpaceNet graphs are stored in bottom-origin (row, column).
                gt = gt.map_coords(lambda xy: np.stack([xy[:, 0], meta.height - xy[:, 1]], axis=1))
            evaluator.update(pred, gt)
            continue
        # Reports and saved predictions use one foreground ID for all single-class benchmarks.
        for feature in pred:
            feature.category_id = 1
        if scene.mask:
            with RasterReader(scene.mask, [1]) as reader:
                gt_mask = reader.read()[..., 0] > 0
            if gt_mask.shape != (meta.height, meta.width):
                raise ValueError(f"Image and mask sizes disagree for {scene.path}")
            if holi:
                pixels.append(mask_metrics(mask, gt_mask))
            else:
                mask = rasterize_polygons([f.geometry for f in pred], meta.height, meta.width)
            pixel_counts += _binary_counts(mask, gt_mask)
        if scene.annotations is not None:
            if holi:
                # Legacy COCO records use pixel indices, EarthVec uses corner coordinates.
                pred = pred.translate(-LEGACY_OFFSET, -LEGACY_OFFSET)
            annotations = [dict(a, category_id=1) for a in scene.annotations]
            gt = VectorCollection.from_coco_annotations(annotations, meta)
            for a in annotations:
                a.update(id=len(truth) + 1, iscrowd=a.get("iscrowd", 0))
                truth.append(a)
        else:
            gt = mask_to_vectors(gt_mask.astype(np.uint8), meta, min_area=0)
            truth.extend(gt.to_coco_annotations(scene.image_id, len(truth) + 1))
        images.append(dict(id=scene.image_id, file_name=Path(scene.path).name, height=meta.height, width=meta.width))
        predictions.extend(pred.to_coco_annotations(scene.image_id, len(predictions) + 1))
        evaluator.update(pred, gt, scene.image_id, meta.height, meta.width)
    if roads:
        result = evaluator.compute()
        metrics = {
            k: _percent(result[v]) for k, v in (("APLS", "apls"), ("TOPO-F1", "topo_f1"), ("Buffer-F1", "buffer_f1"))
        }
        backend = "earthvec.metrics"
    else:
        metrics, backend = _polygon_scores(evaluator, images, truth, predictions, pixels, holi)
        if pixel_counts.sum():
            overall = _binary_scores(*pixel_counts)
            metrics.update(
                overall_pixel_IoU=_percent(overall["iou"]),
                overall_pixel_F1=_percent(overall["f1"]),
                overall_pixel_Acc=_percent(overall["accuracy"]),
            )
        if args.save_coco:
            write(args.save_coco, json.dumps(predictions, allow_nan=False))
    protocol = dict(
        tile_size=size,
        device=args.device,
        amp=args.amp,
        batch_size=batch_size,
        bn_mode=bn_mode,
        units="percent except PoLiS (px), MTA (degrees), N-ratio (ratio)",
    )
    if dataset == "crowdai":
        protocol.update(small=args.small, annotation="annotation-small.json" if args.small else "annotation.json")
    if ffl:
        protocol.update(
            normalize="per_image_rgb_01", polygonize_method=model.polygonize_method, seg_channels=model.seg_channels
        )
        if dataset == "inria":
            protocol.update(overlap=pipeline.overlap, fusion="distance_transform_edt")
    elif paper == "polyworld":
        protocol.update(normalize=pipeline.norm, official_weights=official_polyworld)
    if sam:
        protocol.update(
            inference="sam_road_scene",
            patches_per_edge=patches_per_edge,
            sample_margin=sample_margin,
            edge_aggregation="undirected_mean",
            max_neighbors=model.max_neighbors,
            neighbor_radius=model.neighbor_radius,
            edge_threshold=model.edge_threshold,
        )
    if pixel_counts.sum():
        protocol.update(
            overall_pixel_source="Stage 1 vs mask" if holi else "all rasterized polygons vs mask",
            coco_max_dets=100,
        )
    if holi:
        protocol.update(
            multiscale_factors=model.multiscale_factors,
            step=size // 2,
            tracer_spacing=model.tracer_model.d,
            max_dets=HOLI_LIMITS,
            pixel_source="Stage 1 vs mask",
            vector_source="Stage 2 vs COCO or mask contours",
        )
    return dict(
        paper=paper,
        dataset=dataset,
        split="val-small" if args.small else split,
        config=str(config_path),
        data_root=str(root),
        checkpoints=list(map(str, paths)),
        num_images=len(records),
        protocol=protocol,
        backend=backend,
        metrics={k: float(v) if v is not None and math.isfinite(v) else None for k, v in metrics.items()},
        publication=PAPERS[paper].publication,
        published_targets=bench.targets,
        target_table=bench.table,
        target_note=bench.note,
    )


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", choices=PAPERS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, default=os.getenv("EARTHVEC_DATA_ROOT", "data"))
    parser.add_argument("--weights-root", type=Path, default=os.getenv("EARTHVEC_WEIGHTS_ROOT", "models"))
    parser.add_argument("--split", choices=["test", "val"])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seg-checkpoint", type=Path)
    parser.add_argument("--tracer-checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--batch-size", type=positive, help="Default 6 for released PolyWorld, 1 otherwise")
    parser.add_argument("--small", action="store_true", help="Use CrowdAI annotation-small.json")
    parser.add_argument("--bn-mode", choices=["auto", "eval", "train"], default="auto")
    parser.add_argument("--polygonize-method", choices=["simple", "acm", "asm"], help="FFL polygonizer")
    parser.add_argument("--patches-per-edge", type=positive, help="Override SAM-Road sampling density")
    parser.add_argument("--max-images", type=positive)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--save-coco", type=Path)
    args = parser.parse_args(argv)
    if args.save_coco and args.output_json and args.save_coco.resolve() == args.output_json.resolve():
        parser.error("Use distinct paths for COCO predictions and the metrics report")
    try:
        report = evaluate(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output_json:
        write(args.output_json, payload)
    print(payload)


if __name__ == "__main__":
    main()
