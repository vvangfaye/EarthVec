"""``earthvec`` command line interface.

Sub-commands::

    earthvec info     [path]                       # environment / raster / vector summary
    earthvec list                                  # registered models, backbones, datasets, ...
    earthvec train    --config cfg.yaml [--override k=v ...]
    earthvec predict  --config cfg.yaml --weights w.pth --input big.tif --output out.gpkg
    earthvec eval     --pred pred.geojson --gt gt.geojson [--task polygon|line]
    earthvec export   --config cfg.yaml --weights w.pth --output model.onnx
    earthvec convert  --input labels.shp --raster ortho.tif --output labels.coco.json
    earthvec serve    --config cfg.yaml --weights w.pth [--port 8000]
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("earthvec")


# ---------------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------------- #
def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def build_datasets_from_config(cfg: Any, model: Any = None):
    """Build ``(train_dataset, val_dataset)`` from the ``data`` / ``encoder`` config sections."""
    from earthvec.core.registry import DATASETS
    from earthvec.datasets import build_dataset
    from earthvec.datasets.base import TiledRasterVectorDataset, VectorPatchDataset
    from earthvec.datasets.line.base import LineVectorDataset

    data = cfg.get("data", {}) or {}
    enc = cfg.get("encoder")
    if enc is None and model is not None:
        enc = getattr(model, "default_encoder", "mask")
    enc = enc.to_dict() if hasattr(enc, "to_dict") else enc
    norm = data.get("normalize", "imagenet")
    norm = norm.to_dict() if hasattr(norm, "to_dict") else norm
    common: Dict[str, Any] = {"target_encoder": enc, "normalize": norm}
    if model is not None and getattr(model, "requires_multiscale_context", False):
        common["multiscale_factors"] = list(model.multiscale_factors)

    def _unwrap_transforms(seq: Any) -> Any:
        return [t.to_dict() if hasattr(t, "to_dict") else t for t in seq] if seq else None

    def _one(section: str, transforms: Any) -> Any:
        dcfg = data.get(section)
        if not dcfg:
            return None
        d = dcfg.to_dict() if hasattr(dcfg, "to_dict") else dict(dcfg)
        ds_cls = DATASETS.get(d["type"]) if isinstance(d.get("type"), str) and d["type"] in DATASETS else None
        if section == "val" and isinstance(ds_cls, type):
            if issubclass(ds_cls, TiledRasterVectorDataset):
                if "mode" not in d and "samples_per_epoch" not in d:
                    d["mode"] = "grid"
            elif issubclass(ds_cls, LineVectorDataset):
                if "crop_mode" not in d and "mode" not in d and "samples_per_epoch" not in d:
                    d["crop_mode"] = "grid"
            elif issubclass(ds_cls, VectorPatchDataset):
                d.setdefault("random_crop", False)
        added_tile_size = False
        if "tile_size" in data and "tile_size" not in d:
            d["tile_size"] = data["tile_size"]
            added_tile_size = True
        kwargs = dict(common)
        if transforms is not None and "transforms" not in d:
            kwargs["transforms"] = transforms
        try:
            return build_dataset(d, **kwargs)
        except TypeError:
            if "multiscale_factors" in kwargs:
                kwargs.pop("multiscale_factors")
                try:
                    return build_dataset(d, **kwargs)
                except TypeError:
                    if not added_tile_size:
                        raise
            elif not added_tile_size:
                raise
            d.pop("tile_size", None)
            return build_dataset(d, **kwargs)

    tr = _unwrap_transforms(data.get("transforms"))
    val_tr = _unwrap_transforms(data.get("val_transforms"))
    return _one("train", tr), _one("val", val_tr)


# ---------------------------------------------------------------------------- #
# sub-commands
# ---------------------------------------------------------------------------- #
def cmd_info(args: argparse.Namespace) -> int:
    import earthvec

    if not args.path:
        import platform

        import torch

        info: Dict[str, Any] = {
            "earthvec": earthvec.__version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_devices": torch.cuda.device_count(),
        }
        for mod in ("rasterio", "geopandas", "shapely", "onnxruntime", "cv2"):
            try:
                m = __import__(mod)
                info[mod] = getattr(m, "__version__", "installed")
            except Exception:
                info[mod] = None
        _print_json(info)
        return 0
    path = args.path
    ext = os.path.splitext(path)[1].lower()
    if ext in (".geojson", ".json", ".shp", ".gpkg"):
        from earthvec.geo import load_vectors

        vc = load_vectors(path)
        kinds: Dict[str, int] = {}
        cats: Dict[int, int] = {}
        for f in vc:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
            cats[f.category_id] = cats.get(f.category_id, 0) + 1
        bounds = None
        if len(vc):
            import shapely

            bounds = list(shapely.total_bounds(vc.geometries))
        _print_json(
            {
                "path": path,
                "features": len(vc),
                "kinds": kinds,
                "categories": cats,
                "crs": vc.meta.crs_string() if vc.meta is not None else None,
                "bounds": bounds,
            }
        )
        return 0
    from earthvec.geo import RasterReader

    with RasterReader(path) as r:
        m = r.meta
        _print_json(
            {
                "path": path,
                "width": m.width,
                "height": m.height,
                "bands": m.count,
                "dtype": m.dtype,
                "crs": m.crs_string(),
                "gsd": m.gsd,
                "nodata": m.nodata,
                "bounds": list(m.bounds),
            }
        )
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    import earthvec.datasets  # noqa: F401
    import earthvec.models  # noqa: F401
    import earthvec.postprocess.stitching  # noqa: F401

    try:
        import earthvec.metrics  # noqa: F401
    except Exception:
        pass
    from earthvec.core import registry as R

    _print_json(
        {
            "models": R.MODELS.keys(),
            "backbones": R.BACKBONES.keys(),
            "datasets": R.DATASETS.keys(),
            "target_encoders": R.ENCODERS.keys(),
            "postprocessors": R.POSTPROCESSORS.keys(),
            "metrics": R.METRICS.keys(),
            "transforms": R.TRANSFORMS.keys(),
        }
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from earthvec.core.config import load_config
    from earthvec.engine.trainer import Trainer
    from earthvec.models import build_model

    cfg = load_config(args.config, args.override)
    model = build_model(cfg.model.to_dict(), checkpoint=args.weights, strict=False)
    train_ds, val_ds = build_datasets_from_config(cfg, model)
    if train_ds is None:
        raise SystemExit("Config needs a data.train section")
    tcfg = dict((cfg.get("train") or {}).to_dict()) if cfg.get("train") else {}
    tcfg.pop("type", None)
    work_dir = args.work_dir or tcfg.pop("work_dir", None) or os.path.join(
        "runs", os.path.splitext(os.path.basename(args.config))[0]
    )
    tcfg.pop("work_dir", None)
    evaluator = None
    eval_cfg = cfg.get("eval")
    if eval_cfg and eval_cfg.get("metrics") and val_ds is not None:
        from earthvec.metrics.evaluator import make_model_evaluator

        evaluator = make_model_evaluator(model.task_type, list(eval_cfg.metrics))
    if os.name == "posix" and tcfg.get("num_workers", 4) > 0:
        import torch.multiprocessing as mp

        # Ragged targets share many tensor storages across train and validation workers.
        # Avoid holding a file descriptor open for every shared storage.
        try:
            mp.set_sharing_strategy("file_system")
        except (RuntimeError, AssertionError) as exc:
            logger.warning("Cannot enable file_system tensor sharing, keeping the current strategy: %s", exc)
    trainer = Trainer(
        model,
        train_ds,
        val_ds,
        work_dir=work_dir,
        device=args.device,
        resume=args.resume,
        evaluator=evaluator,
        config=cfg.to_dict(),
        **tcfg,
    )
    record = trainer.fit()
    if trainer.is_main:
        _print_json({"work_dir": work_dir, "best": trainer.best, "last": record})
    return 0


def _expand_inputs(inp: str) -> List[str]:
    if os.path.isdir(inp):
        files: List[str] = []
        for e in ("*.tif", "*.tiff", "*.TIF", "*.png", "*.jpg", "*.jpeg", "*.vrt"):
            files.extend(glob.glob(os.path.join(inp, e)))
        return sorted(set(files))
    if any(c in inp for c in "*?["):
        return sorted(glob.glob(inp))
    return [inp]


def cmd_predict(args: argparse.Namespace) -> int:
    from earthvec.deploy.server import build_pipeline_from_config

    overrides = list(args.override or [])
    if args.tile_size:
        overrides.append(f"infer.tile_size={args.tile_size}")
    if args.overlap is not None:
        overrides.append(f"infer.overlap={args.overlap}")
    if args.batch_size:
        overrides.append(f"infer.batch_size={args.batch_size}")
    pipe = build_pipeline_from_config(args.config, args.weights, args.onnx, args.device, overrides)
    pipe.progress = not args.quiet
    if args.min_score:
        pipe.min_score = args.min_score
    inputs = _expand_inputs(args.input)
    if not inputs:
        raise SystemExit(f"No input rasters found: {args.input}")
    multi = len(inputs) > 1 or os.path.isdir(args.input)
    results = []
    for src in inputs:
        if multi:
            os.makedirs(args.output, exist_ok=True)
            out = os.path.join(args.output, os.path.splitext(os.path.basename(src))[0] + "." + args.format)
        else:
            out = args.output
        vc = pipe.predict_raster(src, output=out)
        results.append({"input": src, "output": out, "features": len(vc)})
        logger.info("%s -> %s (%d features)", src, out, len(vc))
    _print_json(results)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from earthvec.metrics.evaluator import evaluate_files

    metrics = [m.strip() for m in args.metrics.split(",")] if args.metrics else None
    res = evaluate_files(args.pred, args.gt, task=args.task, metrics=metrics, raster=args.raster)
    _print_json(res)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from earthvec.core.config import load_config
    from earthvec.deploy.export_onnx import export_onnx
    from earthvec.models import build_model

    cfg = load_config(args.config, args.override)
    model = build_model(cfg.model.to_dict(), checkpoint=args.weights)
    tile = args.tile_size or int(cfg.get_path("infer.tile_size", 512))
    if args.format != "onnx":
        raise SystemExit("Only --format onnx is supported")
    meta = export_onnx(
        model,
        args.output,
        tile_size=tile,
        opset=args.opset,
        dynamic_size=args.dynamic_size,
        verify=not args.no_verify,
    )
    _print_json(meta)
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from earthvec.core.structures import GeoMeta, VectorCollection
    from earthvec.geo import RasterReader, load_vectors

    in_ext = os.path.splitext(args.input)[1].lower()
    meta: Optional[GeoMeta] = None
    if args.raster:
        with RasterReader(args.raster) as r:
            meta = r.meta
    if in_ext in (".tif", ".tiff", ".png", ".jpg"):
        # label mask -> vectors
        from earthvec.datasets.base import mask_to_vectors

        with RasterReader(args.input, [1]) as r:
            mask = r.read()[..., 0]
            meta = meta or r.meta
        vc = mask_to_vectors(mask, meta, args.min_area)
        if args.simplify > 0:
            from earthvec.postprocess.polygonize import simplify_polygon

            for f in vc:
                f.geometry = simplify_polygon(f.geometry, args.simplify)
    else:
        vc = load_vectors(args.input, meta=meta, category_field=args.category_field)
    out_low = args.output.lower()
    if out_low.endswith(".coco.json") and vc.coord_space == "geo":
        if meta is None:
            raise SystemExit("--raster is required to convert geo vectors into COCO pixel coordinates")
        vc = VectorCollection(vc.features, meta, "geo").to_pixel(meta)
    if out_low.endswith((".tif", ".tiff", ".png")):
        if meta is None:
            raise SystemExit("--raster is required to rasterize vectors")
        from earthvec.geo import write_raster
        from earthvec.postprocess.polygonize import rasterize_polygons

        px = VectorCollection(vc.features, meta, vc.coord_space).to_pixel(meta) if vc.coord_space == "geo" else vc
        mask = rasterize_polygons(px.polygons().geometries, meta.height, meta.width)
        write_raster(args.output, mask * (255 if out_low.endswith(".png") else 1), meta)
        _print_json({"output": args.output, "pixels": int(mask.sum())})
        return 0
    if meta is not None and vc.meta is None:
        vc.meta = meta
    path = vc.save(args.output)
    _print_json({"output": path, "features": len(vc)})
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from earthvec.deploy.server import build_pipeline_from_config, create_app

    pipe = build_pipeline_from_config(args.config, args.weights, args.onnx, args.device, args.override)
    uvicorn.run(create_app(pipe), host=args.host, port=args.port)
    return 0


# ---------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="earthvec", description="EarthVec: remote sensing image vectorization toolkit")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("info", help="environment, raster or vector summary")
    s.add_argument("path", nargs="?")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("list", help="list registered components")
    s.set_defaults(func=cmd_list)

    def model_args(sp: argparse.ArgumentParser, weights_required: bool = False) -> None:
        sp.add_argument("--config", "-c", required=True)
        sp.add_argument("--weights", "-w", required=weights_required)
        sp.add_argument("--override", "-o", nargs="*", default=[], help="dot-key overrides, e.g. train.lr=1e-4")
        sp.add_argument("--device", default="auto")

    s = sub.add_parser("train", help="train a model from a YAML config")
    model_args(s)
    s.add_argument("--work-dir")
    s.add_argument("--resume")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("predict", help="vectorize rasters with sliding-window inference")
    model_args(s)
    s.add_argument("--onnx", help="run the network with ONNXRuntime")
    s.add_argument("--input", "-i", required=True, help="raster file, directory or glob")
    s.add_argument("--output", required=True, help="output file (or directory for many inputs)")
    s.add_argument("--format", default="gpkg", choices=["gpkg", "geojson", "shp", "coco.json"])
    s.add_argument("--tile-size", type=int)
    s.add_argument("--overlap", type=int)
    s.add_argument("--batch-size", type=int)
    s.add_argument("--min-score", type=float, default=0.0)
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("eval", help="evaluate predicted vectors against ground truth")
    s.add_argument("--pred", required=True)
    s.add_argument("--gt", required=True)
    s.add_argument("--task", default="polygon", choices=["polygon", "line"])
    s.add_argument("--metrics", help="comma separated metric names")
    s.add_argument("--raster", help="raster defining the pixel grid (for geo-referenced vectors)")
    s.add_argument("--output", help="write results JSON here")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("export", help="export a model to ONNX")
    model_args(s)
    s.add_argument("--output", required=True)
    s.add_argument("--format", default="onnx")
    s.add_argument("--tile-size", type=int)
    s.add_argument("--opset", type=int, default=17)
    s.add_argument("--dynamic-size", action="store_true")
    s.add_argument("--no-verify", action="store_true")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("convert", help="convert between vector formats / masks / COCO")
    s.add_argument("--input", "-i", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--raster", help="reference raster (pixel grid + CRS)")
    s.add_argument("--category-field")
    s.add_argument("--min-area", type=float, default=4.0)
    s.add_argument("--simplify", type=float, default=0.0)
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("serve", help="start the FastAPI vectorization service")
    model_args(s)
    s.add_argument("--onnx")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
