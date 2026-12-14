"""Check labeled splits and checkpoint files without loading model weights.

Example: python tools/reproduce/check_readiness.py --data-root data --weights-root models
Use PAPER/DATASET/best_model.pth, PAPER/DATASET.ckpt or the original HoliTracer
and PolyWorld release layouts. Strict tensor validation happens in eval_paper.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from earthvec.datasets import build_dataset
from earthvec.datasets.base import list_images, match_label
from earthvec.datasets.line.base import LineVectorDataset
from tools.reproduce.paper_registry import DATASETS, HOLI, PAPERS, resolve_root


@dataclass
class Scene:
    path: str
    image_id: int
    mask: str | None = None
    annotations: list | None = None


def _manifest(root, split):
    data = json.loads((root / "data_split.json").read_text())
    for key in ("val", "valid", "validation") if split == "val" else (split,):
        if data.get(key):
            return data[key]
    raise ValueError(f"No {split} entries in {root}/data_split.json")


def _roads(root, name, split):
    """Keep raw train-only archives out of evaluation. No random resplit."""
    if (root / split).is_dir():
        ds = build_dataset(dict(type=name, root=str(root), split=split, tile_size=None))
    elif name == "spacenet3_roads" and (root / "RGB_1.0_meter").is_dir():
        base = root / "RGB_1.0_meter"
        pairs = []
        for key in _manifest(root, split):
            rgb, graph = base / f"{key}__rgb.png", base / f"{key}__gt_graph.p"
            if not (rgb.is_file() and graph.is_file()):
                raise FileNotFoundError(f"Incomplete 1 m SpaceNet chip {key}")
            pairs.append((str(rgb), str(graph)))
        ds = LineVectorDataset(items=pairs, swap_pickle_xy=True, cache_labels=False)
    elif name == "cityscale":
        ids = _manifest(root, split)
        ds = build_dataset(dict(type=name, root=str(root), split=split, tile_size=None))
        if {ds._region_id(p) for p in ds.image_paths} != set(map(str, ids)):
            raise ValueError("CityScale images disagree with the split manifest")
    else:
        raise FileNotFoundError(f"Missing labeled {split} split under {root}")
    ds.cache_labels = False
    for i, path in enumerate(ds.image_paths):
        if ds._raw_label(i) is None:
            raise FileNotFoundError(f"No graph for {path}")
    return ds


def scenes(root, name, split, limit=None, *, small=False):
    """Use the same scene list for preflight and evaluation, preserving COCO IDs."""
    base = root / split
    if name == "cityscale" or name.startswith("spacenet"):
        ds = _roads(root, name, split)
        return [Scene(p, i + 1) for i, p in enumerate(ds.image_paths[:limit])], ds
    if name == "inria":
        if split != "val":
            raise ValueError("Inria test has no public ground truth. Use val.")
        ds = build_dataset(dict(type=name, root=str(root), split=split))
        result = [Scene(p, i + 1, ds._labels(i)) for i, p in enumerate(ds.image_paths[:limit])]
    else:
        crowd = name == "crowdai"
        crowd_file = "annotation-small.json" if small else "annotation.json"
        ann = base / (crowd_file if crowd else "coco_label_with_inter.json")
        folder = base / ("images" if crowd else "img")
        result = []
        if crowd or ann.is_file():
            data = json.loads(ann.read_text())
            records = data["images"][:limit]
            ids = {r["id"] for r in records}
            if len(ids) != len(records):
                raise ValueError(f"Duplicate image IDs in {ann}")
            by_id = defaultdict(list)
            for item in data["annotations"]:
                if item["image_id"] in ids:
                    by_id[item["image_id"]].append(item)
            for rec in records:
                path = folder / rec["file_name"]
                if not path.is_file():
                    path = folder / Path(rec["file_name"]).name
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                result.append(Scene(str(path), rec["id"], annotations=by_id[rec["id"]]))
        else:
            result = [Scene(p, i + 1) for i, p in enumerate(list_images(str(folder))[:limit])]
        if not crowd:
            for scene in result:
                scene.mask = match_label(scene.path, str(base / "mask"), (".png", ".tif", ".tiff", ".TIF", ".PNG"))
                if not scene.mask:
                    raise FileNotFoundError(f"Missing pixel mask for {scene.path}")
    if not result:
        raise ValueError(f"No images for {name}/{split}")
    return result, None


def checkpoint_files(root, paper, dataset):
    """Resolve complete pairs/bundles. Never count a generic pretrained backbone."""

    def valid(p):
        return p.is_file() and p.stat().st_size > 0

    if paper == "holitracer":
        for base in (root / HOLI[dataset], root / dataset, root / paper / dataset, root / paper / HOLI[dataset]):
            pair = [base / stage / "best_model.pth" for stage in ("seg", "vector")]
            if all(map(valid, pair)):
                return pair
    if paper == "polyworld":
        for base in (root / paper, root / "PolyWorldPretrainedNetwork", root):
            directory = base / "trained_weights" if (base / "trained_weights").is_dir() else base
            if all(valid(directory / k) for k in ("polyworld_backbone", "polyworld_seg_head", "polyworld_matching")):
                return [directory]
    names = [dataset]
    if dataset == "spacenet3_roads":
        names.append("spacenet")
    for name in names:
        for stem in (
            root / paper / name / "best_model",
            root / paper / name / "best",
            root / paper / name,
            root / f"{paper}_{name}",
        ):
            for suffix in (".pth", ".pt", ".ckpt"):
                if valid(stem.with_suffix(suffix)):
                    return [stem.with_suffix(suffix)]
    if paper == "ffl" and dataset in ("crowdai", "inria"):
        # The Inria UNet16 field-only release cannot predict building masks.
        path = root / paper / f"ffl_{dataset}_uresnet101.tar"
        if valid(path):
            return [path]
    if paper == "sam_road" and dataset in ("cityscale", "spacenet3_roads"):
        name = "cityscale_vitb_512_e10.ckpt" if dataset == "cityscale" else "spacenet_vitb_256_e10.ckpt"
        path = root / paper / name
        if valid(path):
            return [path]
    if paper == "hisup":
        filename = "crowdai_hrnet48_e100.pth" if dataset == "crowdai" else "inria_hrnet48_e5.pth"
        for p in (root / filename, root / paper / filename):
            if valid(p):
                return [p]
    return []


def inspect(data_root, weights_root, *, small=False):
    inventory = {}
    for key, spec in DATASETS.items():
        root = resolve_root(data_root, key)
        try:
            count = len(scenes(root, key, spec.split, small=small)[0])
            error = None
        except (OSError, ValueError, KeyError) as exc:
            count, error = 0, str(exc)
        inventory[key] = (root, count, error)
    rows = []
    for paper, meta in PAPERS.items():
        for name, bench in meta.benchmarks.items():
            root, count, error = inventory[name]
            files = checkpoint_files(weights_root, paper, name)
            if not count:
                status = "missing_dataset"
            elif files:
                status = "ready_eval"
            elif meta.weights and name != "spacenet5_roads":
                status = "missing_checkpoint"
            else:
                status = "needs_training"
            rows.append(
                dict(
                    paper=paper,
                    dataset=name,
                    split="val-small" if small and name == "crowdai" else DATASETS[name].split,
                    config=bench.config,
                    data_root=str(root),
                    images=count,
                    checkpoints=list(map(str, files)),
                    status=status,
                    error=error,
                )
            )
    return rows


def markdown(rows):
    lines = ["| Paper | Dataset | Split | Images | Checkpoints | Status |", "|---|---|---|---:|---|---|"]
    for r in rows:
        paths = "<br>".join(r["checkpoints"]) or "—"
        lines.append(f"| {r['paper']} | {r['dataset']} | {r['split']} | {r['images']} | {paths} | {r['status']} |")
    return "\n".join(lines)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.getenv("EARTHVEC_DATA_ROOT", "data"))
    parser.add_argument(
        "--weights-root", "--checkpoint-root", type=Path, default=os.getenv("EARTHVEC_WEIGHTS_ROOT", "models")
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--small", action="store_true", help="Check CrowdAI annotation-small.json")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)
    rows = inspect(args.data_root, args.weights_root, small=args.small)
    table = markdown(rows)
    payload = json.dumps(rows, indent=2, ensure_ascii=False)
    if args.output_json:
        write(args.output_json, payload)
    if args.output_md:
        write(args.output_md, table)
    print(payload if args.format == "json" else table)


if __name__ == "__main__":
    main()
