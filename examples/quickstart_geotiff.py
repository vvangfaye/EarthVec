"""Quickstart: vectorize a georeferenced GeoTIFF into GeoPackage / Shapefile / GeoJSON.

Usage:
    python examples/quickstart_geotiff.py --model hisup --backbone hrnet48 \
        --weights hisup_crowdai.pth --input city.tif --output buildings.gpkg
"""

from __future__ import annotations

import argparse

import earthvec as ev
from earthvec.geo import load_raster
from earthvec.viz import draw_vectors, save_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorize a GeoTIFF with EarthVec")
    parser.add_argument(
        "--model",
        default="hisup",
        help=(
            "Registered model name (hisup, ffl, holitracer, polyworld, polybuilding, "
            "seg_polygon, sat2graph, sam_road, centerline_vec, graph_vec)"
        ),
    )
    parser.add_argument("--backbone", default="hrnet48", help="Backbone name")
    parser.add_argument("--weights", default=None, help="Checkpoint path")
    parser.add_argument("--input", required=True, help="Input raster (GeoTIFF / PNG)")
    parser.add_argument("--output", required=True, help="Output vector file (.gpkg / .shp / .geojson / .coco.json)")
    parser.add_argument("--vis", default=None, help="Optional PNG path to save an overlay visualization")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model = ev.build_model(args.model, backbone=args.backbone, checkpoint=args.weights)
    pipeline = ev.GeoInferencePipeline(
        model,
        tile_size=args.tile_size,
        overlap=args.overlap,
        stitch_mode="union",
        device=args.device,
        progress=True,
    )
    vectors = pipeline.predict_raster(args.input, output=args.output)
    print(f"Extracted {len(vectors)} features -> {args.output} (coord_space={vectors.coord_space})")

    if args.vis:
        image, meta = load_raster(args.input)
        overlay = draw_vectors(image, vectors, meta=meta)
        save_overlay(args.vis, overlay)
        print(f"Saved overlay -> {args.vis}")


if __name__ == "__main__":
    main()
