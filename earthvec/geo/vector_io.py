"""Read / write vector data: GeoJSON, ESRI Shapefile, GeoPackage and COCO JSON."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from earthvec.core.structures import GEO, PIXEL, GeoMeta, VectorCollection

_DRIVERS = {
    ".geojson": "GeoJSON",
    ".json": "GeoJSON",
    ".shp": "ESRI Shapefile",
    ".gpkg": "GPKG",
}


def _infer_format(path: str, fmt: Optional[str]) -> str:
    if fmt:
        return fmt.lower()
    low = path.lower()
    if low.endswith(".coco.json"):
        return "coco"
    ext = os.path.splitext(low)[1]
    if ext not in _DRIVERS:
        raise ValueError(f"Unsupported vector format: {path!r} (use .geojson/.json/.shp/.gpkg/.coco.json)")
    return {"GeoJSON": "geojson", "ESRI Shapefile": "shp", "GPKG": "gpkg"}[_DRIVERS[ext]]


def save_vectors(
    vectors: VectorCollection,
    path: str,
    fmt: Optional[str] = None,
    to_geo: bool = True,
    layer: Optional[str] = None,
    image_info: Optional[dict] = None,
) -> str:
    """Save a :class:`VectorCollection`.

    Pixel-space collections that carry a georeferenced :class:`GeoMeta` are converted to geo
    space first when ``to_geo`` is True (except for COCO, which is always pixel based).
    """
    fmt = _infer_format(path, fmt)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    if fmt == "coco":
        vc = vectors.to_pixel() if vectors.coord_space == GEO else vectors
        info = dict(image_info or {})
        meta = vc.meta
        img = {
            "id": info.get("id", 0),
            "file_name": info.get("file_name", os.path.basename(meta.path) if meta and meta.path else ""),
            "height": info.get("height", meta.height if meta else 0),
            "width": info.get("width", meta.width if meta else 0),
        }
        anns = vc.to_coco_annotations(image_id=img["id"])
        cats = sorted({a["category_id"] for a in anns}) or [1]
        data = {
            "images": [img],
            "annotations": anns,
            "categories": [{"id": c, "name": str(c)} for c in cats],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    vc = vectors
    if to_geo and vc.coord_space == PIXEL and vc.meta is not None and vc.meta.transform is not None:
        vc = vc.to_geo()

    if fmt == "geojson":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(vc.to_geojson_dict(), f)
        return path

    try:
        gdf = vc.to_geodataframe()
    except ImportError as e:  # pragma: no cover
        raise ImportError("geopandas is required for Shapefile/GeoPackage output (pip install earthvec[geo])") from e
    # Graphs are stored as MultiLineStrings; drop non-scalar columns for DBF compatibility.
    driver = {"shp": "ESRI Shapefile", "gpkg": "GPKG"}[fmt]
    if driver == "ESRI Shapefile":
        gdf = gdf.rename(columns={"category_id": "cat_id"})
        # Shapefiles cannot mix geometry types: split polygon / line layers when needed.
        types = set(gdf.geom_type)
        poly_types = {"Polygon", "MultiPolygon"}
        if types and not (types <= poly_types or types.isdisjoint(poly_types)):
            base, ext = os.path.splitext(path)
            gdf[gdf.geom_type.isin(poly_types)].to_file(base + "_polygons" + ext, driver=driver)
            gdf[~gdf.geom_type.isin(poly_types)].to_file(base + "_lines" + ext, driver=driver)
            return base + "_polygons" + ext
    kwargs: Dict[str, Any] = {"driver": driver}
    if layer and driver == "GPKG":
        kwargs["layer"] = layer
    if len(gdf) == 0:
        # Fiona needs a geometry type to create an empty layer.
        category_column = "cat_id" if fmt == "shp" else "category_id"
        kwargs["engine"] = "fiona"
        kwargs["schema"] = {"geometry": "Polygon", "properties": {category_column: "int", "score": "float", "kind": "str"}}
        gdf = gdf.set_geometry(gdf.geometry)
    gdf.to_file(path, **kwargs)
    return path


def load_vectors(
    path: str,
    meta: Optional[GeoMeta] = None,
    to_pixel: bool = False,
    category_field: Optional[str] = None,
    layer: Optional[str] = None,
) -> VectorCollection:
    """Load vectors from GeoJSON / Shapefile / GeoPackage / COCO JSON.

    For COCO files containing several images, only the first image is returned; use
    :func:`load_coco` for the full mapping.
    """
    fmt = _infer_format(path, None)
    if fmt == "geojson":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "annotations" in data and "images" in data:
            fmt = "coco"
        else:
            if _has_geopandas() and data.get("crs") is not None:
                return _load_with_geopandas(path, meta, to_pixel, category_field, layer)
            vc = VectorCollection.from_geojson_dict(data, meta=meta, coord_space=GEO, category_field=category_field)
            if meta is not None and meta.crs is None and meta.transform is None:
                vc.coord_space = PIXEL
            return vc.to_pixel(meta) if to_pixel and vc.coord_space == GEO else vc
    if fmt == "coco":
        per_image, images = load_coco(path)
        if not per_image:
            return VectorCollection([], meta, PIXEL)
        first = images[0]["id"] if images else next(iter(per_image))
        vc = per_image.get(first, VectorCollection([], meta, PIXEL))
        if meta is not None:
            vc.meta = meta
        return vc
    return _load_with_geopandas(path, meta, to_pixel, category_field, layer)


def _has_geopandas() -> bool:
    try:
        import geopandas  # noqa: F401

        return True
    except Exception:
        return False


def _load_with_geopandas(path, meta, to_pixel, category_field, layer) -> VectorCollection:
    import geopandas as gpd

    gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    if category_field is None and "cat_id" in gdf.columns and "category_id" not in gdf.columns:
        category_field = "cat_id"
    if meta is not None and meta.crs is not None and gdf.crs is not None:
        try:
            from pyproj import CRS

            if CRS.from_user_input(gdf.crs) != CRS.from_user_input(meta.crs):
                gdf = gdf.to_crs(meta.crs)
        except Exception:
            pass
    vc = VectorCollection.from_geodataframe(gdf, meta=meta, category_field=category_field)
    if meta is None and gdf.crs is not None:
        vc.meta = GeoMeta(height=0, width=0, crs=gdf.crs)
    return vc.to_pixel(meta) if to_pixel and meta is not None else vc


def load_coco(path: str) -> Tuple[Dict[int, VectorCollection], List[dict]]:
    """Load a COCO JSON file into ``{image_id: VectorCollection}`` plus the image records."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    images = data.get("images", [])
    by_img: Dict[int, List[dict]] = {}
    for a in data.get("annotations", []):
        by_img.setdefault(a["image_id"], []).append(a)
    out: Dict[int, VectorCollection] = {}
    for img in images:
        meta = GeoMeta(height=int(img.get("height", 0)), width=int(img.get("width", 0)), path=img.get("file_name"))
        out[img["id"]] = VectorCollection.from_coco_annotations(by_img.get(img["id"], []), meta)
    for img_id, anns in by_img.items():
        if img_id not in out:
            out[img_id] = VectorCollection.from_coco_annotations(anns)
    return out, images


def save_coco(
    collections: Dict[int, VectorCollection], images: List[dict], path: str, categories: Optional[List[dict]] = None
) -> str:
    """Save many per-image collections into one COCO file."""
    anns: List[dict] = []
    next_id = 1
    for img in images:
        vc = collections.get(img["id"])
        if vc is None:
            continue
        a = vc.to_coco_annotations(image_id=img["id"], start_id=next_id)
        next_id += len(a)
        anns.extend(a)
    cats = categories or [{"id": c, "name": str(c)} for c in sorted({a["category_id"] for a in anns} or {1})]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": anns, "categories": cats}, f)
    return path


__all__ = ["save_vectors", "load_vectors", "load_coco", "save_coco"]
