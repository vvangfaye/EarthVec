"""Optional FastAPI micro-service: upload a (Geo)TIFF, receive GeoJSON / GeoPackage vectors.

Run::

    EARTHVEC_CONFIG=configs/polygon/hisup_crowdai.yaml EARTHVEC_WEIGHTS=hisup.pth \
        uvicorn earthvec.deploy.server:app --host 0.0.0.0 --port 8000

or ``earthvec serve --config ... --weights ...``. Set ``EARTHVEC_ONNX=model.onnx`` to run the
network with ONNXRuntime.
"""

import os
import shutil
import tempfile
from typing import Any, Dict, Optional

from earthvec.core.config import load_config


def build_pipeline_from_config(
    config: Any,
    weights: Optional[str] = None,
    onnx: Optional[str] = None,
    device: str = "auto",
    overrides: Optional[list] = None,
):
    """Create a :class:`GeoInferencePipeline` from a YAML config (+ weights or ONNX file)."""
    from earthvec.engine.predictor import GeoInferencePipeline
    from earthvec.models import build_model

    cfg = load_config(config, overrides)
    model = build_model(cfg.model.to_dict(), checkpoint=weights)
    if onnx:
        from earthvec.deploy.ort_predictor import ORTPredictor

        model = ORTPredictor(onnx, model)
    infer = cfg.get("infer", {}) or {}
    norm = cfg.get_path("data.normalize", "imagenet")
    return GeoInferencePipeline(
        model,
        tile_size=int(infer.get("tile_size", 512)),
        overlap=int(infer.get("overlap", 128)),
        batch_size=int(infer.get("batch_size", 4)),
        device=device,
        normalize=norm.to_dict() if hasattr(norm, "to_dict") else norm,
        stitch_mode=infer.get("stitch_mode", "union"),
        snap_distance=float(infer.get("snap_distance", 4.0)),
        min_score=float(infer.get("min_score", 0.0)),
    )


def create_app(pipeline: Any = None, config: Optional[str] = None, weights: Optional[str] = None, onnx: Optional[str] = None):
    """Build the FastAPI application (lazily creating the pipeline from env vars)."""
    from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(title="EarthVec vectorization service", version="0.2.0")
    state: Dict[str, Any] = {"pipeline": pipeline}

    def get_pipeline():
        if state["pipeline"] is None:
            cfg = config or os.environ.get("EARTHVEC_CONFIG")
            if not cfg:
                raise HTTPException(500, "No model configured: set EARTHVEC_CONFIG (and EARTHVEC_WEIGHTS / EARTHVEC_ONNX)")
            state["pipeline"] = build_pipeline_from_config(
                cfg, weights or os.environ.get("EARTHVEC_WEIGHTS"), onnx or os.environ.get("EARTHVEC_ONNX")
            )
        return state["pipeline"]

    @app.get("/health")
    def health() -> Dict[str, Any]:
        p = state["pipeline"]
        return {"status": "ok", "model_loaded": p is not None, "task_type": getattr(p, "task_type", None)}

    @app.post("/predict")
    async def predict(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        format: str = Query("geojson", pattern="^(geojson|gpkg|shp)$"),
        min_score: float = Query(0.0, ge=0.0, le=1.0),
    ):
        pipe = get_pipeline()
        suffix = os.path.splitext(file.filename or "upload.tif")[1] or ".tif"
        tmpdir = tempfile.mkdtemp(prefix="earthvec_")
        keep_tmpdir = False
        try:
            src = os.path.join(tmpdir, "input" + suffix)
            with open(src, "wb") as f:
                f.write(await file.read())
            try:
                vectors = pipe.predict_raster(src)
            except Exception as e:  # pragma: no cover - surfaced to client
                raise HTTPException(400, f"Inference failed: {e}") from e
            if min_score > 0:
                vectors = vectors.with_min_score(min_score)
            if format == "geojson":
                return JSONResponse(vectors.to_geojson_dict())
            if format == "shp":
                shp_dir = os.path.join(tmpdir, "shp")
                vectors.save(os.path.join(shp_dir, "result.shp"))
                archive = shutil.make_archive(os.path.join(tmpdir, "result_shp"), "zip", shp_dir)
                background_tasks.add_task(shutil.rmtree, tmpdir, ignore_errors=True)
                keep_tmpdir = True
                return FileResponse(archive, filename="result_shp.zip", media_type="application/zip")
            out = os.path.join(tmpdir, f"result.{format}")
            vectors.save(out)
            background_tasks.add_task(shutil.rmtree, tmpdir, ignore_errors=True)
            keep_tmpdir = True
            return FileResponse(out, filename=os.path.basename(out), media_type="application/geopackage+sqlite3")
        finally:
            if not keep_tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)

    return app


def _lazy_app():
    try:
        return create_app()
    except ImportError:  # fastapi not installed
        return None


app = _lazy_app()

__all__ = ["create_app", "build_pipeline_from_config", "app"]
