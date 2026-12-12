"""Export EarthVec models to ONNX and verify numerical parity with PyTorch.

Only the tensor part (``forward_raw``) is exported; geometric post-processing stays in Python
and is reused by :class:`~earthvec.deploy.ort_predictor.ORTPredictor`.
"""

from __future__ import annotations

import json
import os
from contextvars import ContextVar
from typing import Any, Dict, Sequence

import numpy as np
import torch
from torch import Tensor, nn

# Tracing alone does not distinguish dynamic batches from dynamic spatial axes.
DYNAMIC_SPATIAL_EXPORT = ContextVar("dynamic_spatial_export", default=False)


class _RawWrapper(nn.Module):
    """Expose ``forward_raw`` as a tuple-returning ``forward`` for the exporter."""

    def __init__(self, model: nn.Module, names: Sequence[str]) -> None:
        super().__init__()
        self.model = model
        self.names = list(names)

    def forward(self, image: Tensor):
        out = self.model.forward_raw(image)
        return tuple(out[k] for k in self.names)


def export_onnx(
    model: nn.Module,
    path: str,
    tile_size: int = 512,
    batch_size: int = 1,
    opset: int = 17,
    dynamic_batch: bool = True,
    dynamic_size: bool = False,
    verify: bool = True,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> Dict[str, Any]:
    """Export ``model.forward_raw`` to ONNX.

    A JSON sidecar (``<path>.json``) stores the input layout and output names so that
    :class:`ORTPredictor` can rebuild the output dict. Returns that metadata (plus the max
    absolute error when ``verify`` is True).
    """
    model = model.cpu().eval()
    shape = tuple(model.example_input_shape(batch_size, tile_size))
    dummy = torch.randn(*shape)
    with torch.no_grad():
        ref = model.forward_raw(dummy)
    names = [k for k, v in ref.items() if isinstance(v, Tensor)]
    wrapper = _RawWrapper(model, names).eval()

    dyn: Dict[str, Dict[int, str]] = {}
    if dynamic_batch or dynamic_size:
        axes: Dict[int, str] = {}
        if dynamic_batch:
            axes[0] = "batch"
        if dynamic_size:
            axes[len(shape) - 2] = "height"
            axes[len(shape) - 1] = "width"
        dyn["image"] = axes
        for n in names:
            dyn[n] = {0: "batch"} if dynamic_batch else {}
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    export_kwargs: Dict[str, Any] = dict(
        input_names=["image"],
        output_names=names,
        opset_version=opset,
        dynamic_axes=dyn or None,
        do_constant_folding=True,
    )
    token = DYNAMIC_SPATIAL_EXPORT.set(dynamic_size)
    try:
        torch.onnx.export(wrapper, (dummy,), path, dynamo=False, **export_kwargs)
    except TypeError:  # older torch without the `dynamo` flag
        torch.onnx.export(wrapper, (dummy,), path, **export_kwargs)
    finally:
        DYNAMIC_SPATIAL_EXPORT.reset(token)

    meta: Dict[str, Any] = {
        "input_shape": list(shape),
        "input_name": "image",
        "output_names": names,
        "tile_size": tile_size,
        "task_type": getattr(model, "task_type", "polygon"),
        "requires_multiscale_context": bool(getattr(model, "requires_multiscale_context", False)),
        "multiscale_factors": list(getattr(model, "multiscale_factors", (1,))),
        "model_class": type(model).__name__,
        "opset": opset,
    }
    if verify:
        meta["max_abs_error"] = verify_onnx(path, model, dummy, names, atol=atol, rtol=rtol)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def verify_onnx(
    path: str, model: nn.Module, dummy: Tensor, names: Sequence[str], atol: float = 1e-3, rtol: float = 1e-3
) -> float:
    """Run ONNXRuntime on ``dummy`` and compare against PyTorch; raise on mismatch."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outs = sess.run(list(names), {"image": dummy.numpy()})
    with torch.no_grad():
        ref = model.forward_raw(dummy)
    worst = 0.0
    for n, o in zip(names, outs):
        r = ref[n].numpy()
        err = float(np.max(np.abs(r - o))) if r.size else 0.0
        worst = max(worst, err)
        if not np.allclose(r, o, atol=atol, rtol=rtol):
            raise AssertionError(f"ONNX output '{n}' differs from PyTorch (max abs err {err:.3e})")
    return worst


__all__ = ["export_onnx", "verify_onnx"]
