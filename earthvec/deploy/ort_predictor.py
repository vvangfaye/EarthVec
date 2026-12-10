"""ONNXRuntime-backed predictor that plugs into :class:`~earthvec.engine.GeoInferencePipeline`."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from earthvec.core.structures import VectorCollection


def _postprocessor_device(postprocessor: Any) -> torch.device:
    if isinstance(postprocessor, torch.nn.Module):
        for p in postprocessor.parameters():
            return p.device
        for b in postprocessor.buffers():
            return b.device
    return torch.device("cpu")


class ORTPredictor:
    """Run ``forward_raw`` with ONNXRuntime and decode with the Python post-processor.

    Parameters
    ----------
    onnx_path:
        Model exported with :func:`earthvec.deploy.export_onnx`.
    postprocessor:
        Object with a ``postprocess(outputs, batch)`` method — typically the (CPU) PyTorch model
        itself, built from the same config. Learned decoding heads (e.g. PolyWorld GNN or
        SAM-Road TopoNet) require the same trained checkpoint as the exported network.
    providers:
        ONNXRuntime execution providers (default: CUDA if available, then CPU).
    """

    def __init__(self, onnx_path: str, postprocessor: Any, providers: Optional[Sequence[str]] = None) -> None:
        import onnxruntime as ort

        if providers is None:
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(onnx_path, providers=list(providers))
        meta_path = onnx_path + ".json"
        self.meta: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        self.output_names = self.meta.get("output_names") or [o.name for o in self.session.get_outputs()]
        self.input_name = self.session.get_inputs()[0].name
        self.postprocessor = postprocessor
        if isinstance(postprocessor, torch.nn.Module):
            postprocessor.eval()
        self.task_type = self.meta.get("task_type", getattr(postprocessor, "task_type", "polygon"))
        self.requires_multiscale_context = self.meta.get(
            "requires_multiscale_context", getattr(postprocessor, "requires_multiscale_context", False)
        )
        self.multiscale_factors = tuple(self.meta.get("multiscale_factors", getattr(postprocessor, "multiscale_factors", (1,))))

    def forward_raw(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        arr = image.detach().cpu().numpy().astype(np.float32)
        outs = self.session.run(self.output_names, {self.input_name: arr})
        return {n: torch.from_numpy(o) for n, o in zip(self.output_names, outs)}

    def postprocess(self, outputs: Dict[str, torch.Tensor], batch: Optional[Dict[str, Any]] = None) -> List[VectorCollection]:
        target_device = _postprocessor_device(self.postprocessor)
        outputs = {
            k: (v.to(target_device) if isinstance(v, torch.Tensor) and v.device != target_device else v)
            for k, v in outputs.items()
        }
        if batch is not None and isinstance(batch.get("image"), torch.Tensor) and batch["image"].device != target_device:
            batch = dict(batch, image=batch["image"].to(target_device))
        with torch.no_grad():
            return self.postprocessor.postprocess(outputs, batch)

    def predict(self, image: torch.Tensor, metas=None) -> List[VectorCollection]:
        batch: Dict[str, Any] = {"image": image}
        if metas is not None:
            batch["meta"] = metas
        return self.postprocess(self.forward_raw(image), batch)

    # make it usable where a torch module is expected by the pipeline
    def to(self, *args: Any, **kwargs: Any) -> "ORTPredictor":
        if isinstance(self.postprocessor, torch.nn.Module):
            self.postprocessor.to(*args, **kwargs)
        return self

    def eval(self) -> "ORTPredictor":
        if isinstance(self.postprocessor, torch.nn.Module):
            self.postprocessor.eval()
        return self


__all__ = ["ORTPredictor"]
