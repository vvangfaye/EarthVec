"""ONNXRuntime-backed predictor that plugs into :class:`~earthvec.engine.GeoInferencePipeline`."""

from __future__ import annotations

import json
import os
import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from earthvec.core.structures import VectorCollection

_CUDA_EP = "CUDAExecutionProvider"
Provider = Union[str, Tuple[str, Mapping[str, Any]]]


def _postprocessor_device(postprocessor: Any) -> torch.device:
    if isinstance(postprocessor, torch.nn.Module):
        for p in postprocessor.parameters():
            return p.device
        for b in postprocessor.buffers():
            return b.device
    return torch.device("cpu")


def _cuda_output_view(value: Any, device: torch.device) -> torch.Tensor:
    """Borrow a synchronized OrtValue while its binding and owner are alive."""
    native = getattr(value, "_ortvalue", value)
    owner = value if hasattr(value, "__dlpack__") else native
    if hasattr(owner, "to_dlpack") or hasattr(owner, "__dlpack__"):
        tensor = torch.from_dlpack(owner.to_dlpack() if hasattr(owner, "to_dlpack") else owner)
        # Some ORT releases encode ONNX bool as uint8 in DLPack.
        if value.data_type() == "tensor(bool)" and tensor.dtype == torch.uint8:
            return tensor.view(torch.bool)
        return tensor

    # Builds without DLPack can still expose contiguous device storage.
    typename = value.data_type().removeprefix("tensor(").removesuffix(")")
    storage = {"float": "float32", "double": "float64", "bfloat16": "int16"}.get(typename, typename)
    interface = dict(version=3, shape=tuple(value.shape()), typestr=np.dtype(storage).str,
                     data=(value.data_ptr(), False))
    tensor = torch.as_tensor(SimpleNamespace(__cuda_array_interface__=interface), device=device)
    return tensor.view(torch.bfloat16) if typename == "bfloat16" else tensor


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
    provider_options:
        One option dictionary per provider, in priority order. These override
        inline (name, options) entries. Explicit CUDA shortcuts take precedence.
    use_iobinding:
        Bind contiguous float32 inputs on the active CUDA provider's device.
        Decode on CPU with one host transfer, or on CUDA with torch-owned
        buffers when output dimensions are known from the current input.
    """

    def __init__(
        self, onnx_path: str, postprocessor: Any, providers: Optional[Sequence[Provider]] = None,
        *, provider_options: Optional[Sequence[Mapping[str, Any]]] = None,
        cudnn_conv_algo_search: Optional[str] = None, use_tf32: Optional[bool] = None,
        use_iobinding: bool = False,
    ) -> None:
        import onnxruntime as ort

        if providers is None:
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if provider_options is not None and len(provider_options) != len(providers):
            raise ValueError("provider_options must have one entry per provider")
        configured = []
        for i, provider in enumerate(providers):
            name, inline = (provider, {}) if isinstance(provider, str) else provider
            options = dict(inline)
            if provider_options is not None:
                options.update(provider_options[i])
            if name == _CUDA_EP:
                if cudnn_conv_algo_search is not None:
                    options["cudnn_conv_algo_search"] = cudnn_conv_algo_search
                if use_tf32 is not None:
                    options["use_tf32"] = str(int(use_tf32))
                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls()
                    except Exception as exc:
                        warnings.warn(f"ORT DLL preload failed: {exc}", RuntimeWarning, stacklevel=2)
            configured.append((name, options) if options else name)
        self.session = ort.InferenceSession(onnx_path, providers=configured)
        self._binding_device = None
        if use_iobinding and _CUDA_EP in self.session.get_providers() and torch.cuda.is_available():
            options = self.session.get_provider_options()[_CUDA_EP]
            self._binding_device = torch.device("cuda", int(options.get("device_id", 0)))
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
        if self._binding_device is not None:
            return self._run_bound(image, self._binding_device)
        arr = image.detach().cpu().numpy().astype(np.float32, copy=False)
        outs = self.session.run(self.output_names, {self.input_name: arr})
        return {n: torch.from_numpy(o) for n, o in zip(self.output_names, outs)}

    def _output_shapes(self, input_shape: torch.Size) -> Dict[str, Tuple[int, ...]]:
        # Only preallocate when ALL requested shapes and dtypes are known.
        # A symbol shared with the input denotes the same runtime dimension.
        symbols = {axis: size for axis, size in zip(self.session.get_inputs()[0].shape, input_shape)
                   if isinstance(axis, str)}
        outputs = {o.name: o for o in self.session.get_outputs()}
        shapes = {}
        for name in self.output_names:
            output = outputs[name]
            if output.type != "tensor(float)" or output.shape is None:
                return {}
            shape = tuple(symbols.get(dim, dim) for dim in output.shape)
            if any(not isinstance(dim, int) or dim <= 0 for dim in shape):
                return {}
            shapes[name] = shape
        return shapes

    def _run_bound(self, image: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
        data = image.detach().to(device=device, dtype=torch.float32).contiguous()
        binding = self.session.io_binding()
        binding.bind_input(self.input_name, "cuda", device.index, np.float32, tuple(data.shape), data.data_ptr())
        target = _postprocessor_device(self.postprocessor)
        shapes = self._output_shapes(data.shape) if target == device else {}
        buffers = {}
        for name in self.output_names:
            if shapes:
                buf = torch.empty(shapes[name], dtype=torch.float32, device=device)
                buffers[name] = buf
                binding.bind_output(name, "cuda", device.index, np.float32, shapes[name], buf.data_ptr())
            else:
                binding.bind_output(name, "cuda", device.index)
        # ORT may use a different stream. Finish the torch producer before
        # passing its pointer, and retain data until execution is complete.
        torch.cuda.current_stream(device).synchronize()
        self.session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        if buffers:
            return buffers
        if target.type == "cuda":
            values = binding.get_outputs()
            # Copy dynamic outputs on-device into torch-owned storage. ORT's
            # allocator cannot track later asynchronous torch consumers. Keep
            # binding and values alive until these copies have completed.
            try:
                return {name: _cuda_output_view(value, device).to(target, copy=True)
                        for name, value in zip(self.output_names, values)}
            finally:
                torch.cuda.current_stream(target).synchronize()
        arrays = binding.copy_outputs_to_cpu()
        return {n: torch.from_numpy(a).to(target) for n, a in zip(self.output_names, arrays)}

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
