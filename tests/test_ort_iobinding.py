"""Exercise pointer binding and output ownership without a CUDA runtime."""

import ctypes
import gc
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from earthvec.deploy import ORTPredictor, ort_predictor

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def session_mock(monkeypatch, active, output_shape=("batch", 2)):
    ort = pytest.importorskip("onnxruntime")
    session = Mock()
    session.get_providers.return_value = active
    session.get_provider_options.return_value = {CUDA: {"device_id": "1"}}
    session.get_inputs.return_value = [SimpleNamespace(name="image", shape=["batch", 2])]
    session.get_outputs.return_value = [SimpleNamespace(name="result", shape=output_shape, type="tensor(float)")]
    factory = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", factory)
    preload = Mock()
    monkeypatch.setattr(ort, "preload_dlls", preload, raising=False)
    return session, factory, preload


@pytest.mark.parametrize("algo", ["HEURISTIC", "EXHAUSTIVE"])
def test_options_preload_and_inactive_cuda(monkeypatch, algo):
    session, factory, preload = session_mock(monkeypatch, [CPU])
    preload.side_effect = OSError("missing DLL")
    inline = {"device_id": "0", "use_tf32": "1"}
    options = [{"device_id": "1"}, {"arena_extend_strategy": "kSameAsRequested"}]
    with pytest.warns(RuntimeWarning, match="missing DLL"):
        predictor = ORTPredictor("mock.onnx", object(), [(CUDA, inline), CPU],
                                 provider_options=options, cudnn_conv_algo_search=algo,
                                 use_tf32=False, use_iobinding=True)
    factory.assert_called_once_with("mock.onnx", providers=[
        (CUDA, {"device_id": "1", "use_tf32": "0", "cudnn_conv_algo_search": algo}), (CPU, options[1])])
    assert inline["device_id"] == "0" and inline["use_tf32"] == "1"
    session.run.side_effect = lambda names, feed: [feed["image"] + 1]
    for batch in (1, 3):
        image = torch.randn(batch, 2)
        torch.testing.assert_close(predictor.forward_raw(image)["result"], image + 1)
    session.io_binding.assert_not_called()
    with pytest.raises(ValueError, match="one entry"):
        ORTPredictor("mock.onnx", object(), [CPU], provider_options=[])


@pytest.mark.parametrize("opt_in,torch_cuda", [(False, True), (True, False)])
def test_session_run_without_binding(monkeypatch, opt_in, torch_cuda):
    session, _, _ = session_mock(monkeypatch, [CUDA, CPU])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: torch_cuda)
    predictor = ORTPredictor("mock.onnx", object(), [CUDA, CPU], use_iobinding=opt_in)
    session.run.return_value = [np.ones((1, 2), dtype=np.float32)]
    assert predictor.forward_raw(torch.zeros(1, 2))["result"].sum() == 2
    session.io_binding.assert_not_called()


@pytest.mark.parametrize("mode", ["cpu", "preallocated", "dynamic", "dynamic_bool", "dynamic_no_dlpack"])
def test_binding_dynamic_batch_and_owned_outputs(monkeypatch, mode):
    ort = pytest.importorskip("onnxruntime")
    session, _, _ = session_mock(monkeypatch, [CUDA, CPU],
                                 ("batch", None if mode.startswith("dynamic") else 2))
    if mode == "dynamic_bool":
        session.get_outputs.return_value[0].type = "tensor(bool)"
    device = torch.device("cuda:1")
    target = torch.device("cpu") if mode == "cpu" else device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock())
    monkeypatch.setattr(ort_predictor, "_postprocessor_device", lambda _: target)
    # Back mock device pointers with real CPU tensors and native CPU OrtValues.
    real_to, real_empty = torch.Tensor.to, torch.empty

    def cpu_to(tensor, device=None, **kwargs):
        return real_to(tensor, device="cpu", **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch, "empty", lambda shape, *, dtype, device: real_empty(shape, dtype=dtype))
    predictor = ORTPredictor("mock.onnx", object(), [CUDA, CPU], use_iobinding=True)
    retained = []
    for batch in (1, 3):
        image = torch.arange(batch * 2, dtype=torch.float32).reshape(batch, 2)
        binding = Mock()
        session.io_binding.return_value = binding
        reference = image > 2 if mode == "dynamic_bool" else image + 2
        expected = reference.numpy().copy()
        binding.copy_outputs_to_cpu.side_effect = lambda: [expected.copy()]
        binding.get_outputs.side_effect = lambda: [ort.OrtValue.ortvalue_from_numpy(expected)]

        if mode == "dynamic_no_dlpack":
            value = Mock(spec=["data_type", "shape", "data_ptr"])
            value.data_type.return_value = "tensor(float)"
            value.shape.return_value = expected.shape
            value.data_ptr.return_value = expected.ctypes.data
            binding.get_outputs.side_effect = lambda: [value]

            def as_tensor(view, device):
                interface = view.__cuda_array_interface__
                assert device.index == 1 and interface["shape"] == expected.shape
                assert interface["typestr"] == expected.dtype.str
                assert interface["data"][0] == expected.ctypes.data
                return torch.from_numpy(expected)

            monkeypatch.setattr(torch, "as_tensor", as_tensor)

        def execute(io):
            io.bind_input.assert_called_once_with("image", "cuda", 1, np.float32, (batch, 2), image.data_ptr())
            if mode == "preallocated":
                _, _, _, dtype, shape, ptr = io.bind_output.call_args.args
                assert dtype == np.float32 and shape == (batch, 2)
                ctypes.memmove(ptr, expected.ctypes.data, expected.nbytes)
            else:
                io.bind_output.assert_called_once_with("result", "cuda", 1)

        session.run_with_iobinding.side_effect = execute
        output = predictor.forward_raw(image)["result"]
        if mode == "preallocated":
            assert output.data_ptr() == binding.bind_output.call_args.args[-1]
        if mode != "cpu":
            binding.copy_outputs_to_cpu.assert_not_called()
        else:
            binding.copy_outputs_to_cpu.assert_called_once()
        binding.synchronize_outputs.assert_called_once()
        retained.append((output, reference))
        expected.fill(-1)
    gc.collect()
    for output, reference in retained:
        torch.testing.assert_close(output, reference)


def test_real_cpu_session_opt_in_dynamic_batches(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    value = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["batch", 2])
    graph = helper.make_graph([helper.make_node("Neg", ["image"], ["result"])], "negate",
                              [value("image")], [value("result")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = str(tmp_path / "negate.onnx")
    onnx.save(model, path)
    predictor = ORTPredictor(path, object(), [CPU], provider_options=[{}], use_iobinding=True)
    for batch in (1, 4):
        image = torch.randn(2, batch, dtype=torch.float64).T
        torch.testing.assert_close(predictor.forward_raw(image)["result"], -image.float())
