"""CPU GTE roundtrip, road metric, training and deployment tests for Sat2Graph."""

from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import LineString

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx, verify_onnx
from earthvec.metrics.line import buffer_f1, topo_metric
from earthvec.models import build_model
from earthvec.models.line.sat2graph import Sat2GraphEncoder, Sat2GraphVectorizer, decode_gte, encode_gte
from earthvec.postprocess.line_extract import connected_components, densify_graph, node_degrees

SMALL = dict(backbone="resnet18", pretrained=False, decoder_channels=[32, 16, 8], feat_channels=16)


@pytest.fixture(autouse=True, scope="module")
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _junction(kind="cross"):
    nodes = np.array([[4.25, 32.5], [32.5, 32.5], [59.75, 32.5], [32.5, 4.25], [32.5, 59.75]])
    edges = np.array([[0, 1], [1, 2], [1, 3], [1, 4]], dtype=np.int64)
    if kind == "t":
        nodes, edges = nodes[:4], edges[:3]
    return GraphFeature(nodes, edges)


def _collection(graph, height=64, width=64):
    return VectorCollection([graph] if len(graph.edges) else [], GeoMeta(height=height, width=width))


def _decode(targets, **kwargs):
    return decode_gte(targets["v_target"], targets["v_offset"], targets["e_prob"], targets["e_vec"], **kwargs)


def _ideal_outputs(targets):
    # Batched training targets -> raw forward layout, including flattened edge vectors.
    b, d, _, h, w = targets["e_vec"].shape
    return {"v_logits": (targets["v_target"] * 2 - 1) * 12,
            "v_offset": targets["v_offset"], "e_logits": (targets["e_prob"] * 2 - 1) * 12,
            "e_vec": targets["e_vec"].reshape(b, d * 2, h, w)}


def _assert_grad(module):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 1e-8


@pytest.mark.parametrize("kind", ["cross", "t"])
@pytest.mark.parametrize("stride", [2, 4])
def test_encode_decode_exact_junction_roundtrip(kind, stride):
    graph = _junction(kind)
    targets = encode_gte(graph, 64, 64, stride=stride, node_spacing=0, max_edge_len=64)
    assert targets["v_target"].sum() == len(graph.nodes)
    assert targets["e_prob"].sum() == 2 * len(graph.edges)
    assert targets["e_vec"].shape == (6, 2, 64 // stride, 64 // stride)
    for x, y in graph.nodes:
        r, c = int(y // stride), int(x // stride)
        assert targets["v_offset"][0, r, c] == pytest.approx(x / stride - c - 0.5)
        assert targets["v_offset"][1, r, c] == pytest.approx(y / stride - r - 0.5)
    recovered = _decode(targets, stride=stride, max_edge_len=64)
    assert len(recovered.nodes) == len(graph.nodes) and len(recovered.edges) == len(graph.edges)
    np.testing.assert_allclose(np.sort(recovered.nodes, axis=0), np.sort(graph.nodes, axis=0), atol=1e-6)
    assert recovered.geometry.equals(graph.geometry)
    deg = node_degrees(len(recovered.nodes), recovered.edges)
    assert sorted(deg) == ([1, 1, 1, 1, 4] if kind == "cross" else [1, 1, 1, 3])
    assert connected_components(len(recovered.nodes), recovered.edges)[0] == 1
    np.testing.assert_allclose(recovered.edge_scores, 1)
    assert buffer_f1(_collection(recovered), _collection(graph))["f1"] > 0.999
    assert topo_metric(_collection(recovered), _collection(graph), interval=4, match_radius=5,
                       propagation_distance=80, n_seeds=20)["f1"] > 0.999


@pytest.mark.parametrize("kind", ["cross", "t"])
@pytest.mark.parametrize("spacing", [2.0, 8.0, 12.0])
def test_densely_subdivided_roads_roundtrip_metrics(kind, spacing):
    graph = _junction(kind)
    dense_nodes, dense_edges = densify_graph(graph.nodes, graph.edges, spacing=1.0)
    dense = GraphFeature(dense_nodes, dense_edges)
    targets = encode_gte(dense, 64, 64, node_spacing=spacing)
    recovered = _decode(targets)
    assert len(recovered.edges) >= len(graph.edges)
    assert connected_components(len(recovered.nodes), recovered.edges)[0] == 1
    deg = node_degrees(len(recovered.nodes), recovered.edges)
    assert (deg == (4 if kind == "cross" else 3)).sum() == 1
    assert (deg == 1).sum() == (4 if kind == "cross" else 3)
    pred, gt = _collection(recovered), _collection(graph)
    assert buffer_f1(pred, gt, tolerance=2)["f1"] > 0.85
    assert topo_metric(pred, gt, interval=3, match_radius=4, propagation_distance=80, n_seeds=30)["f1"] > 0.85


@pytest.mark.parametrize("kind", ["cross", "t"])
def test_encoder_graph_and_lines_equivalent(kind):
    graph = _junction(kind)
    lines = VectorCollection([LineFeature(LineString(graph.nodes[e])) for e in graph.edges])
    encoder = ENCODERS.build({"type": "sat2graph", "node_spacing": 12})
    assert isinstance(encoder, Sat2GraphEncoder)
    for collection in (_collection(graph), lines):
        targets = encoder.encode(collection, 64, 64)
        recovered = _decode(targets)
        assert buffer_f1(_collection(recovered), _collection(graph), tolerance=2)["f1"] > 0.99
        assert topo_metric(_collection(recovered), _collection(graph), interval=4, match_radius=5,
                           propagation_distance=80, n_seeds=20)["f1"] > 0.99


def test_encoder_planarizes_synthetic_cross():
    lines = VectorCollection([LineFeature(LineString([(4.25, 32.5), (59.75, 32.5)])),
                              LineFeature(LineString([(32.5, 4.25), (32.5, 59.75)]))])
    targets = Sat2GraphEncoder(planarize=True).encode(lines, 64, 64)
    recovered = _decode(targets)
    degrees = node_degrees(len(recovered.nodes), recovered.edges)
    assert (degrees == 4).sum() == 1 and connected_components(len(recovered.nodes), recovered.edges)[0] == 1
    assert topo_metric(_collection(recovered), _collection(_junction()), interval=4, match_radius=5,
                       propagation_distance=80, n_seeds=20)["f1"] > 0.85


def test_nonmultiple_stride_boundary_roundtrip():
    graph = GraphFeature(np.array([[4.25, 64.75], [66.75, 64.75]]), np.array([[0, 1]]))
    targets = encode_gte(graph, 65, 67, node_spacing=12)
    assert targets["v_target"].shape == (1, 17, 17)
    assert targets["v_target"][0, 16, 16] == 1
    assert targets["v_offset"][0, 16, 16] == pytest.approx(0.1875)
    assert targets["v_offset"][1, 16, 16] == pytest.approx(-0.3125)
    recovered = _decode(targets)
    assert recovered.geometry.hausdorff_distance(graph.geometry) < 1e-5
    assert buffer_f1(_collection(recovered, 65, 67), _collection(graph, 65, 67))["f1"] > 0.999


def test_direction_sector_collision_preserves_acute_fork():
    graph = GraphFeature(np.array([[8, 8], [24, 9], [24, 14], [8, 28]]), np.array([[0, 1], [0, 2], [0, 3]]))
    targets = encode_gte(graph, 64, 64, node_spacing=0, max_edge_len=32)
    assert targets["e_prob"][:, 2, 2].sum() == 3
    recovered = _decode(targets, max_edge_len=32, nms_radius=0, match_radius=2)
    assert recovered.geometry.equals(graph.geometry) and len(recovered.edges) == 3


def test_empty_graph_encode_decode_and_metrics():
    graph = GraphFeature(np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64))
    for targets in (encode_gte(graph, 64, 64), Sat2GraphEncoder().encode(VectorCollection(), 64, 64)):
        assert all(not value.any() for value in targets.values())
        recovered = _decode(targets)
        assert recovered.nodes.shape == (0, 2) and recovered.edges.shape == (0, 2)
        assert buffer_f1(_collection(recovered), _collection(graph))["f1"] == 1
        assert topo_metric(_collection(recovered), _collection(graph))["f1"] == 1
    with pytest.raises(ValueError, match="positive"):
        encode_gte(graph, 64, 64, stride=0)


@pytest.mark.parametrize("height,width", [(64, 64), (65, 67)])
@pytest.mark.parametrize("focal", [True, False])
def test_forward_loss_backward_actual_head_gradients_and_postprocess(height, width, focal):
    model = MODELS.build({"type": "sat2graph", **SMALL, "use_focal_loss": focal})
    encoder = Sat2GraphEncoder()
    graphs = [_junction("cross"), _junction("t")]
    collections = [_collection(graph, height, width) for graph in graphs]
    targets = [encoder.encode(vc, height, width) for vc in collections]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    batch["image"] = torch.randn(2, 3, height, width)
    batch["meta"] = [vc.meta for vc in collections]
    outputs = model.forward_raw(batch["image"])
    hs, ws = (height + 3) // 4, (width + 3) // 4
    assert set(outputs) == {"v_logits", "v_offset", "e_logits", "e_vec"}
    assert outputs["v_logits"].shape == (2, 1, hs, ws)
    assert outputs["e_logits"].shape == (2, 6, hs, ws)
    assert outputs["e_vec"].shape == (2, 12, hs, ws)
    assert outputs["v_offset"].abs().max() <= 1 and outputs["e_vec"].abs().max() <= 1
    losses = model.compute_loss(outputs, batch)
    assert all(torch.isfinite(value) and value > 0 for value in losses.values())
    torch.testing.assert_close(losses["loss"], sum(losses[f"loss_{k}"] * w for k, w in model.loss_weights.items()))
    losses["loss"].backward()
    for module in (model.backbone, model.v_head, model.voff_head, model.e_head, model.evec_head):
        _assert_grad(module)
    model.eval()
    random_results = model.postprocess({k: v.detach() for k, v in outputs.items()}, batch)
    assert len(random_results) == 2 and all(isinstance(vc, VectorCollection) for vc in random_results)
    results = model.postprocess(_ideal_outputs(batch), batch)
    assert len(results) == 2
    for vc, gt in zip(results, collections):
        assert len(vc) == 1 and isinstance(vc[0], GraphFeature) and vc[0].geometry.is_valid
        assert vc.meta.height == height and vc.meta.width == width
        assert buffer_f1(vc, gt, tolerance=2)["f1"] > 0.85
        assert topo_metric(vc, gt, interval=4, match_radius=5, propagation_distance=80, n_seeds=20)["f1"] > 0.85
    model.as_lines = True
    assert all(isinstance(feature, LineFeature) for vc in model.postprocess(_ideal_outputs(batch), batch) for feature in vc)


def test_empty_training_backward_and_postprocess():
    model = Sat2GraphVectorizer(**SMALL)
    targets = Sat2GraphEncoder().encode(VectorCollection(), 64, 64)
    batch = {k: value[None] for k, value in targets.items()}
    batch["image"] = torch.randn(1, 3, 64, 64)
    losses = model.compute_loss(model.forward_raw(batch["image"]), batch)
    assert all(torch.isfinite(value) for value in losses.values())
    assert all(losses[k] == 0 for k in ("loss_voff", "loss_e", "loss_evec"))
    losses["loss"].backward()
    _assert_grad(model.v_head)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    results = model.postprocess(_ideal_outputs(batch), batch)
    assert len(results) == 1 and not len(results[0])


def test_onnx_export_parity(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = Sat2GraphVectorizer(**SMALL)
    path = str(tmp_path / "sat2graph.onnx")
    metadata = export_onnx(model, path, tile_size=64, verify=True, dynamic_size=True)
    assert metadata["max_abs_error"] < 1e-3
    assert verify_onnx(path, model, torch.randn(2, 3, 65, 67), metadata["output_names"]) < 1e-3
    assert metadata["task_type"] == "line"
    assert metadata["output_names"] == ["v_logits", "v_offset", "e_logits", "e_vec"]


def test_config_load_and_build_offline():
    path = Path(__file__).resolve().parents[1] / "configs/line/sat2graph_cityscale.yaml"
    cfg = load_config(str(path))
    assert all(section in cfg for section in ("model", "encoder", "data", "train", "infer"))
    assert cfg.model.pretrained is False
    model = build_model(cfg.model.to_dict())
    encoder = build_encoder(cfg.encoder.to_dict())
    assert isinstance(model, Sat2GraphVectorizer) and isinstance(encoder, Sat2GraphEncoder)
    assert encoder.target_stride == model.target_stride
    assert encoder.num_directions == model.num_directions and encoder.max_edge_len == model.max_edge_len
    assert cfg.encoder.type == model.default_encoder
    outputs = model.eval().forward_raw(torch.randn(1, 3, 64, 64))
    assert outputs["e_logits"].shape == (1, 6, 16, 16)
