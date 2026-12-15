"""Regression tests for Sat2Graph's two graph tensor layouts."""

from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import LineString

from earthvec.core.config import load_config
from earthvec.core.structures import GraphFeature, LineFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx, verify_onnx
from earthvec.models import build_model
from earthvec.models.backbones import build_backbone
from earthvec.models.line.sat2graph import Sat2GraphEncoder, Sat2GraphVectorizer, decode_gte, encode_gte
from earthvec.postprocess.line_extract import connected_components, node_degrees

MODE = "official_19ch"


def _model():
    return Sat2GraphVectorizer(gte_mode=MODE, backbone={"type": "dla_sat2graph", "base_channels": 2})


def _packed_logits(target):
    logits = target.clone()
    logits[0] = 24 * target[0] - 12
    logits[1::3] = 24 * target[1::3] - 12
    return {"gte": logits[None]}


@pytest.mark.parametrize("official", [True, False])
def test_c5_clip_bounds_in_partial_or_padded_cells(official):
    # Last row/column of a padded 68x68 tile lie outside the 65x67 image.
    if official:
        target = torch.zeros(19, 68, 68)
        target[0, 0, 0] = target[0, 67, 67] = 1
        target[1:4, 0, 0] = torch.tensor([1.0, 66 / 24, 64 / 24])
        target[1:4, 67, 67] = torch.tensor([1.0, -66 / 24, -64 / 24])
        model = _model()
        outputs = _packed_logits(target)
    else:
        model = Sat2GraphVectorizer(backbone="resnet18", max_edge_len=100)
        vertex = torch.full((1, 1, 17, 17), -12.0)
        vertex[0, 0, 0, 0] = vertex[0, 0, -1, -1] = 12
        offsets = torch.zeros(1, 2, 17, 17)
        offsets[0, :, 0, 0], offsets[0, :, -1, -1] = -1.0, 1.0
        vectors = torch.zeros(1, 12, 17, 17)
        vectors[0, :2, 0, 0] = torch.tensor([0.66, 0.64])
        vectors[0, :2, -1, -1] = torch.tensor([-0.66, -0.64])
        edges = torch.full((1, 6, 17, 17), -12.0)
        edges[:, 0] = vertex[:, 0]
        outputs = dict(v_logits=vertex, v_offset=offsets, e_logits=edges, e_vec=vectors)
    graph = model.postprocess(outputs, {"image": torch.zeros(1, 3, 65, 67)})[0].features[0]
    np.testing.assert_array_equal(graph.nodes, [[0, 0], [66, 64]])
    assert len(graph.edges) == 1


@pytest.mark.parametrize("delta", [0, 2])
@pytest.mark.parametrize("explicit", [False, True])
def test_stacked_roads_do_not_merge(delta, explicit):
    coords = np.array([[4, 24], [24, 24], [44, 24], [24, 4], [24, 24 + delta], [24, 44]], dtype=float)
    if explicit:
        items = [GraphFeature(coords, np.array([[0, 1], [1, 2], [3, 4], [4, 5]]))]
    else:
        items = [LineFeature(LineString(path)) for path in (coords[:3], coords[3:])]
    encoder = Sat2GraphEncoder(gte_mode=MODE, node_spacing=0)
    vectors = VectorCollection(items)
    gte = encoder.encode(vectors, 49, 49)["gte"]
    assert torch.equal(gte, encoder.encode(vectors, 49, 49)["gte"])
    assert gte.shape == (19, 49, 49)
    assert gte[0].sum() == 6 and gte[1::3].sum() == 8
    graph = decode_gte(gte, gte_mode=MODE)
    assert len(graph.nodes) == 6 and len(graph.edges) == 4
    count, labels = connected_components(6, graph.edges)
    assert count == 2
    endpoints = {tuple(xy): comp for xy, comp in zip(graph.nodes, labels)}
    assert endpoints[4, 24] == endpoints[44, 24] != endpoints[24, 4] == endpoints[24, 44]
    middle = graph.nodes[node_degrees(6, graph.edges) == 2]
    assert np.linalg.norm(middle[1] - middle[0]) > 5
    predicted = _model().postprocess(_packed_logits(gte))[0].features[0]
    np.testing.assert_array_equal(predicted.edges, graph.edges)


def test_gte_true_junction_and_empty():
    paths = [[(4, 24), (44, 24)], [(24, 4), (24, 24)]]
    items = VectorCollection([LineFeature(LineString(path)) for path in paths])
    enc = Sat2GraphEncoder(gte_mode=MODE, node_spacing=0)
    graph = decode_gte(enc.encode(items, 49, 49)["gte"], gte_mode=MODE)
    assert sorted(node_degrees(4, graph.edges)) == [1, 1, 1, 3]
    empty = enc.encode(VectorCollection([]), 49, 49)["gte"]
    assert not empty.any() and len(decode_gte(empty, gte_mode=MODE).nodes) == 0
    for kwargs in ({"stride": 4}, {"max_degree": 5}):
        with pytest.raises(ValueError):
            encode_gte(graph, 49, 49, gte_mode=MODE, **kwargs)


def test_reciprocal_direction_beats_nearest_incorrect_tip():
    # A's tip lands on B, whose only outgoing direction is perpendicular.
    # C is two pixels farther along the road and points back to A.
    gte = torch.zeros(19, 40, 40)
    for x, y, dx, dy in [(5, 10, 15, 0), (20, 10, 0, 16), (22, 10, -17, 0), (20, 26, 0, -16)]:
        gte[:4, y, x] = torch.tensor([1, 1, dx / 24, dy / 24])
    graph = decode_gte(gte, gte_mode=MODE, match_radius=6)
    assert len(graph.edges) == 2
    assert {tuple(map(tuple, pair)) for pair in graph.nodes[graph.edges]} == {((5, 10), (22, 10)), ((20, 10), (20, 26))}


@pytest.mark.parametrize("name,channels,count", [("dla34", 32, 15585584), ("dla_sat2graph", 48, 55274004)])
def test_dla_tree_and_decoder(name, channels, count):
    model = build_backbone(name)
    assert sum(p.numel() for p in model.parameters()) == count
    assert model.strides == [1] and model.out_channels == [channels]
    x = torch.randn(1, 3, 35, 49, requires_grad=True)
    (y,) = model(x)
    assert y.shape == (1, channels, 35, 49)
    y.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert all(p.grad is not None for p in model.parameters())


def test_gte_loss_and_gradients():
    model = _model()
    pred = model.forward_raw(torch.randn(2, 3, 43, 55))
    assert pred["gte"].shape == (2, 19, 43, 55)
    graph = (np.array([[5.0, 10], [45, 10]]), np.array([[0, 1]]))
    gt = encode_gte(graph, 43, 55, gte_mode=MODE, node_spacing=20)["gte"]
    losses = model.compute_loss(pred, {"gte": torch.stack([gt, gt * 0])})
    assert all(torch.isfinite(v) and v > 0 for v in losses.values())
    losses["loss"].backward()
    assert (model.gte_head.weight.grad.abs().flatten(1).sum(1) > 0).all()


@pytest.mark.parametrize("city", ["cityscale", "spacenet"])
def test_sat_paper_config(city):
    cfg = load_config(str(Path(__file__).parents[1] / f"configs/line/sat2graph_{city}_paper.yaml"))
    encoder = build_encoder(cfg.encoder.to_dict())
    model = build_model(cfg.model.to_dict())
    assert cfg.data.tile_size == cfg.infer.tile_size == 352
    assert model.target_stride == encoder.target_stride == 1
    assert encoder.max_edge_len == model.max_edge_len == 25
    assert (model.vertex_threshold, model.edge_threshold) == (0.008, 0.08)
    assert sum(p.numel() for p in model.parameters()) == 55282231

    # A road with 1% vertex peaks and 10% reciprocal edges should survive decoding.
    graph = (np.array([[4., 8.], [24., 8.]]), np.array([[0, 1]]))
    gte = encode_gte(graph, 32, 32, gte_mode=MODE, node_spacing=20, max_edge_len=25)["gte"]
    gte[0] = torch.logit(gte[0] * .01, eps=1e-6)
    gte[1::3] = torch.logit(gte[1::3] * .1, eps=1e-6)
    decoded = model.postprocess({"gte": gte[None]})[0]
    assert len(decoded) == 1 and len(decoded[0].edges) == 1


def test_sat_dynamic_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _model().eval()
    path = str(tmp_path / "sat.onnx")
    meta = export_onnx(model, path, tile_size=64, opset=17, dynamic_size=True, verify=True)
    assert meta["output_names"] == ["gte"]
    verify_onnx(path, model, torch.randn(2, 3, 43, 55), meta["output_names"])
