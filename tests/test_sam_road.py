"""CPU tests for the lightweight SAMRoad-style implementation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from shapely.geometry import LineString

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx
from earthvec.models import build_model
from earthvec.models.line.encoders import GraphEncoder
from earthvec.models.line.sam_road import (
    MiniViTBackbone,
    SAMRoadEncoder,
    SAMRoadVectorizer,
    TopoNetEdgeClassifier,
    candidate_neighbors,
)


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _graph() -> VectorCollection:
    nodes = np.array([[8.5, 16.5], [24.5, 16.5], [40.5, 16.5], [24.5, 40.5]])
    edges = np.array([[0, 1], [1, 2], [1, 3]])
    return VectorCollection([GraphFeature(nodes, edges)], GeoMeta(height=64, width=80))


def _model(backbone="vit_tiny", **kwargs):
    cfg = dict(type="sam_road", backbone=backbone, pretrained=False, decoder_channels=[32, 16, 16],
               feat_channels=16, embed_dim=8, edge_hidden=16, num_layers=1, max_nodes=32,
               max_train_nodes=32, max_neighbors=4, edge_radius=64.0, edge_threshold=0.0)
    cfg.update(kwargs)
    return build_model(cfg)


def _batch(collections):
    enc = SAMRoadEncoder(node_spacing=0, max_nodes=16, max_edges=32)
    targets = [enc.encode(vc, 64, 80) for vc in collections]
    batch = {key: torch.stack([target[key] for target in targets]) for key in targets[0]}
    batch["image"] = torch.randn(len(collections), 3, 64, 80)
    batch["meta"] = [vc.meta or GeoMeta(height=64, width=80) for vc in collections]
    return batch


@pytest.mark.parametrize("as_lines", [False, True])
def test_encoder_reuses_graph_targets(as_lines):
    vc = _graph()
    if as_lines:
        vc = VectorCollection([LineFeature(LineString([(8.5, 16.5), (40.5, 16.5)]))], vc.meta)
    cfg = dict(node_spacing=8, max_nodes=32, max_edges=64)
    encoder = ENCODERS.build({"type": "sam_road", **cfg})
    assert isinstance(encoder, SAMRoadEncoder)
    targets = encoder.encode(vc, 64, 80)
    graph_targets = GraphEncoder(**cfg).encode(vc, 64, 80)
    for name, target in graph_targets.items():
        torch.testing.assert_close(targets[name], target)
    torch.testing.assert_close(targets["keypoint_heatmap"], targets["node_heatmap"])
    assert targets["road_mask"].shape == (1, 64, 80)
    assert targets["road_mask"].dtype == torch.float32
    assert targets["road_mask"].sum() > 30
    assert targets["keypoint_heatmap"].max() == 1
    n, e = int(targets["num_nodes"]), int(targets["num_edges"])
    assert n > 2 and e > 1
    assert (targets["graph_edges"][e:] == -1).all()
    assert (targets["graph_nodes"][n:] == 0).all()


def test_encoder_empty_pixel_convention_and_truncation():
    encoder = SAMRoadEncoder(node_spacing=0, line_width=1, max_nodes=2, max_edges=8)
    empty = encoder.encode(VectorCollection([]), 16, 32)
    assert empty["num_nodes"] == empty["num_edges"] == 0
    assert empty["keypoint_heatmap"].sum() == empty["road_mask"].sum() == 0
    vc = VectorCollection([LineFeature(LineString([(2.5, 4.5), (12.5, 4.5)]))])
    targets = encoder.encode(vc, 16, 32)
    assert targets["road_mask"][0, 4, 2:13].sum() == 11
    assert targets["road_mask"].sum() == 11
    assert targets["keypoint_heatmap"][0, 4, 2] == 1
    assert targets["node_offset"].abs().sum() == 0
    with pytest.warns(UserWarning, match="truncating"):
        truncated = encoder.encode(_graph(), 64, 80)
    assert truncated["num_nodes"] == 2
    assert truncated["road_mask"][0, 16, 40] == 1


def test_classifier_shapes_gradients_masks_and_neighbor_attention():
    classifier = TopoNetEdgeClassifier(embed_dim=8, hidden_dim=16, num_layers=1)
    features = torch.randn(2, 8, 8, 12, requires_grad=True)
    src = (torch.rand(2, 3, 4, 2) * 20 + 8).requires_grad_()
    dst = (torch.rand(2, 3, 4, 2) * 20 + 30).requires_grad_()
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[:, 1] = False
    mask[:, 0, 3] = False
    logits = classifier(features, src, dst, (64, 96), mask)
    assert logits.shape == (2, 3, 4)
    assert torch.isfinite(logits).all() and (logits[~mask] == 0).all()
    logits.square().sum().backward()
    for tensor in (features, src, dst):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    for parameter in classifier.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    poisoned_src, poisoned_dst = src.detach().clone(), dst.detach().clone()
    poisoned_src[~mask], poisoned_dst[~mask] = float("nan"), float("nan")
    poisoned_logits = classifier(features.detach(), poisoned_src, poisoned_dst, (64, 96), mask)
    torch.testing.assert_close(poisoned_logits, logits.detach())
    # Neighbor ordering is equivariant; candidates are the transformer sequence, not samples.
    order = torch.tensor([2, 0, 3, 1])
    reordered = classifier(features.detach(), src.detach()[:, :, order], dst.detach()[:, :, order],
                           (64, 96), mask[:, :, order])
    torch.testing.assert_close(reordered, logits.detach()[:, :, order], atol=1e-5, rtol=1e-5)
    changed_dst = dst.detach().clone()
    changed_dst[:, 0, 1] += 10
    changed = classifier(features.detach(), src.detach(), changed_dst, (64, 96), mask)
    assert not torch.allclose(changed[:, 0, 0], logits.detach()[:, 0, 0])


@pytest.mark.parametrize("shape", [(2, 0, 4), (2, 3, 0), (0, 3, 4), (2, 3, 4)])
def test_classifier_empty_and_fully_masked_are_differentiable(shape):
    b, m, k = shape
    classifier = TopoNetEdgeClassifier(embed_dim=4, hidden_dim=8, num_layers=1)
    features = torch.randn(b, 4, 4, 8, requires_grad=True)
    points = torch.full((b, m, k, 2), float("nan"))
    mask = torch.zeros(b, m, k, dtype=torch.bool)
    logits = classifier(features, points, points, (32, 64), mask)
    assert logits.shape == shape and torch.isfinite(logits).all()
    assert logits.sum() == 0
    logits.sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in classifier.parameters())


def test_sampling_uses_input_dimensions_and_geometry_scales():
    classifier = TopoNetEdgeClassifier(embed_dim=2, hidden_dim=8, num_layers=1, radius=40)
    # A low-resolution embedding whose channels contain the corresponding INPUT x/y.
    y, x = torch.meshgrid((torch.arange(4) + 0.5) * 8, (torch.arange(8) + 0.5) * 16, indexing="ij")
    features = torch.stack([x, y])[None]
    src = torch.tensor([[[[24.0, 12.0], [40.0, 12.0]]]])
    dst = torch.tensor([[[[104.0, 20.0], [72.0, 20.0]]]])
    sampled = classifier.sample_segments(features, src, dst, (32, 128)).reshape(1, 1, 2, 5, 2)
    t = torch.linspace(0, 1, 5)
    expected = src[..., None, :] + (dst - src)[..., None, :] * t[:, None]
    torch.testing.assert_close(sampled, expected)
    delta = (dst - src) / 40
    torch.testing.assert_close(classifier.geometry(src, dst), torch.cat([delta, delta.norm(dim=-1, keepdim=True)], -1))
    scaled = TopoNetEdgeClassifier(embed_dim=2, hidden_dim=8, num_layers=1, radius=80)
    scaled.load_state_dict(classifier.state_dict())
    torch.testing.assert_close(classifier(features, src, dst, (32, 128)),
                               scaled(features, src * 2, dst * 2, (64, 256)))
    wrong_size = classifier.sample_segments(features, src, dst, (4, 8)).reshape_as(sampled)
    assert not torch.allclose(wrong_size, expected)


def test_candidate_neighbors_positive_negative_and_radius_masks():
    nodes = torch.tensor([[0.5, 0.5], [10.5, 0.5], [20.5, 0.5], [100.5, 0.5]])
    adjacency = torch.zeros(4, 4, dtype=torch.bool)
    adjacency[0, 3] = adjacency[3, 0] = True  # A real edge beyond the search radius.
    indices, mask = candidate_neighbors(nodes, radius=25, max_neighbors=1, adjacency=adjacency)
    labels = adjacency.gather(1, indices)
    assert labels[mask].any() and (~labels[mask]).any()
    assert 3 in indices[0, mask[0]] and 0 in indices[3, mask[3]]
    assert not ((indices == torch.arange(4)[:, None]) & mask).any()
    _, inference_mask = candidate_neighbors(nodes, radius=25, max_neighbors=3)
    assert not inference_mask[3].any()
    # Retain every positive even if the annotated source degree exceeds max_neighbors.
    adjacency[0, 1:3] = True
    adjacency[1:3, 0] = True
    indices, mask = candidate_neighbors(nodes, 25, 1, adjacency)
    assert set(indices[0, mask[0]].tolist()) == {1, 2, 3}


@pytest.mark.parametrize("backbone", ["resnet18", "vit_tiny"])
def test_forward_training_backward_and_pixel_graph_postprocess(backbone):
    model = _model(backbone)
    assert isinstance(model, SAMRoadVectorizer) and model.default_encoder == "sam_road"
    assert MODELS.get("sam_road") is SAMRoadVectorizer and model.task_type == "line"
    batch = _batch([_graph(), VectorCollection([])])
    # Padded GT must not participate in loss, candidate generation or feature sampling.
    for b in range(2):
        batch["graph_nodes"][b, int(batch["num_nodes"][b]):] = float("nan")
    model.train()
    outputs = model(batch)
    assert set(outputs) == {"keypoint_logits", "road_logits", "image_embed"}
    assert outputs["keypoint_logits"].shape == outputs["road_logits"].shape == (2, 1, 64, 80)
    assert outputs["image_embed"].shape == (2, 8, 16, 20)
    with patch.object(model.topo_net, "forward", wraps=model.topo_net.forward) as spy:
        losses = model.compute_loss(outputs, batch)
    assert spy.call_args.args[3] == (64, 80)
    assert set(losses) == {"loss_keypoint", "loss_road", "loss_topology", "loss"}
    assert all(torch.isfinite(loss) for loss in losses.values()) and losses["loss_topology"] > 0
    losses["loss"].backward()
    for module in (model.backbone, model.keypoint_head, model.road_head, model.embed_head, model.topo_net):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    model.eval()
    with torch.no_grad():
        predicted = model.postprocess(model(batch["image"]), batch)
    assert len(predicted) == 2 and all(isinstance(vc, VectorCollection) for vc in predicted)
    ideal = {key: tensor.detach().clone() for key, tensor in outputs.items()}
    ideal["keypoint_logits"].fill_(-12)
    for x, y in _graph()[0].nodes:
        ideal["keypoint_logits"][0, 0, int(y), int(x)] = 12
    decoded = model.postprocess(ideal, batch)
    assert len(decoded[0]) == 1 and len(decoded[1]) == 0
    graph = decoded[0][0]
    assert isinstance(graph, GraphFeature) and graph.geometry.is_valid
    assert len(graph.edges) == 6  # All six undirected candidate pairs, no duplicates or self-loops.
    np.testing.assert_array_equal(np.array(sorted(graph.nodes.tolist())), np.array(sorted(_graph()[0].nodes.tolist())))
    assert decoded[0].meta is batch["meta"][0]
    assert np.isfinite(graph.edge_scores).all()
    lines = _model(backbone, as_lines=True).postprocess(ideal, batch)
    assert lines[0] and all(isinstance(feature, LineFeature) for feature in lines[0])


def test_topology_loss_matches_real_positive_and_negative_gt_labels():
    model = _model()
    batch = _batch([_graph()])
    features = torch.randn(1, 8, 16, 20, requires_grad=True)
    n = int(batch["num_nodes"][0])
    edges = batch["graph_edges"][0, :int(batch["num_edges"][0])]
    adjacency = torch.zeros(n, n, dtype=torch.bool)
    adjacency[edges[:, 0], edges[:, 1]] = True
    adjacency[edges[:, 1], edges[:, 0]] = True
    indices, mask, logits = model.score_neighbors(features[0], batch["graph_nodes"][0, :n], (64, 80), adjacency)
    labels = adjacency.gather(1, indices)[mask].float()
    element_loss = F.binary_cross_entropy_with_logits(logits[mask], labels, reduction="none")
    assert labels.sum() > 0 and (1 - labels).sum() > 0
    expected = (element_loss[labels == 1].mean() + element_loss[labels == 0].mean()) / 2
    actual = model._topology_loss(features, batch, (64, 80))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert features.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["empty", "singleton", "no_edges", "out_of_radius"])
def test_empty_or_negative_only_graph_training_is_finite(kind):
    model = _model(edge_radius=5 if kind == "out_of_radius" else 64)
    if kind == "empty":
        vc = VectorCollection([])
    else:
        nodes = np.array([[8.5, 16.5], [40.5, 16.5]])[:1 if kind == "singleton" else 2]
        vc = VectorCollection([GraphFeature(nodes, np.empty((0, 2), dtype=np.int64))])
    batch = _batch([vc])
    if kind != "empty":
        # GraphEncoder drops isolated nodes; exercise explicit padded/count graph inputs too.
        batch["num_nodes"][0] = len(nodes)
        batch["graph_nodes"][0, :len(nodes)] = torch.from_numpy(nodes)
    outputs = model(batch)
    losses = model.compute_loss(outputs, batch)
    assert all(torch.isfinite(loss) and loss.requires_grad for loss in losses.values())
    assert (losses["loss_topology"] > 0) if kind == "no_edges" else (losses["loss_topology"] == 0)
    losses["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.topo_net.parameters())


def test_nms_empty_and_neighborless_postprocess():
    model = _model(node_threshold=0.5, nms_radius=5, edge_radius=2)
    logits = torch.full((1, 1, 32, 64), -20.0)
    logits[0, 0, 5, 10] = 8
    logits[0, 0, 5, 13] = 7
    logits[0, 0, 20, 40] = 6
    nodes, scores = model.extract_nodes(logits[0])
    torch.testing.assert_close(nodes, torch.tensor([[10.5, 5.5], [40.5, 20.5]]))
    assert scores.shape == (2,)
    outputs = dict(keypoint_logits=logits, road_logits=logits, image_embed=torch.randn(1, 8, 8, 16))
    assert len(model.postprocess(outputs)[0]) == 0
    outputs["keypoint_logits"].fill_(-20)
    assert len(model.postprocess(outputs)[0]) == 0


@pytest.mark.parametrize("variant", ["vit_tiny", "vit_base"])
def test_minivit_is_lightweight_randomly_initialized(variant):
    backbone = MiniViTBackbone(variant, in_channels=4)
    features = backbone(torch.randn(1, 4, 64, 96))
    assert [feature.shape[1] for feature in features] == backbone.out_channels
    assert [feature.shape[-2:] for feature in features] == [(16, 24), (8, 12), (4, 6), (2, 3)]
    assert sum(p.numel() for p in backbone.parameters()) < 2_000_000
    with pytest.raises(ValueError, match="no pretrained SAM weights"):
        _model(variant, pretrained=True)


@pytest.mark.parametrize("backbone", ["vit_base", "resnet34", "swin_t", "unet_small", "hrnet_tiny"])
def test_other_supported_backbones(backbone):
    cfg = {"type": "swin_t", "embed_dim": 12, "depths": [1, 1, 1, 1], "num_heads": [3, 3, 6, 6],
           "window_size": 4} if backbone == "swin_t" else backbone
    model = _model(cfg).eval()
    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 64, 64))
    assert outputs["keypoint_logits"].shape == (1, 1, 64, 64)
    assert all(torch.isfinite(tensor).all() for tensor in outputs.values())


@pytest.mark.parametrize("backbone", ["resnet18", "vit_tiny"])
def test_onnx_export_parity(tmp_path, backbone):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _model(backbone)
    metadata = export_onnx(model, str(tmp_path / f"sam_road_{backbone}.onnx"), tile_size=64,
                           verify=True, atol=1e-3, rtol=1e-3)
    assert metadata["max_abs_error"] < 1e-3
    assert metadata["output_names"] == ["keypoint_logits", "road_logits", "image_embed"]
    assert metadata["task_type"] == "line"


def test_config_load_build_and_forward():
    path = Path(__file__).resolve().parents[1] / "configs" / "line" / "sam_road_cityscale.yaml"
    cfg = load_config(str(path))
    assert all(name in cfg for name in ("model", "data", "encoder", "train", "infer"))
    model = build_model(cfg.model.to_dict()).eval()
    encoder = build_encoder(cfg.encoder.to_dict())
    assert isinstance(model, SAMRoadVectorizer) and isinstance(encoder, SAMRoadEncoder)
    assert cfg.model.pretrained is False and cfg.encoder.type == model.default_encoder
    with torch.no_grad():
        outputs = model(torch.randn(1, 3, cfg.data.tile_size, cfg.data.tile_size))
    assert outputs["road_logits"].shape == (1, 1, 64, 64)
