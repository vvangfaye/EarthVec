"""Tests for line encoders, CenterlineVec, GraphVec, ONNX export, and line YAML configs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import LineString

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GeoMeta, GraphFeature, LineFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx
from earthvec.models import build_model
from earthvec.models.line.centerline_vec import CenterlineVec
from earthvec.models.line.encoders import CenterlineEncoder, GraphEncoder
from earthvec.models.line.graph_vec import EdgeHead, GraphVec, candidate_pairs


def _synthetic_road_lines(size: int = 64) -> VectorCollection:
    mid = size / 2.0
    m = size * 0.1
    return VectorCollection(
        [
            LineFeature(LineString([(m, mid), (mid, mid), (size - m, mid)])),
            LineFeature(LineString([(mid, m), (mid, mid), (mid, size - m)])),
        ],
        meta=GeoMeta(height=size, width=size),
    )


def _synthetic_road_graph(size: int = 64) -> VectorCollection:
    mid = size / 2.0
    m = size * 0.1
    nodes = np.array(
        [
            [m, mid],
            [mid, mid],
            [size - m, mid],
            [mid, m],
            [mid, size - m],
        ],
        dtype=np.float64,
    )
    edges = np.array([[0, 1], [1, 2], [3, 1], [1, 4]], dtype=np.int64)
    return VectorCollection([GraphFeature(nodes, edges)], meta=GeoMeta(height=size, width=size))


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("factory", [_synthetic_road_lines, _synthetic_road_graph], ids=["lines", "graph"])
def test_centerline_encoder(factory):
    enc = build_encoder({"type": "centerline", "line_width": 3, "junction_sigma": 2.0})
    assert isinstance(enc, CenterlineEncoder)
    vc = factory(64)
    t = enc.encode(vc, 64, 64)
    assert set(t) == {"centerline", "direction", "direction_mask", "junction"}
    assert t["centerline"].shape == (1, 64, 64) and t["centerline"].dtype == torch.float32
    assert t["direction"].shape == (2, 64, 64)
    assert t["direction_mask"].shape == (1, 64, 64)
    assert t["junction"].shape == (1, 64, 64)
    assert t["centerline"].sum() > 50
    assert t["junction"].max().item() == pytest.approx(1.0)
    # Horizontal arm at (x=18, y=32) has theta=0 -> cos(2*0)=1, sin(2*0)=0
    assert t["direction"][0, 32, 18].item() == pytest.approx(1.0, abs=1e-4)
    assert t["direction"][1, 32, 18].item() == pytest.approx(0.0, abs=1e-4)
    # Vertical arm at (x=32, y=18) has theta=pi/2 -> cos(pi)=-1, sin(pi)=0
    assert t["direction"][0, 18, 32].item() == pytest.approx(-1.0, abs=1e-4)
    assert t["direction"][1, 18, 32].item() == pytest.approx(0.0, abs=1e-4)
    # Empty collection yields all-zero tensors
    empty = enc.encode(VectorCollection([]), 64, 64)
    assert all(v.abs().sum().item() == 0.0 for v in empty.values())


@pytest.mark.parametrize("factory", [_synthetic_road_lines, _synthetic_road_graph], ids=["lines", "graph"])
def test_graph_encoder(factory):
    enc = build_encoder({"type": "graph", "node_spacing": 10.0, "max_nodes": 128, "max_edges": 256})
    assert isinstance(enc, GraphEncoder)
    vc = factory(64)
    t = enc.encode(vc, 64, 64)
    assert set(t) == {
        "node_heatmap",
        "node_offset",
        "offset_mask",
        "graph_nodes",
        "graph_edges",
        "num_nodes",
        "num_edges",
    }
    assert t["node_heatmap"].shape == (1, 64, 64)
    assert t["node_offset"].shape == (2, 64, 64)
    assert t["offset_mask"].shape == (1, 64, 64)
    assert t["graph_nodes"].shape == (128, 2)
    assert t["graph_edges"].shape == (256, 2)
    n, ne = int(t["num_nodes"]), int(t["num_edges"])
    assert n >= 5 and ne >= 4
    assert t["node_heatmap"].max().item() == pytest.approx(1.0)
    assert t["offset_mask"].sum().item() == pytest.approx(float(n))
    assert t["node_offset"].min().item() >= -0.5 and t["node_offset"].max().item() <= 0.5
    assert (t["graph_edges"][ne:] == -1).all()
    # Empty collection yields zero counts and zero maps
    empty = enc.encode(VectorCollection([]), 64, 64)
    assert int(empty["num_nodes"]) == 0 and int(empty["num_edges"]) == 0
    assert empty["node_heatmap"].sum().item() == 0.0


# --------------------------------------------------------------------------- #
# CenterlineVec
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("use_cldice,jloss", [(False, "focal"), (True, "bce")])
def test_centerline_vec_forward_loss_backward_postprocess(use_cldice, jloss):
    torch.manual_seed(0)
    model = MODELS.build(
        {
            "type": "centerline_vec",
            "backbone": "resnet18",
            "pretrained": False,
            "decoder_channels": [64, 32, 16],
            "feat_channels": 16,
            "use_cldice": use_cldice,
            "junction_loss": jloss,
        }
    )
    assert isinstance(model, CenterlineVec)
    assert model.task_type == "line"
    assert model.default_encoder == "centerline"

    enc = ENCODERS.build(model.default_encoder)
    vcs = [_synthetic_road_lines(64), _synthetic_road_graph(64)]
    targets = [enc.encode(vc, 64, 64) for vc in vcs]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    batch["image"] = torch.randn(2, 3, 64, 64)
    batch["vectors"] = vcs
    batch["meta"] = [vc.meta for vc in vcs]

    model.train()
    out = model.forward_raw(batch["image"])
    assert set(out) == {"centerline_logits", "direction", "junction_logits"}
    assert out["centerline_logits"].shape == (2, 1, 64, 64)
    assert out["direction"].shape == (2, 2, 64, 64)
    assert out["junction_logits"].shape == (2, 1, 64, 64)

    losses = model.compute_loss(out, batch)
    assert "loss" in losses
    if use_cldice:
        assert "loss_cldice" in losses
    for v in losses.values():
        assert torch.isfinite(v)

    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # Postprocess from synthetic ideal logits -> valid GraphFeature
    ideal = {
        "centerline_logits": (batch["centerline"] * 2 - 1) * 6.0,
        "direction": batch["direction"],
        "junction_logits": (batch["junction"] * 2 - 1) * 6.0,
    }
    model.eval()
    res = model.postprocess(ideal, batch)
    assert len(res) == 2
    for vc in res:
        assert isinstance(vc, VectorCollection) and len(vc) == 1
        gf = vc[0]
        assert isinstance(gf, GraphFeature)
        assert len(gf.edges) >= 4 and gf.geometry.is_valid

    # Model predict() on random input runs cleanly
    rand_res = model.predict(batch["image"])
    assert len(rand_res) == 2 and all(isinstance(vc, VectorCollection) for vc in rand_res)


# --------------------------------------------------------------------------- #
# GraphVec
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("head_type", ["mlp", "transformer"])
def test_graph_vec_forward_loss_backward_postprocess(head_type):
    torch.manual_seed(0)
    model = MODELS.build(
        {
            "type": "graph_vec",
            "backbone": "resnet18",
            "pretrained": False,
            "decoder_channels": [64, 32, 16],
            "feat_channels": 16,
            "embed_dim": 16,
            "edge_hidden": 32,
            "edge_head_type": head_type,
            "edge_radius": 25.0,
            "node_threshold": 0.5,
            "edge_threshold": 0.0,
        }
    )
    assert isinstance(model, GraphVec)
    assert model.task_type == "line"
    assert model.default_encoder == "graph"

    enc = ENCODERS.build({"type": "graph", "node_spacing": 12.0, "max_nodes": 64, "max_edges": 128})
    vcs = [_synthetic_road_lines(64), _synthetic_road_graph(64)]
    targets = [enc.encode(vc, 64, 64) for vc in vcs]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    batch["image"] = torch.randn(2, 3, 64, 64)
    batch["vectors"] = vcs
    batch["meta"] = [vc.meta for vc in vcs]

    model.train()
    out = model.forward_raw(batch["image"])
    assert set(out) == {"node_logits", "node_offset", "embedding"}
    assert out["node_logits"].shape == (2, 1, 64, 64)
    assert out["node_offset"].shape == (2, 2, 64, 64)
    assert out["embedding"].shape == (2, 16, 64, 64)

    losses = model.compute_loss(out, batch)
    for k in ("loss_node", "loss_offset", "loss_edge", "loss"):
        assert k in losses and torch.isfinite(losses[k])

    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    edge_grads = [p.grad for p in model.edge_head.parameters() if p.grad is not None]
    assert edge_grads and all(torch.isfinite(g).all() for g in edge_grads)

    # Postprocess from ideal node heatmaps -> valid GraphFeature
    ideal = {
        "node_logits": (batch["node_heatmap"] * 2 - 1) * 6.0,
        "node_offset": batch["node_offset"],
        "embedding": out["embedding"].detach(),
    }
    model.eval()
    res = model.postprocess(ideal, batch)
    assert len(res) == 2
    for vc in res:
        assert isinstance(vc, VectorCollection) and len(vc) == 1
        gf = vc[0]
        assert isinstance(gf, GraphFeature)
        assert len(gf.nodes) >= 2 and len(gf.edges) >= 1 and gf.geometry.is_valid


def test_edge_head_symmetry_and_candidate_pairs():
    torch.manual_seed(0)
    feats = torch.randn(16, 32, 32)
    nodes = torch.tensor([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [28.0, 28.0]])
    pairs = candidate_pairs(nodes, radius=16.0, max_neighbors=4)
    assert pairs.shape[1] == 2 and len(pairs) >= 2
    assert (pairs[:, 0] < pairs[:, 1]).all()

    rev_pairs = pairs.flip(1)
    for head_type in ("mlp", "transformer"):
        head = EdgeHead(embed_dim=16, hidden=32, head_type=head_type).eval()
        with torch.no_grad():
            s1 = head(feats, nodes, pairs)
            s2 = head(feats, nodes, rev_pairs)
        torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- #
# ONNX export
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "cfg",
    [
        {"type": "centerline_vec", "backbone": "resnet18", "pretrained": False, "decoder_channels": [64, 32, 16], "feat_channels": 16},
        {"type": "graph_vec", "backbone": "resnet18", "pretrained": False, "decoder_channels": [64, 32, 16], "feat_channels": 16, "embed_dim": 16},
    ],
    ids=["centerline_vec", "graph_vec"],
)
def test_line_models_onnx_export(tmp_path, cfg):
    pytest.importorskip("onnxruntime")
    model = build_model(cfg)
    out_path = str(tmp_path / f"{cfg['type']}.onnx")
    meta = export_onnx(model, out_path, tile_size=64, batch_size=1, verify=True, atol=1e-3, rtol=1e-3)
    assert meta["max_abs_error"] < 1e-3
    assert meta["task_type"] == "line"
    assert (tmp_path / f"{cfg['type']}.onnx.json").exists()


# --------------------------------------------------------------------------- #
# YAML configs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "filename,model_cls,encoder_cls",
    [
        ("centerline_spacenet.yaml", CenterlineVec, CenterlineEncoder),
        ("graphvec_cityscale.yaml", GraphVec, GraphEncoder),
    ],
)
def test_line_configs_load_and_build(filename, model_cls, encoder_cls):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "line" / filename
    cfg = load_config(str(cfg_path))
    for section in ("model", "data", "encoder", "train", "infer"):
        assert section in cfg
    model = build_model(cfg.model.to_dict())
    assert isinstance(model, model_cls)
    encoder = build_encoder(cfg.encoder.to_dict())
    assert isinstance(encoder, encoder_cls)
    assert cfg.encoder.type == model.default_encoder
