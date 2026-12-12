"""Offline SAM-Road regression tests with synthetic Meta and Lightning checkpoints."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from earthvec.core.config import load_config
from earthvec.core.structures import GraphFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx, verify_onnx
from earthvec.models import build_model
from earthvec.models.backbones import build_backbone
from earthvec.models.line.sam_road import SAMRoadEncoder, SAMRoadVectorizer

SMALL = dict(type="sam_vit_b", embed_dim=32, depth=2, num_heads=4, window_size=4, global_attn_indexes=[1], out_chans=16)


def _model(side=64, **kwargs):
    return SAMRoadVectorizer(architecture="official", backbone=SMALL, image_size=side, **kwargs)


def _random_positions(model):
    with torch.no_grad():
        for k, p in model.named_parameters():
            if "pos_" in k:
                p.normal_(std=0.04)


def test_meta_vit_b_key_layout():
    model = build_backbone("sam_vit_b").eval()
    assert sum(p.numel() for p in model.parameters()) == 89670912
    assert model.pos_embed.shape == (1, 64, 64, 768)
    assert model.patch_embed.proj.weight.shape == (768, 3, 16, 16)
    assert model.strides == [16] and model.out_channels == [256]
    assert len(model.blocks) == 12
    for i, block in enumerate(model.blocks):
        assert block.attn.qkv.weight.shape == (2304, 768)
        assert block.mlp.lin1.weight.shape == (3072, 768)
        assert block.attn.rel_pos_h.shape == ((127 if i in (2, 5, 8, 11) else 27), 64)
    with torch.no_grad():
        assert model(torch.randn(1, 3, 33, 65))[0].shape == (1, 256, 3, 5)


@pytest.mark.parametrize("side", [256, 512])
@pytest.mark.parametrize("mode", ["bicubic", "bilinear"])
def test_meta_strict_interpolation(tmp_path, side, mode):
    source = _model(1024).image_encoder
    _random_positions(source)
    state = {"module.image_encoder." + k: v for k, v in source.state_dict().items()}
    state["module.prompt_encoder.no_mask_embed.weight"] = torch.randn(1, 256)
    path = tmp_path / "meta.pth"
    torch.save(state, path)
    model = _model(side)
    result = model.load_sam_backbone(path, **({} if mode == "bicubic" else {"interpolation": mode}))
    assert not result.missing_keys and not result.unexpected_keys
    grid = side // 16
    for k, p in model.image_encoder.state_dict().items():
        v = source.state_dict()[k]
        if k == "pos_embed":
            v = F.interpolate(v.permute(0, 3, 1, 2), size=(grid, grid), mode=mode, align_corners=False).permute(
                0, 2, 3, 1
            )
        elif k.startswith("blocks.1.attn.rel_pos_"):
            v = F.interpolate(v[None, None], size=(2 * grid - 1, 8), mode=mode, align_corners=False)[0, 0]
        assert torch.equal(p, v), k
    state["module.image_encoder.blocks.1.attn.rel_pos_w"] = torch.randn(126, 8)
    with pytest.raises(RuntimeError, match="rel_pos_w"):
        model.load_sam_backbone(state)
    del state["module.image_encoder.blocks.1.attn.rel_pos_w"]
    with pytest.raises(RuntimeError, match="rel_pos_w"):
        model.load_sam_backbone(state)


def test_full_checkpoint_strict_offline_roundtrip(tmp_path):
    reference = _model().eval()
    _random_positions(reference)
    state = {"model.module." + k: v for k, v in reference.state_dict().items()}
    path = tmp_path / "road.ckpt"
    torch.save({"state_dict": state, "epoch": 3}, path)
    model = SAMRoadVectorizer.from_official(path, backbone=SMALL).eval()
    assert model.image_size == 64
    x = torch.randn(2, 3, 64, 64)
    points = torch.rand(2, 5, 2) * 64
    pairs = torch.randint(5, (2, 3, 4, 2))
    valid = torch.ones(2, 3, 4, dtype=torch.bool)
    valid[0, 0] = False
    valid[1, 1, 2:] = False
    with torch.no_grad():
        feat = reference.image_encoder(x)
        masks = reference.map_decoder(feat)
        sampler = (
            F.grid_sample(feat, (points / 64 * 2 - 1).unsqueeze(2), align_corners=False).squeeze(-1).transpose(1, 2)
        )
        expected = reference.topo_net(points, sampler, pairs, valid)[0]
        out = model.forward_raw(x)
        assert torch.equal(out["image_embed"], feat)
        assert torch.equal(out["keypoint_logits"], masks[:, :1])
        assert torch.equal(out["road_logits"], masks[:, 1:])
        sampled = model.bilinear_sampler(out["image_embed"], points)
        actual = model.topo_net(points, sampled, pairs, valid)[0]
        assert torch.equal(actual, expected) and torch.isfinite(actual).all()
    for key in ("map_decoder.7.bias", "topo_net.output_proj.weight", "image_encoder.blocks.1.mlp.lin2.weight"):
        bad = state.copy()
        del bad["model.module." + key]
        with pytest.raises(RuntimeError, match=key):
            SAMRoadVectorizer.from_official(bad, backbone=SMALL)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        SAMRoadVectorizer.from_official({**state, "extra": torch.tensor(1)}, backbone=SMALL)
    with pytest.raises(RuntimeError, match="size mismatch"):
        SAMRoadVectorizer.from_official({**state, "model.module.map_decoder.7.bias": torch.ones(3)}, backbone=SMALL)


def test_crop_and_sampler_use_padded_patch_extent():
    model = _model().eval()
    x = torch.randn(1, 3, 65, 79)
    with torch.no_grad():
        raw = model.forward_raw(x)
        padded = model.forward_raw(F.pad(x, (0, 1, 0, 15)))
    assert torch.equal(raw["image_embed"], padded["image_embed"])
    for key in ("keypoint_logits", "road_logits"):
        assert torch.equal(raw[key], padded[key][:, :, :65, :79])
    feat = torch.arange(25, dtype=torch.float).view(1, 1, 5, 5)
    points = torch.tensor([[[8.0, 8.0], [72.0, 56.0]]])
    torch.testing.assert_close(model.bilinear_sampler(feat, points), torch.tensor([[[0.0], [19.0]]]))


def test_train_and_inference_share_neighbors():
    model = _model().eval()
    nodes = torch.tensor([[0.0, 0.0], [64.0, 0.0], [0.0, 65.0], [180.0, 180.0]])
    adjacency = torch.ones(4, 4, dtype=torch.bool)
    features = torch.randn(16, 12, 12)
    with torch.no_grad():
        train = model.score_neighbors(features, nodes, (192, 192), adjacency)
        infer = model.score_neighbors(features, nodes, (192, 192))
        for a, b in zip(train, infer):
            assert torch.equal(a, b)
        assert train[1].sum() == 2
        assert train[0][train[1]].tolist() == [1, 0]
        assert torch.isfinite(train[2]).all()
        _, mask, _ = model.score_neighbors(features, torch.rand(30, 2) * 20, (192, 192))
        assert mask.shape == (30, 16) and mask.all()
        for n in (0, 1):
            assert model.score_neighbors(features, nodes[:n], (192, 192))[2].shape == (n, 0)


def test_official_mask_and_topology_gradients():
    nodes = np.array([[5, 32], [30, 32], [55, 32]], float)
    target = SAMRoadEncoder(architecture="official", node_spacing=0).encode(
        VectorCollection([GraphFeature(nodes, np.array([[0, 1], [1, 2]]))]), 64, 64
    )
    assert target["keypoint_heatmap"][0, 32, 30] == 0
    assert target["road_mask"][0, 32, 30] == 1
    model = _model()
    outputs = model.forward_raw(torch.randn(1, 3, 64, 64))
    losses = model.compute_loss(outputs, {k: v[None] for k, v in target.items()})
    torch.testing.assert_close(
        losses["loss"], (losses["loss_road"] + losses["loss_keypoint"]) / 2 + losses["loss_topology"]
    )
    losses["loss"].backward()
    for p in (
        model.image_encoder.patch_embed.proj.weight,
        model.image_encoder.blocks[1].attn.rel_pos_w,
        model.map_decoder[-1].weight,
        model.topo_net.output_proj.weight,
    ):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_official_road_nms_and_empty_graph():
    model = _model(edge_threshold=0.0).eval()
    raw = {
        "image_embed": torch.zeros(1, 16, 4, 4),
        "road_logits": torch.full((1, 1, 64, 64), -12.0),
        "keypoint_logits": torch.full((1, 1, 64, 64), -12.0),
    }
    assert not model.postprocess(raw)[0].features
    raw["keypoint_logits"][0, 0, 8, 8] = 5.0
    raw["road_logits"][0, 0, 8, [10, 36, 39]] = 10.0
    graph = model.postprocess(raw)[0].features[0]
    np.testing.assert_array_equal(graph.nodes, [[8.5, 8.5], [36.5, 8.5]])


@pytest.mark.parametrize("city,side,count", [("cityscale", 512, 87816547), ("spacenet", 256, 87210339)])
def test_sam_paper_config(city, side, count):
    cfg = load_config(str(Path(__file__).parents[1] / f"configs/line/sam_road_{city}_paper.yaml"))
    model = build_model(cfg.model.to_dict())
    assert build_encoder(cfg.encoder.to_dict()).architecture == model.architecture == "official"
    assert model.image_size == cfg.data.tile_size == cfg.infer.tile_size == side
    assert model.neighbor_radius == 64 and model.max_neighbors == 16
    assert sum(p.numel() for p in model.parameters()) == count


def test_relative_index_is_nonpersistent_and_exact():
    from earthvec.models.backbones.sam_vit import _relative

    model = _model().eval()
    _random_positions(model)
    assert not any("rel_pos_index" in name for name in model.state_dict())
    for block in model.image_encoder.blocks:
        attn = block.attn
        table = attn.rel_pos_h
        side = (len(table) + 1) // 2
        for length in (side, side - 1, side + 2):
            resized = table
            if length != side:
                resized = F.interpolate(table.T[None], size=2 * length - 1, mode="linear", align_corners=False)[0].T
            axis = torch.arange(length)
            expected = resized[axis[:, None] - axis[None, :] + length - 1]
            assert torch.equal(_relative(table, length, attn.rel_pos_index), expected)


def test_official_map_decoder_onnx_fixed_no_range(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _model().eval()
    _random_positions(model)
    path = str(tmp_path / "fixed.onnx")
    meta = export_onnx(model, path, tile_size=64, opset=17, verify=True)
    assert all(node.op_type != "Range" for node in onnx.load(path).graph.node)
    verify_onnx(path, model, torch.randn(2, 3, 64, 64), meta["output_names"])


def test_official_map_decoder_onnx_dynamic(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _model().eval()
    _random_positions(model)
    path = str(tmp_path / "sam.onnx")
    meta = export_onnx(model, path, tile_size=64, opset=17, dynamic_size=True, verify=True)
    assert meta["output_names"] == ["keypoint_logits", "road_logits", "image_embed"]
    verify_onnx(path, model, torch.randn(2, 3, 65, 79), meta["output_names"])
    verify_onnx(path, model, torch.randn(1, 3, 47, 89), meta["output_names"])
