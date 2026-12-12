"""CPU mathematical, training, geometry and deployment tests for PolyWorld."""

from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GeoMeta, PolygonFeature, VectorCollection
from earthvec.datasets.encoders import build_encoder
from earthvec.deploy.export_onnx import export_onnx, verify_onnx
from earthvec.metrics.polygon import ciou, n_ratio, polis
from earthvec.models import build_model
from earthvec.models.polygon.polyworld import (
    AttentionalGNN,
    PolyWorldEncoder,
    PolyWorldVectorizer,
    extract_vertices_nms,
    log_sinkhorn,
    permutation_to_polygons,
    sinkhorn,
)

SQUARE = Polygon([(8.25, 9.75), (40.25, 9.75), (40.25, 41.75), (8.25, 41.75)])
L_SHAPE = Polygon([(8.5, 7.25), (53.5, 7.25), (53.5, 27.25), (30.5, 27.25), (30.5, 55.25), (8.5, 55.25)])
SMALL = dict(backbone="resnet18", pretrained=False, decoder_channels=[32, 16, 8], embed_dim=16,
             gnn_layers=2, gnn_heads=4, max_vertices=12, sinkhorn_iters=40)


@pytest.fixture(autouse=True, scope="module")
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _collection(polygons, height=64, width=64):
    return VectorCollection([PolygonFeature(p) for p in polygons], GeoMeta(height=height, width=width))


def _batch(polygons, height=64, width=64):
    encoder = PolyWorldEncoder(max_vertices=12, heatmap_sigma=0)
    targets = [encoder.encode(_collection(ps, height, width), height, width) for ps in polygons]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    batch["image"] = torch.randn(len(targets), 3, height, width)
    return batch


def _assert_grad(module):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 1e-8


@pytest.mark.parametrize("n_valid", [0, 1, 4, 7])
def test_sinkhorn_mask_doubly_stochastic_and_backward(n_valid):
    scores = torch.randn(2, 7, 7, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    # Noncontiguous valid indices expose assumptions about prefix padding.
    mask[:, torch.tensor([0, 2, 5, 6, 1, 3, 4])[:n_valid]] = True
    log_p = log_sinkhorn(scores, n_iters=80, mask=mask)
    p = log_p.exp()
    assert p.dtype == scores.dtype
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 7, dtype=p.dtype), atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(p.sum(-2), torch.ones(2, 7, dtype=p.dtype), atol=1e-7, rtol=1e-7)
    for b in range(2):
        invalid = ~mask[b]
        torch.testing.assert_close(p[b, invalid], torch.eye(7, dtype=p.dtype)[invalid])
        torch.testing.assert_close(p[b, :, invalid], torch.eye(7, dtype=p.dtype)[:, invalid])
    (p * torch.randn_like(p)).sum().backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.count_nonzero(scores.grad[~(mask[..., None] & mask[:, None])]) == 0
    if n_valid > 1:
        assert scores.grad.abs().sum() > 0


def test_sinkhorn_unmasked_gradcheck_and_extreme_padding():
    scores = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: sinkhorn(x, n_iters=40), (scores,))
    extreme = torch.full((1, 3, 3), -2e6, requires_grad=True)
    p = sinkhorn(extreme, mask=torch.tensor([[True, False, False]]))
    torch.testing.assert_close(p, torch.eye(3)[None])
    p.sum().backward()
    assert torch.isfinite(extreme.grad).all()
    assert log_sinkhorn(torch.empty(0, 0)).shape == (0, 0)
    with pytest.raises(ValueError, match="square"):
        log_sinkhorn(torch.zeros(2, 3))


@pytest.mark.parametrize("n_valid", [0, 1, 4])
def test_gnn_masked_targets_finite_backward_and_padding_invariance(n_valid):
    gnn = AttentionalGNN(16, num_layers=2)
    features = torch.randn(2, 6, 16, requires_grad=True)
    coords = torch.randn(2, 6, 2, requires_grad=True)
    valid = torch.arange(6)[None].expand(2, -1) < n_valid
    out = gnn(features, coords, valid)
    changed = gnn(torch.where(valid[..., None], features, features + 1000),
                  torch.where(valid[..., None], coords, coords - 1000), valid)
    for key in out:
        assert torch.isfinite(out[key]).all()
        torch.testing.assert_close(out[key], changed[key])
    for key in ("delta_xy", "src_desc", "dst_desc"):
        assert torch.count_nonzero(out[key][~valid]) == 0
    p = sinkhorn(out["scores"], mask=valid)
    (out["delta_xy"].square().sum() + (p * torch.randn_like(p)).sum()).backward()
    assert torch.isfinite(features.grad).all() and torch.isfinite(coords.grad).all()
    assert torch.count_nonzero(features.grad[~valid]) == 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in gnn.parameters())
    if n_valid > 1:
        _assert_grad(gnn.src_proj)
        _assert_grad(gnn.dst_proj)
        _assert_grad(gnn.offset_head)
    assert gnn(torch.empty(1, 0, 16), torch.empty(1, 0, 2))["scores"].shape == (1, 0, 0)


@pytest.mark.parametrize("poly", [SQUARE, L_SHAPE], ids=["square", "l"])
def test_encoder_pixel_offsets_and_exact_directed_cycle(poly):
    encoder = ENCODERS.build({"type": "polyworld", "max_vertices": 12, "heatmap_sigma": 0})
    targets = encoder.encode(_collection([poly], 65, 67), 65, 67)
    n = len(poly.exterior.coords) - 1
    assert targets["vertex_heatmap"].shape == (1, 17, 17)
    assert targets["vertex_heatmap"].sum() == n and targets["gt_valid"].sum() == n
    gt_vertices = targets["gt_vertices"][:n].numpy()
    for x, y in gt_vertices:
        r, c = int(y // 4), int(x // 4)
        assert targets["vertex_offset"][0, r, c] == pytest.approx(x / 4 - c - 0.5)
        assert targets["vertex_offset"][1, r, c] == pytest.approx(y / 4 - r - 0.5)
    detected, scores = extract_vertices_nms(targets["vertex_heatmap"], targets["vertex_offset"], stride=4)
    assert len(detected) == n
    np.testing.assert_allclose(np.sort(detected, axis=0), np.sort(gt_vertices, axis=0), atol=1e-6)
    # Shuffle slots so extraction must follow directed links, not coordinate/index order.
    order = np.random.default_rng(3).permutation(12)
    vertices = targets["gt_vertices"].numpy()[order]
    perm = torch.nn.functional.one_hot(targets["gt_perm"], 12).numpy()[order][:, order]
    polygons = permutation_to_polygons(vertices, perm, np.ones(12))
    assert len(polygons) == 1
    recovered, score, corners = polygons[0]
    assert recovered.equals(poly) and recovered.area == pytest.approx(poly.area, abs=1e-6)
    assert recovered.hausdorff_distance(poly) < 1e-6
    assert len(recovered.exterior.coords) == n + 1 and len(corners) == n and score == 1
    assert ciou([recovered], [poly])["ciou"] == pytest.approx(1.0)
    assert n_ratio([recovered], [poly]) == pytest.approx(1.0)
    assert polis([recovered], [poly]) < 1e-6


def test_cycles_multiple_polygons_tails_selfloops_and_empty():
    vertices = np.concatenate([np.asarray(SQUARE.exterior.coords)[:-1], np.asarray(L_SHAPE.exterior.coords)[:-1], [[0, 0]]])
    links = [1, 2, 3, 0, 5, 6, 7, 8, 9, 4, 0]  # tail enters square; must not become a corner
    polygons = permutation_to_polygons(vertices, np.eye(11)[links])
    assert len(polygons) == 2 and all(p.is_valid for p, _, _ in polygons)
    assert {p.area for p, _, _ in polygons} == {SQUARE.area, L_SHAPE.area}
    assert permutation_to_polygons(vertices, np.eye(11)) == []
    assert permutation_to_polygons(np.zeros((0, 2)), np.zeros((0, 0))) == []
    assert extract_vertices_nms(torch.zeros(8, 8), torch.zeros(2, 8, 8))[0].shape == (0, 2)
    empty = PolyWorldEncoder(max_vertices=12).encode(VectorCollection(), 64, 64)
    assert all(not value.any() for key, value in empty.items() if key != "gt_perm")
    torch.testing.assert_close(empty["gt_perm"], torch.arange(12))


def test_match_sampling_uses_stride_not_stretched_image_extent():
    model = PolyWorldVectorizer(**SMALL).eval()
    embed = torch.arange(17 * 17).reshape(1, 1, 17, 17).float().expand(1, 16, 17, 17)
    coords = torch.tensor([[[62.0, 58.0], [66.0, 62.0]]])
    captured = []
    handle = model.gnn.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    model.match_vertices(embed, coords, image_size=(65, 67))
    handle.remove()
    torch.testing.assert_close(captured[0][0, :, 0], torch.tensor([14 * 17 + 15, 15 * 17 + 16]).float())


@pytest.mark.parametrize("poly", [SQUARE, L_SHAPE, Polygon([(0, 0), (64, 0), (64, 64), (0, 64)])])
def test_postprocess_exact_coordinates_on_odd_images(monkeypatch, poly):
    model = PolyWorldVectorizer(**SMALL).eval()
    t = PolyWorldEncoder(max_vertices=12, heatmap_sigma=0).encode(_collection([poly], 65, 67), 65, 67)
    original = t["gt_vertices"][:int(t["gt_valid"].sum())].numpy()

    def exact_match(vertex_embed, coords, valid_mask=None, image_size=None):
        nearest = np.linalg.norm(coords[0].numpy()[:, None] - original[None], axis=-1).argmin(1)
        np.testing.assert_allclose(coords[0].numpy(), original[nearest], atol=1e-6)
        next_original = (nearest + 1) % len(original)
        links = (nearest[None] == next_original[:, None]).argmax(1)
        p = torch.eye(len(original))[links][None]
        return {"refined_coords": coords, "perm": p}

    monkeypatch.setattr(model, "match_vertices", exact_match)
    outputs = {"vertex_logits": (t["vertex_heatmap"][None] * 2 - 1) * 12,
               "vertex_offset": t["vertex_offset"][None], "vertex_embed": torch.zeros(1, 16, 17, 17),
               "seg_logits": torch.zeros(1, 2, 65, 67)}
    result = model.postprocess(outputs)
    assert len(result) == 1 and len(result[0]) == 1
    assert result[0][0].geometry.equals(poly)
    assert result[0].meta.height == 65 and result[0].meta.width == 67


@pytest.mark.parametrize("height,width", [(64, 64), (65, 67)])
def test_forward_loss_backward_actual_graph_head_gradients_and_postprocess(height, width):
    model = MODELS.build({"type": "polyworld", **SMALL})
    batch = _batch([[SQUARE], [L_SHAPE]], height, width)
    outputs = model.forward_raw(batch["image"])
    assert outputs["vertex_logits"].shape == (2, 1, (height + 3) // 4, (width + 3) // 4)
    assert outputs["vertex_embed"].shape[1] == 16
    assert outputs["seg_logits"].shape == (2, 2, height, width)
    assert outputs["vertex_offset"].abs().max() <= 0.5
    losses = model.compute_loss(outputs, batch)
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert all(losses[k] > 0 for k in ("loss_vertex", "loss_offset", "loss_seg", "loss_perm", "loss_refine"))
    torch.testing.assert_close(losses["loss"], sum(losses[f"loss_{k}"] * w for k, w in model.criterion.loss_weights.items()))
    losses["loss"].backward()
    for module in (model.vertex_head, model.offset_head, model.seg_head, model.embed_head, model.backbone,
                   model.gnn.src_proj, model.gnn.dst_proj, model.gnn.offset_head, model.gnn.layers[0].q_proj):
        _assert_grad(module)
    model.eval()
    result = model.postprocess({k: v.detach() for k, v in outputs.items()}, batch)
    assert len(result) == 2 and all(isinstance(vc, VectorCollection) for vc in result)
    assert all(f.geometry.is_valid and 0 <= f.score <= 1 for vc in result for f in vc)


@pytest.mark.parametrize("n_valid", [0, 1])
def test_loss_padded_sentinel_targets_zero_one_valid_backward(n_valid):
    model = PolyWorldVectorizer(**SMALL)
    batch = _batch([[]])
    batch["gt_perm"].fill_(-1)
    if n_valid:
        batch["gt_valid"][0, 0] = 1
        batch["gt_vertices"][0, 0] = torch.tensor([10.5, 12.25])
        batch["gt_perm"][0, 0] = 0
    outputs = model.forward_raw(batch["image"])
    losses = model.compute_loss(outputs, batch)
    assert all(torch.isfinite(value) for value in losses.values())
    assert losses["loss_perm"] == 0
    losses["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if not n_valid:
        assert losses["loss_refine"] == 0
        assert model.gnn.src_proj.weight.grad is not None


def test_onnx_export_parity(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = PolyWorldVectorizer(**SMALL)
    path = str(tmp_path / "polyworld.onnx")
    metadata = export_onnx(model, path, tile_size=64, verify=True, dynamic_size=True)
    assert metadata["max_abs_error"] < 1e-3
    assert verify_onnx(path, model, torch.randn(2, 3, 65, 67), metadata["output_names"]) < 1e-3
    assert metadata["task_type"] == "polygon"
    assert metadata["output_names"] == ["vertex_logits", "vertex_offset", "seg_logits", "vertex_embed"]


def test_config_load_and_build_offline():
    path = Path(__file__).resolve().parents[1] / "configs/polygon/polyworld_crowdai.yaml"
    cfg = load_config(str(path))
    assert all(section in cfg for section in ("model", "encoder", "data", "train", "infer"))
    assert cfg.model.pretrained is False
    model = build_model(cfg.model.to_dict())
    encoder = build_encoder(cfg.encoder.to_dict())
    assert isinstance(model, PolyWorldVectorizer) and isinstance(encoder, PolyWorldEncoder)
    assert encoder.target_stride == model.target_stride and encoder.max_vertices == model.max_vertices
    assert cfg.encoder.type == model.default_encoder
    outputs = model.eval().forward_raw(torch.randn(1, 3, 64, 64))
    assert outputs["vertex_logits"].shape == (1, 1, 16, 16)


def test_encoder_stride_cell_conflict_is_resolved_before_allocating_cycles():
    ring = Polygon([(1, 1), (2, 1), (17, 1), (17, 17), (1, 17)])
    small = Polygon([(17, 17), (25, 17), (25, 25), (17, 25)])
    enc = PolyWorldEncoder(target_stride=4, max_vertices=7, heatmap_sigma=0)
    t = enc.encode_numpy([small, ring], 32, 32)
    assert t["gt_valid"].sum() == t["vertex_mask"].sum() == t["vertex_heatmap"].sum() == 7
    np.testing.assert_array_equal(t["gt_perm"], [1, 2, 3, 0, 5, 6, 4])
    np.testing.assert_array_equal(t["gt_vertices"][0], [1, 1])
    for x, y in t["gt_vertices"]:
        c, r = int(x // 4), int(y // 4)
        np.testing.assert_allclose(([c, r] + t["vertex_offset"][:, r, c] + .5) * 4, [x, y])
    collapsed = enc.encode_numpy([Polygon([(0, 0), (1, 0), (0, 1)])], 32, 32)
    assert not collapsed["vertex_mask"].any() and not collapsed["gt_valid"].any()


@pytest.mark.parametrize("ignore_all", [False, True])
def test_binary_segmentation_ignore_has_zero_gradient(ignore_all):
    from earthvec.models.polygon.polyworld import PolyWorldLoss
    from earthvec.models.polygon.seg_baseline import SegPolygonVectorizer

    mask = torch.tensor([[[-1, 0], [4, -1]]])
    if ignore_all:
        mask.fill_(-1)
    logits = torch.randn(1, 2, 2, 2, requires_grad=True)
    seg = SegPolygonVectorizer(backbone="resnet18")
    losses = seg.compute_loss({"seg_logits": logits}, {"mask": mask})
    batch = _batch([[]])
    batch["mask"] = mask
    match = {"log_perm": torch.zeros(1, 12, 12), "refined_coords": batch["gt_vertices"]}
    out = {"seg_logits": logits, "vertex_logits": torch.zeros_like(batch["vertex_heatmap"])}
    aux = PolyWorldLoss()(out, match, batch)["loss_seg"]
    torch.testing.assert_close(aux, losses["loss_ce"])
    for term in [aux, losses["loss_ce"], losses["loss_dice"]]:
        assert torch.isfinite(term)
        grad, = torch.autograd.grad(term, logits, retain_graph=True)
        assert (grad.permute(0, 2, 3, 1)[mask == -1] == 0).all()
        if ignore_all:
            assert term == 0
        else:
            assert grad[0, 1, 1, 0] < 0 and grad[0, 1, 0, 1] > 0


def test_hungarian_recovers_closed_cycle_despite_competing_row_maxima():
    # Doubly stochastic. Rows 0 and 2 both prefer column 1, but 2 -> 0
    # yields the global optimum (0 -> 1 -> 2 -> 0).
    matrix = np.array([[.25, .55, .20], [.36, .01, .63], [.39, .44, .17]])
    vertices = np.array([[0., 0.], [10., 0.], [0., 10.]])
    assert not permutation_to_polygons(vertices, matrix, decode_mode="argmax")
    polygons = permutation_to_polygons(vertices, matrix)
    assert len(polygons) == 1 and polygons[0][0].area == 50
    assert polygons[0][1] == pytest.approx((.55 + .63 + .39) / 3)


def test_polyworld_paper_backbone_full_resolution():
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/polygon/polyworld_crowdai_paper.yaml"))
    model = build_model(cfg.model.to_dict()).eval()
    assert sum(p.numel() for p in model.backbone.parameters()) == 39_091_328
    assert model.backbone.strides == [1] and model.backbone.out_channels == [64]
    assert model.decode_mode == "hungarian" and model.max_vertices == cfg.encoder.max_vertices == 256
    with torch.no_grad():
        out = model(torch.randn(1, 3, 33, 49))
    assert out["vertex_embed"].shape == (1, 64, 33, 49)
    assert out["vertex_logits"].shape == (1, 1, 33, 49)


PAPER_SMALL = dict(backbone="r2unet_small", target_stride=1, embed_dim=8, gnn_layers=2,
                   max_vertices=12, sinkhorn_iters=10)


def test_polyworld_paper_backward_regularization_and_padding():
    model = PolyWorldVectorizer(**PAPER_SMALL, loss_weights={"angle": 1., "smooth": .5})
    enc = PolyWorldEncoder(target_stride=1, max_vertices=12)
    targets = [enc.encode(_collection(ps), 64, 64) for ps in [[SQUARE], []]]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    out = model(torch.randn(2, 3, 64, 64))
    losses = model.compute_loss(out, batch)
    assert losses["loss_angle"] > 0 and losses["loss_smooth"] > 0
    losses["loss"].backward()
    for module in [model.backbone, model.vertex_head, model.matching]:
        _assert_grad(module)
    model.eval()
    match = model.match_vertices(out["vertex_embed"], batch["gt_vertices"], batch["gt_valid"])
    torch.testing.assert_close(match["perm"][1], torch.eye(12))
    short = model.match_vertices(out["vertex_embed"][:1], batch["gt_vertices"][:1, :4])
    torch.testing.assert_close(short["perm"][0], match["perm"][0, :4, :4])


def test_polyworld_official_three_files_and_strict_shapes(tmp_path):
    model = PolyWorldVectorizer(**PAPER_SMALL).eval()
    modules = {"polyworld_backbone": model.backbone, "polyworld_seg_head": model.vertex_head,
               "polyworld_matching": model.matching}
    for filename, module in modules.items():
        prefix = "module.conv." if filename == "polyworld_seg_head" else "module."
        state = {prefix + key: value for key, value in module.state_dict().items()}
        torch.save({"state_dict": state}, tmp_path / filename)
    restored = PolyWorldVectorizer.from_official(tmp_path, **PAPER_SMALL)
    torch.testing.assert_close(model.state_dict(), restored.state_dict())
    assert "matching.gnn.layers.0.attn.proj.2.weight" in restored.state_dict()
    assert "backbone.Up_RRCNN5.RCNN.1.conv.0.weight" in restored.state_dict()
    assert "matching.scorenet2.conv4.weight" in restored.state_dict()
    state["module.scorenet2.conv4.weight"] = torch.zeros(2, 64, 1, 1)
    torch.save(state, tmp_path / "polyworld_matching")
    with pytest.raises(RuntimeError, match="size mismatch"):
        PolyWorldVectorizer.from_official(tmp_path, **PAPER_SMALL)


def test_partial_cell_ignore_masks_detection_and_offset_supervision():
    from earthvec.models.polygon.polyworld import PolyWorldLoss

    batch = _batch([[]], height=65, width=67)
    batch["mask"][0, 64, 66] = -1
    batch["vertex_mask"].fill_(1)
    outputs = {"vertex_logits": torch.ones_like(batch["vertex_heatmap"], requires_grad=True),
               "vertex_offset": torch.ones_like(batch["vertex_offset"], requires_grad=True)}
    match = {"log_perm": torch.zeros(1, 12, 12), "refined_coords": batch["gt_vertices"]}
    loss = PolyWorldLoss(target_stride=4)(outputs, match, batch)["loss"]
    loss.backward()
    for prediction in outputs.values():
        assert prediction.grad[..., -1, -1].count_nonzero() == 0
        assert prediction.grad[..., -2, -2].abs().min() > 0
