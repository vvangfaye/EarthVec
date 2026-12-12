"""Tests for the HiSup port (AFM, encoder, polygonization, model, legacy weights)."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import Polygon

from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.models.polygon.hisup import (
    HiSupEncoder,
    HiSupVectorizer,
    afm_bruteforce,
    afm_offsets,
    compute_afm,
    get_pred_junctions,
    hisup_polygonize,
)
from earthvec.models.polygon.hisup.polygonize import diagonal_to_square, simple_polygon

SQUARE = Polygon([(21.3, 18.7), (70.6, 18.7), (70.6, 66.2), (21.3, 66.2)])
L_SHAPE = Polygon([(16.4, 14.2), (90.3, 14.2), (90.3, 50.6), (54.2, 50.6), (54.2, 101.4), (16.4, 101.4)])
HOLED = Polygon(
    [(10.2, 10.2), (110.5, 10.2), (110.5, 110.5), (10.2, 110.5)],
    [[(42.3, 42.3), (42.3, 78.6), (78.6, 78.6), (78.6, 42.3)]],
)


def _segments(poly: Polygon) -> np.ndarray:
    segs = []
    for ring in [poly.exterior, *poly.interiors]:
        c = np.asarray(ring.coords)[:-1]
        segs.append(np.concatenate([c, np.roll(c, -1, 0)], 1))
    return np.concatenate(segs).astype(np.float32)


# --------------------------------------------------------------------------- #
# AFM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pixel_offset,mode", [(0.0, "official"), (0.5, "official"), (0.0, "linear")])
def test_afm_equals_bruteforce(pixel_offset, mode):
    rng = np.random.default_rng(0)
    lines = np.concatenate([_segments(Polygon([(2, 3), (15, 3), (15, 11), (2, 11)])), rng.uniform(0, 20, (5, 4))])
    lines = lines.astype(np.float32)
    ref, ref_lab = afm_bruteforce(lines, 14, 18, pixel_offset, mode)
    fast, lab = compute_afm(lines, 14, 18, pixel_offset, mode)
    chunked, lab2 = compute_afm(lines, 14, 18, pixel_offset, mode, max_elements=7)
    assert fast.shape == (2, 14, 18) and fast.dtype == np.float32
    np.testing.assert_array_equal(lab, ref_lab)
    np.testing.assert_allclose(fast, ref, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(chunked, fast)
    np.testing.assert_array_equal(lab2, lab)


def test_afm_offsets_are_nearest_projection():
    lines = _segments(L_SHAPE) / 4.0
    h, w = 28, 26
    ax, ay, lab = afm_offsets(lines, h, w, pixel_offset=0.5)
    geom = shapely.MultiLineString([[(l[0], l[1]), (l[2], l[3])] for l in lines])
    ys, xs = np.mgrid[0:h, 0:w]
    pts = shapely.points(xs.ravel() + 0.5, ys.ravel() + 0.5)
    d = shapely.distance(pts, geom).reshape(h, w)
    np.testing.assert_allclose(np.hypot(ax, ay), d, atol=1e-4)
    assert lab.min() >= 0 and lab.max() < len(lines)


def test_afm_empty():
    afm, lab = compute_afm(np.zeros((0, 4)), 8, 8)
    assert afm.shape == (2, 8, 8) and not afm.any() and (lab == -1).all()


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #
def _encode(polys, size=128, stride=4):
    enc = ENCODERS.build({"type": "hisup", "target_stride": stride})
    vc = VectorCollection([PolygonFeature(p) for p in polys])
    return enc.encode(vc, size, size)


def test_encoder_square_tags_and_offsets():
    t = _encode([SQUARE])
    assert t["mask"].shape == (32, 32) and t["jloc"].shape == (32, 32)
    assert t["joff"].shape == (2, 32, 32) and t["afmap"].shape == (2, 32, 32)
    jloc = t["jloc"].numpy()
    assert (jloc == 2).sum() == 4 and (jloc == 1).sum() == 0
    for x, y in np.asarray(SQUARE.exterior.coords)[:-1]:
        xt, yt = x / 4, y / 4
        r, c = int(yt), int(xt)
        assert jloc[r, c] == 2
        assert t["joff"][0, r, c].item() == pytest.approx(xt - c - 0.5, abs=1e-5)
        assert t["joff"][1, r, c].item() == pytest.approx(yt - r - 0.5, abs=1e-5)
    # mask = target pixels whose centre is inside the scaled square
    cols = (np.arange(32) + 0.5) * 4
    inside = ((cols > 21.3) & (cols < 70.6)).sum() * ((cols > 18.7) & (cols < 66.2)).sum()
    assert int(t["mask"].sum()) == inside
    assert t["mask"].dtype == torch.int64 and t["jloc"].dtype == torch.int64


def test_encoder_lshape_convex_concave():
    t = _encode([L_SHAPE])
    jloc = t["jloc"].numpy()
    tags = {}
    for x, y in np.asarray(L_SHAPE.exterior.coords)[:-1]:
        tags[(x, y)] = jloc[int(y / 4), int(x / 4)]
    assert tags[(54.2, 50.6)] == 1  # the reflex corner is concave
    assert sorted(tags.values()) == [1, 2, 2, 2, 2, 2]


def test_encoder_hole_vertices_concave_and_empty():
    t = _encode([HOLED])
    jloc = t["jloc"].numpy()
    assert (jloc == 2).sum() == 4 and (jloc == 1).sum() == 4
    e = HiSupEncoder().encode(VectorCollection(), 64, 64)
    assert not e["mask"].any() and not e["jloc"].any() and not e["afmap"].any()


# --------------------------------------------------------------------------- #
# Polygonization from perfect predictions
# --------------------------------------------------------------------------- #
def _perfect_outputs(t, scale=12.0):
    mask = t["mask"].float()[None]
    mask_logits = torch.stack([-scale * (mask * 2 - 1), scale * (mask * 2 - 1)], 1)
    jl = torch.nn.functional.one_hot(t["jloc"][None], 3).permute(0, 3, 1, 2).float() * scale
    p = (t["joff"][None] + 0.5).clamp(1e-6, 1 - 1e-6)
    return {
        "mask_logits": mask_logits,
        "remask_logits": mask_logits.clone(),
        "jloc_logits": jl,
        "joff": torch.log(p / (1 - p)),
        "afm": t["afmap"][None],
    }


def _check_recovered(pred: Polygon, gt: Polygon, tol: float = 1.0):
    assert pred.is_valid
    assert len(pred.exterior.coords) == len(gt.exterior.coords)
    assert len(pred.interiors) == len(gt.interiors)
    assert pred.hausdorff_distance(gt) < tol
    assert abs(pred.area - gt.area) / gt.area < 0.02


@pytest.mark.parametrize("gt", [SQUARE, L_SHAPE, HOLED], ids=["square", "lshape", "holed"])
def test_polygonize_recovers_shape(gt):
    t = _encode([gt])
    model = HiSupVectorizer(backbone="hrnet_tiny", head_channels=16)
    vcs = model.postprocess(_perfect_outputs(t), {"image": torch.zeros(1, 3, 128, 128)})
    assert len(vcs) == 1 and len(vcs[0]) == 1
    f = vcs[0][0]
    assert f.score > 0.9
    _check_recovered(f.geometry, gt)


def test_polygonize_functions_direct():
    t = _encode([SQUARE, Polygon([(90.2, 90.2), (120.3, 90.2), (120.3, 120.3), (90.2, 120.3)])])
    out = _perfect_outputs(t)
    jl = out["jloc_logits"][0].softmax(0)
    juncs = get_pred_junctions(jl[1:2], jl[2:3], out["joff"][0].sigmoid() - 0.5) * 4.0
    assert juncs.shape == (8, 2)
    import cv2

    prob = cv2.resize(out["remask_logits"][0].softmax(0)[1].numpy(), (128, 128))
    polys = hisup_polygonize(prob, juncs)
    assert len(polys) == 2
    # fallback without junctions: pixel-edge contour, still within ~1 target pixel
    polys2 = hisup_polygonize(prob, np.zeros((0, 2)))
    assert len(polys2) == 2 and all(p.is_valid for p, _ in polys2)
    best = max(polys2, key=lambda ps: ps[0].area)[0]
    assert best.hausdorff_distance(SQUARE) < 4.0
    # inria mode
    polys3 = hisup_polygonize(prob, juncs, mode="inria")
    assert len(polys3) == 2


def test_contour_helpers():
    sq = np.array([[0, 0], [1, 1], [2, 0], [0, 0]])
    d = diagonal_to_square(sq)
    assert (np.abs(np.diff(d, axis=0)).sum(1) <= 1).sum() >= 3
    ring = np.array([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
    s = simple_polygon(ring, 10)
    assert len(s) == 5  # collinear (5, 0) removed, closed ring


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backbone", ["hrnet_tiny", "resnet18"])
def test_model_forward_loss_backward_postprocess(backbone):
    torch.manual_seed(0)
    model = MODELS.build({"type": "hisup", "backbone": backbone, "head_channels": 32, "pretrained": False})
    assert model.default_encoder == "hisup"
    enc = ENCODERS.build({"type": model.default_encoder, "target_stride": 4})
    vcs = [VectorCollection([PolygonFeature(SQUARE)]), VectorCollection([PolygonFeature(L_SHAPE), PolygonFeature(HOLED)])]
    targets = [enc.encode(vc, 128, 128) for vc in vcs]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    batch["image"] = torch.randn(2, 3, 128, 128)
    batch["vectors"] = vcs
    model.train()
    out = model.forward_raw(batch["image"])
    assert list(out) == ["mask_logits", "remask_logits", "jloc_logits", "joff", "afm"]
    assert out["mask_logits"].shape == (2, 2, 32, 32)
    assert out["jloc_logits"].shape == (2, 3, 32, 32)
    assert out["joff"].shape == (2, 2, 32, 32) and out["afm"].shape == (2, 2, 32, 32)
    losses = model.compute_loss(out, batch)
    for k in ("loss_jloc", "loss_joff", "loss_mask", "loss_afm", "loss_remask", "loss"):
        assert k in losses and torch.isfinite(losses[k])
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.eval()
    res = model.predict(batch["image"])
    assert len(res) == 2
    for vc in res:
        assert isinstance(vc, VectorCollection)
        for f in vc:
            assert f.geometry.is_valid and 0.0 <= f.score <= 1.0


def test_model_target_stride_and_channels():
    model = HiSupVectorizer(backbone="resnet18", head_channels=16, target_stride=8, in_channels=4)
    out = model.forward_raw(torch.randn(1, 4, 128, 128))
    assert out["remask_logits"].shape[-2:] == (16, 16)
    t = HiSupEncoder(target_stride=8).encode(VectorCollection([PolygonFeature(SQUARE)]), 128, 128)
    batch = {k: v[None] for k, v in t.items()}
    assert torch.isfinite(model.compute_loss(out, batch)["loss"])


def _to_legacy(state):
    """Inverse of HiSupVectorizer.convert_legacy_state_dict (official key naming)."""
    out = {}
    for k, v in state.items():
        if k.startswith("neck."):
            nk = "backbone." + k[len("neck."):]
        elif k.startswith("joff_head."):
            nk = "backbone.head.heads.0." + k[len("joff_head."):]
        elif k.startswith("head."):
            nk = k[len("head."):]
        else:
            nk = k
        out["module." + nk] = v.clone()
    return {"model": out}


def test_load_legacy_state_dict():
    torch.manual_seed(1)
    src = HiSupVectorizer(backbone="hrnet_tiny", head_channels=32)
    for p in src.parameters():
        p.data.normal_(0, 0.05)
    legacy = _to_legacy(src.state_dict())
    keys = set(legacy["model"])
    for k in (
        "module.backbone.conv1.weight",
        "module.backbone.last_layer.3.weight",
        "module.backbone.head.heads.0.0.weight",
        "module.backbone.head.heads.0.2.bias",
        "module.mask_head.0.weight",
        "module.a2m_att.conv.weight",
        "module.a2j_att.out_conv.1.running_mean",
        "module.jloc_predictor.2.weight",
        "module.refuse_conv.0.weight",
        "module.final_conv.7.weight",
    ):
        assert k in keys, k
    dst = HiSupVectorizer(backbone="hrnet_tiny", head_channels=32)
    missing, unexpected = dst.load_legacy_state_dict(legacy, strict=True)
    assert not missing and not unexpected
    src.eval()
    dst.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        a, b = src.forward_raw(x), dst.forward_raw(x)
    for k in a:
        torch.testing.assert_close(a[k], b[k])


def test_load_checkpoint_detects_legacy(tmp_path):
    src = HiSupVectorizer(backbone="hrnet_tiny", head_channels=16)
    p1, p2 = tmp_path / "legacy.pth", tmp_path / "native.pth"
    torch.save(_to_legacy(src.state_dict()), p1)
    torch.save({"state_dict": src.state_dict()}, p2)
    for p in (p1, p2):
        dst = HiSupVectorizer(backbone="hrnet_tiny", head_channels=16, checkpoint=str(p))
        torch.testing.assert_close(dst.head.final_conv[0].weight, src.head.final_conv[0].weight)


def test_onnx_export_matches():
    ort = pytest.importorskip("onnxruntime")
    import io
    import warnings

    model = HiSupVectorizer(backbone="hrnet_tiny", head_channels=16).eval()
    x = torch.randn(1, 3, 64, 64)
    names = model.onnx_output_names()
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, x, buf, input_names=["image"], output_names=names, opset_version=17, dynamo=False)
    outs = ort.InferenceSession(buf.getvalue()).run(None, {"image": x.numpy()})
    with torch.no_grad():
        ref = model.forward_raw(x)
    for name, o in zip(names, outs):
        np.testing.assert_allclose(o, ref[name].numpy(), atol=1e-4)


def test_configs_load():
    from pathlib import Path

    from earthvec.core.config import load_config

    root = Path(__file__).resolve().parents[1] / "configs" / "polygon"
    for name in ("hisup_crowdai.yaml", "hisup_inria.yaml"):
        cfg = load_config(str(root / name))
        assert cfg["model"]["type"] == "hisup"
        assert cfg["encoder"]["type"] == "hisup"
        assert cfg["encoder"]["target_stride"] == cfg["model"]["target_stride"]
        mcfg = dict(cfg["model"])
        mcfg.update(backbone="hrnet_tiny", head_channels=16, pretrained=False)
        assert isinstance(MODELS.build(mcfg), HiSupVectorizer)


@pytest.mark.parametrize("size", [512, 513])
def test_decode_inverts_encoder_stride_even_with_partial_last_cell(size):
    model = HiSupVectorizer(backbone="resnet18", head_channels=16, target_stride=4, use_remask=False)
    grid = (size + 3) // 4
    jloc = torch.full((1, 3, grid, grid), -20.)
    jloc[:, 0] = 0
    jloc[0, 1, 126, 127] = 20
    joff = torch.zeros(1, 2, grid, grid)
    joff[0, :, 126, 127] = torch.logit(torch.tensor([.25, .75]))
    mask, corners = model.decode({"mask_logits": torch.zeros_like(joff), "jloc_logits": jloc,
                                  "joff": joff}, size, size)[0]
    assert mask.shape == (size, size)
    np.testing.assert_allclose(corners, [[509., 507.]], atol=1e-6)
