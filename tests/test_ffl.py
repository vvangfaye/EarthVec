"""Tests for Frame Field Learning (math, encoder, polygonizers, model, ONNX, configs)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from shapely import affinity
from shapely.geometry import Polygon, box

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS, POSTPROCESSORS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.deploy import export_onnx
from earthvec.models import build_model
from earthvec.models.polygon.ffl import (
    FFLEncoder,
    FFLPolygonizer,
    FFLVectorizer,
    angles_to_c0c2,
    c0c2_to_uv,
    framefield_align_error,
    polygonize_acm,
    polygonize_asm,
    polygonize_simple,
    uv_to_c0c2,
)
from earthvec.models.polygon.ffl.frame_field import (
    angle_to_complex,
    c0c2_to_uv_numpy,
    compute_closest_in_uv,
    detect_corners,
)


def _poly_iou(a: Polygon, b: Polygon) -> float:
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0


def _angle_mod_pi_diff(a: float, b: float) -> float:
    """Smallest angular difference modulo pi."""
    d = abs((a - b) % math.pi)
    return min(d, math.pi - d)


def _synthetic_scene(poly: Polygon, size: int = 96):
    """Build clean seg (interior/edge/vertex) and exact orthogonal (c0, c2) crossfield."""
    enc = FFLEncoder(antialiasing=True, return_distances=False, return_sizes=False)
    targets = enc.encode(VectorCollection([PolygonFeature(poly)]), size, size)
    seg = targets["gt_seg"].numpy()
    coords = np.asarray(poly.exterior.coords)
    d = coords[1] - coords[0]  # (dx=d_col, dy=d_row)
    theta = math.atan2(d[0], d[1])  # "ij" convention: arg(d_row + i d_col)
    cf = angles_to_c0c2(torch.full((size, size), theta, dtype=torch.float32), dim=0).numpy()
    return seg, cf


# --------------------------------------------------------------------------- #
# 1. Frame field math
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "theta_u,theta_v",
    [
        (0.0, None),
        (math.pi / 6, None),
        (-0.4, None),
        (0.25, 0.25 + math.pi / 3),  # non-orthogonal
        (1.1, 2.5),  # non-orthogonal
    ],
)
def test_frame_field_align_error_and_uv_recovery(theta_u, theta_v):
    tu = torch.tensor([theta_u], dtype=torch.float64)
    tv_val = theta_u + math.pi / 2 if theta_v is None else theta_v
    tv = torch.tensor([tv_val], dtype=torch.float64)

    u = angle_to_complex(tu, complex_dim=-1)
    v = angle_to_complex(tv, complex_dim=-1)
    c0, c2 = uv_to_c0c2(u, v, complex_dim=-1)

    # angles_to_c0c2 matches uv_to_c0c2
    c0c2 = angles_to_c0c2(tu, None if theta_v is None else tv, dim=-1)
    torch.testing.assert_close(c0c2[..., :2], c0, atol=1e-12, rtol=0)
    torch.testing.assert_close(c0c2[..., 2:], c2, atol=1e-12, rtol=0)

    # Alignment error is ~0 for u, v, -u, -v
    for z in (u, -u, v, -v):
        err = framefield_align_error(c0, c2, z, complex_dim=-1)
        assert float(err.item()) < 1e-12

    # When orthogonal, perpendiculars +/- i*u also have ~0 error; 45 deg bisector has error == 4
    if theta_v is None:
        u_perp = torch.stack([-u[..., 1], u[..., 0]], dim=-1)
        for z in (u_perp, -u_perp):
            assert float(framefield_align_error(c0, c2, z, complex_dim=-1).item()) < 1e-12
        bisector = angle_to_complex(tu + math.pi / 4, complex_dim=-1)
        assert float(framefield_align_error(c0, c2, bisector, complex_dim=-1).item()) == pytest.approx(4.0, abs=1e-10)
    else:
        mid = angle_to_complex(torch.tensor([(theta_u + tv_val) / 2], dtype=torch.float64), complex_dim=-1)
        assert float(framefield_align_error(c0, c2, mid, complex_dim=-1).item()) > 1e-3

    # c0c2_to_uv recovers {+-u, +-v} modulo sign and ordering
    uv_rec = c0c2_to_uv(c0c2, dim=-1)[0]  # (2, 2)
    r0, r1 = uv_rec[0], uv_rec[1]
    u0, v0 = u[0], v[0]
    same_order = (
        min((r0 - u0).norm().item(), (r0 + u0).norm().item()) < 1e-6
        and min((r1 - v0).norm().item(), (r1 + v0).norm().item()) < 1e-6
    )
    swapped = (
        min((r0 - v0).norm().item(), (r0 + v0).norm().item()) < 1e-6
        and min((r1 - u0).norm().item(), (r1 + u0).norm().item()) < 1e-6
    )
    assert same_order or swapped


def test_c0c2_to_uv_spatial_and_corner_detection():
    # Spatial [B, 4, H, W] layout and numpy equivalence
    angles = torch.linspace(0.0, math.pi, 16, dtype=torch.float64).view(1, 4, 4)
    c0c2 = angles_to_c0c2(angles, dim=1)
    assert c0c2.shape == (1, 4, 4, 4)
    uv = c0c2_to_uv(c0c2, dim=1)
    assert uv.shape == (1, 2, 2, 4, 4)
    u_np, v_np = c0c2_to_uv_numpy(c0c2[0].numpy())
    assert u_np.shape == (4, 4) and v_np.shape == (4, 4)
    np.testing.assert_allclose(np.abs(u_np), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.abs(v_np), 1.0, atol=1e-6)

    # Non-unit uv angular alignment in compute_closest_in_uv & detect_corners
    uv_unequal = torch.tensor([[[2.0, 0.0], [0.0, 0.2]]])  # u along row (|u|=2), v along col (|v|=0.2)
    dirs = torch.tensor([[0.1, 0.99]])  # almost along col -> should match v (index 1)
    assert int(compute_closest_in_uv(dirs, uv_unequal)[0]) == 1

    sq_ring = np.array([[2.0, 2.0], [2.0, 10.0], [10.0, 10.0], [10.0, 2.0], [2.0, 2.0]])
    u_field = np.full((16, 16), 2.0 + 0.0j)
    v_field = np.full((16, 16), 0.0 + 0.2j)
    cm = detect_corners([sq_ring], u_field, v_field)[0]
    assert cm.tolist() == [True, True, True, True, True]


# --------------------------------------------------------------------------- #
# 2. FFLEncoder
# --------------------------------------------------------------------------- #
def test_ffl_encoder_square_and_rotated():
    assert "ffl" in ENCODERS
    enc = ENCODERS.build({"type": "ffl"})
    assert isinstance(enc, FFLEncoder)

    # Axis-aligned square: x in [16, 48], y in [20, 44]
    sq = box(16.0, 20.0, 48.0, 44.0)
    t = enc.encode(VectorCollection([PolygonFeature(sq)]), 64, 64)
    assert set(t.keys()) == {"gt_seg", "gt_crossfield_angle", "gt_edge_mask", "gt_distances", "gt_sizes"}
    seg = t["gt_seg"].numpy()
    ang = t["gt_crossfield_angle"].numpy()
    amask = t["gt_edge_mask"].numpy()

    assert seg.shape == (3, 64, 64)
    assert 0.0 <= seg.min() and seg.max() <= 1.0
    # Interior aligns with pixel-corner convention: pixel centres (c+0.5, r+0.5) inside [16,48]x[20,44]
    assert seg[0].sum() == pytest.approx(sq.area, abs=1e-4)
    assert seg[0, 20, 16] == 1.0 and seg[0, 43, 47] == 1.0
    assert seg[0, 19, 16] == 0.0 and seg[0, 44, 47] == 0.0
    # Edges straddle the integer boundary lines symmetrically
    assert seg[1, 19, 32] > 0.5 and seg[1, 20, 32] > 0.5
    assert seg[1, 32, 15] > 0.5 and seg[1, 32, 16] > 0.5
    # Vertices peak around corners (16, 20) -> rows 19..20, cols 15..16
    assert seg[2, 19:21, 15:17].mean() > 0.9
    # Horizontal edges -> pi/2; vertical edges -> 0 (modulo pi, "ij" convention)
    assert amask[20, 32] == 1.0 and _angle_mod_pi_diff(float(ang[20, 32]), math.pi / 2) < 1e-4
    assert amask[44, 32] == 1.0 and _angle_mod_pi_diff(float(ang[44, 32]), math.pi / 2) < 1e-4
    assert amask[32, 16] == 1.0 and _angle_mod_pi_diff(float(ang[32, 16]), 0.0) < 1e-4
    assert amask[32, 48] == 1.0 and _angle_mod_pi_diff(float(ang[32, 48]), 0.0) < 1e-4

    # 30-degree rotated rectangle
    rot = affinity.rotate(box(20.0, 24.0, 60.0, 48.0), 30.0, origin="centroid")
    t2 = enc.encode(VectorCollection([PolygonFeature(rot)]), 80, 80)
    seg2 = t2["gt_seg"].numpy()
    ang2 = t2["gt_crossfield_angle"].numpy()
    m2 = t2["gt_edge_mask"].numpy() > 0
    assert seg2[0].sum() == pytest.approx(rot.area, rel=0.02)
    assert seg2[1].max() == 1.0 and seg2[2].max() == 1.0
    # Every active edge angle should match one of the two perpendicular edge orientations
    coords = np.asarray(rot.exterior.coords)
    d0 = coords[1] - coords[0]
    a0 = math.atan2(d0[0], d0[1]) % math.pi
    a1 = (a0 + math.pi / 2) % math.pi
    active = ang2[m2]
    assert active.size > 0
    diffs = np.minimum(
        np.vectorize(_angle_mod_pi_diff)(active, a0),
        np.vectorize(_angle_mod_pi_diff)(active, a1),
    )
    assert float(diffs.max()) < 1e-3

    # Empty collection
    te = enc.encode(VectorCollection(), 32, 32)
    assert te["gt_seg"].sum().item() == 0.0 and te["gt_edge_mask"].sum().item() == 0.0


# --------------------------------------------------------------------------- #
# 3. All three polygonizers (simple, acm, asm)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "shape_name,poly",
    [
        ("square", box(18.0, 18.0, 78.0, 78.0)),
        ("rot30", affinity.rotate(box(24.0, 32.0, 72.0, 64.0), 30.0, origin="centroid")),
    ],
)
@pytest.mark.parametrize(
    "method,fn,min_iou",
    [
        ("simple", polygonize_simple, 0.95),
        ("acm", polygonize_acm, 0.95),
        ("asm", polygonize_asm, 0.92),
    ],
)
def test_polygonizers_recover_square_and_rotated(shape_name, poly, method, fn, min_iou):
    seg, cf = _synthetic_scene(poly, size=96)
    res = fn(seg, cf)
    assert len(res) == 1, f"{method} on {shape_name}: expected 1 polygon, got {len(res)}"
    pred, score = res[0]
    assert pred.is_valid
    assert score > 0.9
    iou = _poly_iou(pred, poly)
    n_verts = len(pred.exterior.coords) - 1
    assert iou > min_iou, f"{method} on {shape_name}: IoU={iou:.4f} <= {min_iou}"
    assert 4 <= n_verts <= 5, f"{method} on {shape_name}: expected ~4 vertices, got {n_verts}"


def test_polygonizer_registry_adjacent_and_fallbacks():
    assert "ffl_polygonizer" in POSTPROCESSORS
    pg = POSTPROCESSORS.build({"type": "ffl_polygonizer", "method": "simple"})
    assert isinstance(pg, FFLPolygonizer)

    # ASM separates two adjacent buildings sharing a wall
    b1 = box(16.0, 20.0, 48.0, 76.0)
    b2 = box(48.0, 20.0, 80.0, 76.0)
    enc = FFLEncoder(antialiasing=True, return_distances=False, return_sizes=False)
    seg = enc.encode(VectorCollection([PolygonFeature(b1), PolygonFeature(b2)]), 96, 96)["gt_seg"].numpy()
    cf = angles_to_c0c2(torch.zeros((96, 96), dtype=torch.float32), dim=0).numpy()
    res = polygonize_asm(seg, cf)
    assert len(res) == 2
    assert all(p.is_valid for p, _ in res)
    matched = [max(_poly_iou(p, b1), _poly_iou(p, b2)) for p, _ in res]
    assert min(matched) > 0.90

    # 2D seg direct call + None crossfield warning fallback
    sq = box(16.0, 16.0, 48.0, 48.0)
    seg_sq, _ = _synthetic_scene(sq, size=64)
    with pytest.warns(UserWarning):
        r_acm = polygonize_acm(seg_sq[0], None)
    with pytest.warns(UserWarning):
        r_asm = polygonize_asm(seg_sq[0], None)
    assert len(r_acm) == 1 and _poly_iou(r_acm[0][0], sq) > 0.95
    assert len(r_asm) == 1 and _poly_iou(r_asm[0][0], sq) > 0.95


# --------------------------------------------------------------------------- #
# 4. Full FFLVectorizer model
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backbone,size", [("resnet18", 64), ("unet_small", 128)])
def test_ffl_model_forward_loss_backward(backbone, size):
    assert "ffl" in MODELS
    model = build_model({"type": "ffl", "backbone": backbone, "pretrained": False})
    assert isinstance(model, FFLVectorizer)
    assert model.default_encoder == "ffl"

    x = torch.randn(2, 3, size, size)
    model.train()
    out = model.forward_raw(x)
    assert set(out.keys()) == {"seg", "crossfield"}
    assert out["seg"].shape == (2, 2, size, size)
    assert out["crossfield"].shape == (2, 4, size, size)
    assert float(out["seg"].detach().min()) >= 0.0 and float(out["seg"].detach().max()) <= 1.0
    assert float(out["crossfield"].detach().min()) >= -2.0 and float(out["crossfield"].detach().max()) <= 2.0

    # Pre-encoded targets (one building + one empty sample)
    enc = ENCODERS.build({"type": model.default_encoder})
    vcs = [
        VectorCollection([PolygonFeature(box(12.0, 12.0, size - 16.0, size - 16.0))]),
        VectorCollection(),
    ]
    encoded = [enc.encode(vc, size, size) for vc in vcs]
    batch = {k: torch.stack([e[k] for e in encoded]) for k in encoded[0]}
    batch["image"] = x
    batch["vectors"] = vcs

    losses = model.compute_loss(out, batch)
    expected_terms = {
        "seg",
        "crossfield_align",
        "crossfield_align90",
        "crossfield_smooth",
        "seg_interior_crossfield",
        "seg_edge_crossfield",
        "seg_edge_interior",
        "loss",
    }
    assert expected_terms.issubset(losses.keys())
    for k in expected_terms:
        assert torch.isfinite(losses[k]), f"non-finite loss term {k}"

    model.zero_grad()
    losses["loss"].backward()
    bb_grads = [p.grad for p in model.backbone.parameters() if p.grad is not None]
    head_grads = [p.grad for p in model.heads.parameters() if p.grad is not None]
    assert bb_grads and all(torch.isfinite(g).all() for g in bb_grads)
    assert head_grads and all(torch.isfinite(g).all() for g in head_grads)

    model.eval()
    preds = model.postprocess(out)
    assert len(preds) == 2
    for vc in preds:
        assert isinstance(vc, VectorCollection)
        for feat in vc:
            assert isinstance(feat, PolygonFeature) and feat.geometry.is_valid and 0.0 <= feat.score <= 1.0


@pytest.mark.parametrize("method", ["simple", "acm", "asm"])
@pytest.mark.parametrize("seg_channels", [1, 2])
def test_ffl_model_postprocess_all_methods(method, seg_channels):
    extra = (
        {"steps": 40}
        if method == "acm"
        else (
            {
                "step_thresholds": [0, 30, 60],
                "data": [1.0, 0.1, 0.0],
                "crossfield_coefs": [0.0, 0.05, 0.0],
                "length": [0.1, 0.01, 0.0],
            }
            if method == "asm"
            else {}
        )
    )
    model = FFLVectorizer(
        backbone="unet_small", polygonize_method=method, polygonize_params=extra, seg_channels=seg_channels
    )
    model.eval()

    # Feed synthetic clean outputs through model.postprocess to verify VectorCollection output
    sq = box(14.0, 14.0, 50.0, 50.0)
    seg_np, cf_np = _synthetic_scene(sq, size=64)
    outputs = {
        "seg": torch.from_numpy(seg_np[:seg_channels])[None].float(),
        "crossfield": torch.from_numpy(cf_np)[None].float(),
    }
    res = model.postprocess(outputs)
    assert len(res) == 1 and isinstance(res[0], VectorCollection)
    assert len(res[0]) == 1
    feat = res[0][0]
    assert isinstance(feat, PolygonFeature)
    assert feat.geometry.is_valid
    assert _poly_iou(feat.geometry, sq) > 0.90
    assert 0.0 <= feat.score <= 1.0

    # Also run full predict() on random image tensor
    rand_res = model.predict(torch.randn(1, 3, 64, 64))
    assert len(rand_res) == 1 and isinstance(rand_res[0], VectorCollection)
    for f in rand_res[0]:
        assert isinstance(f, PolygonFeature) and f.geometry.is_valid


def test_ffl_model_variants_vertex_nocf_normalize_4ch():
    # compute_vertex=True + normalize_losses=True + epoch schedule + on-the-fly encoding
    m = FFLVectorizer(
        backbone="unet_small",
        in_channels=4,
        compute_vertex=True,
        compute_crossfield=True,
        normalize_losses=True,
        norm_batches=2,
    )
    x = torch.randn(2, 4, 64, 64)
    vcs = [VectorCollection([PolygonFeature(box(12, 12, 48, 48))]), VectorCollection()]
    m.set_epoch(0)
    out = m.forward_raw(x)
    assert out["seg"].shape == (2, 3, 64, 64)
    l0 = m.compute_loss(out, {"image": x, "vectors": vcs})
    m.set_epoch(10)
    l10 = m.compute_loss(out, {"image": x, "vectors": vcs})
    assert torch.isfinite(l0["loss"]) and torch.isfinite(l10["loss"])

    # compute_crossfield=False (seg-only baseline)
    m_seg = FFLVectorizer(backbone="unet_small", compute_crossfield=False)
    out_seg = m_seg.forward_raw(torch.randn(1, 3, 64, 64))
    assert list(out_seg.keys()) == ["seg"]
    loss_seg = m_seg.compute_loss(out_seg, {"vectors": [vcs[0]]})
    assert torch.isfinite(loss_seg["loss"])


# --------------------------------------------------------------------------- #
# 5. ONNX export
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backbone", ["unet_small", "resnet18"])
def test_ffl_onnx_export(tmp_path, backbone):
    pytest.importorskip("onnxruntime")
    model = build_model({"type": "ffl", "backbone": backbone, "pretrained": False}).eval()
    path = str(tmp_path / f"ffl_{backbone}.onnx")
    meta = export_onnx(model, path, tile_size=64, verify=True)
    assert meta["output_names"] == ["seg", "crossfield"]
    assert meta["max_abs_error"] < 1e-3
    assert Path(path).exists() and Path(path + ".json").exists()


# --------------------------------------------------------------------------- #
# 6. YAML configs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("filename", ["ffl_crowdai.yaml", "ffl_inria.yaml"])
def test_ffl_configs_load_and_build(filename):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "polygon" / filename
    cfg = load_config(str(cfg_path))
    for section in ("model", "data", "encoder", "train", "infer"):
        assert section in cfg, f"Missing section {section!r} in {filename}"
    assert cfg.model.type == "ffl"
    assert cfg.encoder.type == "ffl"
    model = build_model(cfg.model.to_dict())
    assert isinstance(model, FFLVectorizer)
    enc = ENCODERS.build(cfg.encoder.to_dict())
    assert isinstance(enc, FFLEncoder)


def test_seg_edge_interior_equation_8():
    from earthvec.models.polygon.ffl import SegEdgeInteriorLoss

    seg = torch.tensor([[[[.25, .9, .2]], [[.7, .4, .5]]]], requires_grad=True)
    norm = torch.tensor([[[[.1, .8, 1.2]]]], requires_grad=True)
    loss = SegEdgeInteriorLoss()({"seg": seg, "seg_grad_norm": norm}, {})
    assert loss.item() == pytest.approx((.6 * .75 + .4 * .8 + .7 * 1.2) / 3)
    loss.backward()
    assert seg.grad[0, 0, 0, 0] == pytest.approx(-.6 / 3)


def test_static_norm_calibration_is_weighted_and_frozen():
    model = FFLVectorizer(backbone="unet_small", norm_batches=5)
    batches = [{"image": torch.randn(b, 3, 32, 32), "gt_seg": torch.rand(b, 3, 32, 32),
                "gt_crossfield_angle": torch.rand(b, 32, 32)} for b in (1, 2)]
    model.eval()
    with torch.no_grad():
        raw = [model.compute_loss(model(batch), batch) for batch in batches]
    model.train()
    bn = model.backbone.inc[1]
    running = bn.running_mean.clone()
    scales = model.calibrate_loss_norms(iter(batches))
    assert model.training and bn.training and model.criterion.normalize
    torch.testing.assert_close(bn.running_mean, running)
    for k, v in scales.items():
        assert v == pytest.approx(((raw[0][k] + 2 * raw[1][k]) / 3).item(), abs=1e-6)
    model.compute_loss(model(batches[1]), batches[1])["loss"].backward()
    assert scales == {t.name: t.norm.item() for t in model.criterion.terms}
    model.criterion.reset_norm()
    model.compute_loss(model(batches[1]), batches[1])
    assert model.criterion.norm_updates == 1


@pytest.mark.parametrize("variant", ["UNet16", "UResNet101"])
@pytest.mark.parametrize("channels", [1, 2])
def test_from_official_synthetic_strict_round_trip(tmp_path, variant, channels):
    if variant == "UNet16":
        cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/polygon/ffl_inria_unet16.yaml"))
        original = build_model(dict(cfg.model.to_dict(), seg_channels=channels)).eval()
        assert original.backbone.out_channels[0] == 16
    else:
        original = FFLVectorizer(backbone="resnet101", official_decoder=True, seg_channels=channels).eval()

    state = {}
    for name, value in original.state_dict().items():
        if name.startswith("criterion."):
            continue
        if name.startswith("heads."):
            key = name.replace("heads.seg_head.block.", "seg_module.").replace(
                "heads.crossfield_head.block.", "crossfield_module.")
        else:
            module, path = name.split(".", 1)
            if variant == "UNet16":
                path = path.replace("inc.", "inc.conv.conv.")
                for i in range(4):
                    path = path.replace(f"downs.{i}.1.", f"down{i+1}.mpconv.1.conv.")
                    path = path.replace(f"blocks.{i}.", f"up{i+1}.conv.conv.")
            elif module == "backbone":
                path = "encoder." + path.replace("stem.0.", "conv1.").replace("stem.1.", "bn1.")
            else:
                path = path.replace(".", ".block.", 1)
            key = "backbone.backbone." + path
        state["module." + key] = value
    if variant == "UResNet101":
        state["module.backbone.backbone.conv1.0.weight"] = original.backbone.stem[0].weight.detach()
        # No need to write the large synthetic ResNet to disk.
        restored = FFLVectorizer.from_official({"model_state_dict": state}, backbone=variant)
    else:
        path = tmp_path / "ffl.pth"
        torch.save({"state_dict": state}, path)
        if channels == 1:
            from tools.reproduce.eval_paper import load_model

            restored = load_model("ffl", cfg.model.to_dict(), [path])
            with pytest.raises(RuntimeError, match="size mismatch"):
                FFLVectorizer.from_official(path, seg_channels=2)
        else:
            restored = FFLVectorizer.from_official(path)
        state["module.seg_module.3.weight"] = torch.empty(3, 16, 1, 1)
        with pytest.raises(RuntimeError, match="size mismatch"):
            FFLVectorizer.from_official(state)
    assert restored.seg_channels == channels
    assert restored.heads.seg_head.block[3].out_channels == channels
    width = restored.heads.seg_head.block[0].in_channels
    assert restored.heads.crossfield_head.block[0].in_channels == width + channels
    image = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        pred = restored(image)
        torch.testing.assert_close(original(image), pred)
        assert pred["seg"].shape == (1, channels, 64, 64)
        assert isinstance(restored.postprocess(pred)[0], VectorCollection)


def test_interior_only_loss_and_channel_validation():
    with pytest.raises(ValueError, match="seg_channels"):
        FFLVectorizer(seg_channels=0)
    with pytest.raises(ValueError, match="compute_vertex"):
        FFLVectorizer(seg_channels=1, compute_vertex=True)
    model = FFLVectorizer(backbone="unet_small", seg_channels=1)
    pred = model.forward_raw(torch.randn(1, 3, 64, 64))
    vectors = VectorCollection([PolygonFeature(box(10, 10, 45, 45))])
    losses = model.compute_loss(pred, {"vectors": [vectors]})
    assert "seg_interior_crossfield" in losses
    assert "seg_edge_crossfield" not in losses and "seg_edge_interior" not in losses
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert torch.isfinite(model.heads.seg_head.block[3].weight.grad).all()


def test_official_resnet_odd_tile_dynamic_export(tmp_path):
    from earthvec.deploy.export_onnx import verify_onnx

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    # Same bottleneck widths and skip alignment as UResNet101, fewer blocks.
    model = FFLVectorizer(backbone="resnet50", official_decoder=True, features=4).eval()
    path = str(tmp_path / "uresnet.onnx")
    info = export_onnx(model, path, tile_size=64, dynamic_size=True, opset=17)
    # Odd skip mismatches need negative padding, then final resize to the input.
    image = torch.randn(2, 3, 73, 85)
    assert verify_onnx(path, model, image, info["output_names"]) < 1e-4
