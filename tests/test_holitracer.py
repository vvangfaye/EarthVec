"""Tests for HoliTracer (stage-1 seg, stage-2 tracer, full pipeline, legacy checkpoints, H5 dataset, configs)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon
from torch.utils.data import DataLoader

import earthvec.datasets  # noqa: F401
import earthvec.models  # noqa: F401
from earthvec.core.config import load_config
from earthvec.core.registry import DATASETS, ENCODERS, MODELS
from earthvec.core.structures import PolygonFeature, VectorCollection
from earthvec.datasets.base import collate_fn
from earthvec.deploy import export_onnx
from earthvec.models import build_model
from earthvec.models.polygon.holitracer import (
    LEGACY_OFFSET,
    ContextUPerNet,
    GlobalContextModule,
    HoliTracerEncoder,
    HoliTracerSeg,
    HoliTracerSegEncoder,
    HoliTracerTracer,
    HoliTracerTracerEncoder,
    HoliTracerVectorizer,
    PolygonSequenceTracer,
    VLRCls,
    VLROffset,
    convert_legacy_seg_state_dict,
    convert_legacy_tracer_state_dict,
    group_points,
    interpolate_polygon_by_distance,
    load_legacy_holitracer_checkpoint,
    make_training_windows,
    mask_contour_reconstruction,
    match_polygon_points,
    polygon_angles,
    restore_group_points,
    to_legacy_seg_state_dict,
    to_legacy_tracer_state_dict,
)

SQUARE = Polygon([(14.0, 14.0), (50.0, 14.0), (50.0, 50.0), (14.0, 50.0)])
RECT = Polygon([(10.0, 12.0), (54.0, 12.0), (54.0, 44.0), (10.0, 44.0)])
HOLED = Polygon(
    [(6.0, 6.0), (58.0, 6.0), (58.0, 58.0), (6.0, 58.0)],
    [[(22.0, 22.0), (22.0, 42.0), (42.0, 42.0), (42.0, 22.0)]],
)

SMALL_TRACER_KW = dict(
    num_points=16,
    num_evolve=2,
    down_ratio=4,
    crop_size=64,
    crop_margin=8,
    d=10.0,
    simplify_tolerance=1.0,
    corner_threshold=0.0,
    min_area=16.0,
    state_dim=32,
    offset_layers=1,
    offset_heads=4,
    offset_ff=64,
    cls_layers=1,
    cls_heads=4,
    cls_ff=64,
    dropout=0.0,
)

FAST_SWIN_CFG = dict(type="swin_t", embed_dim=32, depths=(1, 1, 1, 1), num_heads=(2, 4, 8, 16), window_size=4)


def _sharp_seg_logits(mask: np.ndarray, scale: float = 10.0) -> torch.Tensor:
    fg = torch.from_numpy((mask > 0).astype(np.float32))
    return torch.stack([scale * (1.0 - 2.0 * fg), scale * (2.0 * fg - 1.0)], dim=0).unsqueeze(0)


# --------------------------------------------------------------------------- #
# Registration & geometry primitives
# --------------------------------------------------------------------------- #
def test_registration_and_exports():
    for name in ("holitracer", "holitracer_seg", "holitracer_tracer"):
        assert name in MODELS
        assert name in ENCODERS
    assert "holitracer_h5" in DATASETS
    assert issubclass(HoliTracerSegEncoder, object)
    assert issubclass(HoliTracerTracerEncoder, object)
    assert issubclass(HoliTracerEncoder, object)
    assert issubclass(ContextUPerNet, torch.nn.Module)
    assert issubclass(GlobalContextModule, torch.nn.Module)
    assert issubclass(PolygonSequenceTracer, torch.nn.Module)
    assert issubclass(VLROffset, torch.nn.Module)
    assert issubclass(VLRCls, torch.nn.Module)


def test_geometry_primitives():
    # MCR on mask with a hole
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:56, 8:56] = 1
    mask[22:42, 22:42] = 0
    polys = mask_contour_reconstruction(mask, prob=np.full((64, 64), 0.9, dtype=np.float32), min_area=16.0)
    assert len(polys) == 1
    poly, score = polys[0]
    assert poly.is_valid and len(poly.interiors) == 1
    assert score == pytest.approx(0.9, abs=1e-5)

    # Distance interpolation + window grouping/restoration
    interp = interpolate_polygon_by_distance(SQUARE, d=10.0)
    assert interp is not None and interp.is_valid
    ring = np.asarray(interp.exterior.coords)[:-1]
    assert len(ring) >= 12
    groups, counts = group_points(ring, group_size=8)
    assert groups.shape[1:] == (8, 2)
    valid_groups = [groups[i, : counts[i]] for i in range(len(groups))]
    corner_groups = [np.ones(counts[i], dtype=np.float64) for i in range(len(groups))]
    restored, restored_cor = restore_group_points(valid_groups, corner_groups, group_size=8)
    np.testing.assert_allclose(restored, ring, atol=1e-5)
    np.testing.assert_allclose(restored_cor, np.ones(len(ring)), atol=1e-5)

    # Vertex angles on a closed square (4 points padded into length 8 -> closed ring, all 90 deg)
    pts = torch.zeros(1, 8, 2)
    pts[0, :4] = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    valid = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    ang = polygon_angles(pts, valid, n=1)
    assert torch.allclose(ang[0, :4], torch.full((4,), math.pi / 2.0), atol=1e-4)
    assert torch.allclose(ang[0, 4:], torch.zeros(4))

    # Point matching + window construction
    matched = match_polygon_points(SQUARE, SQUARE, d=10.0)
    assert matched is not None
    pp, gg, vv = matched
    assert pp.shape == gg.shape and vv.sum() == 4
    wins = make_training_windows(pp, gg, vv, 64, 64, num_points=16, step=4, d=10.0, margin=8)
    assert len(wins) >= 1


# --------------------------------------------------------------------------- #
# Stage 1: HoliTracerSeg
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "backbone,use_context",
    [
        ("swin_t", True),
        ("resnet18", True),
        ("resnet18", False),
    ],
)
def test_holitracer_seg_train_and_postprocess(backbone, use_context):
    model = MODELS.build(
        {
            "type": "holitracer_seg",
            "backbone": backbone,
            "pretrained": False,
            "use_context": use_context,
            "fpn_dim": 32,
            "min_area": 16.0,
        }
    )
    assert model.default_encoder == "holitracer_seg"
    assert model.requires_multiscale_context is use_context

    enc = ENCODERS.build({"type": "holitracer_seg"})
    vcs = [VectorCollection([PolygonFeature(SQUARE)]), VectorCollection([PolygonFeature(RECT)])]
    targets = [enc.encode(vc, 64, 64) for vc in vcs]
    img = torch.randn(2, 3, 3, 64, 64) if use_context else torch.randn(2, 3, 64, 64)
    batch = {"image": img, "mask": torch.stack([t["mask"] for t in targets]), "vectors": vcs}

    model.train()
    out = model.forward_raw(img)
    assert out["seg_logits"].shape == (2, 2, 64, 64)
    losses = model.compute_loss(out, batch)
    assert "loss" in losses and "loss_ce" in losses and torch.isfinite(losses["loss"])
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # Synthetic sharp logits -> postprocess returns valid PolygonFeatures
    model.eval()
    sharp = torch.cat([_sharp_seg_logits(t["mask"].numpy()) for t in targets], dim=0)
    res = model.postprocess({"seg_logits": sharp}, batch)
    assert len(res) == 2
    for vc in res:
        assert isinstance(vc, VectorCollection) and len(vc) >= 1
        for feat in vc:
            assert isinstance(feat, PolygonFeature)
            assert feat.geometry.is_valid and feat.geometry.area > 100.0
            assert 0.0 < feat.score <= 1.0


@pytest.mark.parametrize(
    "backbone,use_context",
    [
        ("resnet18", False),
        (FAST_SWIN_CFG, True),
    ],
)
def test_holitracer_seg_onnx_export(tmp_path, backbone, use_context):
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    model = HoliTracerSeg(backbone=backbone, pretrained=False, use_context=use_context, fpn_dim=32).eval()
    onnx_path = str(tmp_path / f"seg_{'ctx' if use_context else 'single'}.onnx")
    meta = export_onnx(model, onnx_path, tile_size=64, batch_size=1, verify=True, atol=1e-3, rtol=1e-3)
    assert meta["output_names"] == ["seg_logits"]
    assert meta["max_abs_error"] < 1e-6
    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph)
    assert not any("Memcpy" in node.op_type for node in graph.graph.node)
    # Shape-derived attention scales used to export Sqrt nodes inside MHA.
    assert not any(node.op_type == "Sqrt" and "/gcm/" in node.name for node in graph.graph.node)

    # Also verify dynamic batch=2 works in ONNXRuntime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    shape = model.example_input_shape(batch_size=2, size=64)
    x2 = torch.randn(*shape)
    ort_out = sess.run(["seg_logits"], {"image": x2.numpy()})[0]
    with torch.no_grad():
        ref_out = model.forward_raw(x2)["seg_logits"].numpy()
    assert np.max(np.abs(ort_out - ref_out)) < 1e-6


@pytest.mark.parametrize("size", [(2, 6), (3, 4), (7, 2)])
def test_export_pool_matches_legacy_weight_matrices(monkeypatch, size):
    from earthvec.models.polygon.holitracer.context_seg import _adaptive_avg_pool2d

    image = torch.randn(2, 3, 5, 7)

    def matrix(length, bins):
        rows = torch.zeros(bins, length)
        for i in range(bins):
            start = i * length // bins
            end = ((i + 1) * length + bins - 1) // bins
            rows[i, start:end] = 1 / (end - start)
        return rows

    reference = matrix(5, size[0]) @ (image @ matrix(7, size[1]).T)
    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
    actual = _adaptive_avg_pool2d(image, torch.nn.AdaptiveAvgPool2d(size))
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


# --------------------------------------------------------------------------- #
# Stage 2: HoliTracerTracer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backbone", [FAST_SWIN_CFG, "resnet18"])
def test_holitracer_tracer_train_and_postprocess(backbone):
    model = MODELS.build(
        {
            "type": "holitracer_tracer",
            "backbone": backbone,
            "pretrained": False,
            **SMALL_TRACER_KW,
        }
    )
    assert model.default_encoder == "holitracer_tracer"

    enc = ENCODERS.build(
        {
            "type": "holitracer_tracer",
            "num_points": SMALL_TRACER_KW["num_points"],
            "step": 4,
            "d": SMALL_TRACER_KW["d"],
            "margin": SMALL_TRACER_KW["crop_margin"],
            "max_windows": 4,
            "simplify_tolerance": 1.0,
            "max_morph": 1,
            "max_shift": 1.0,
            "seed": 42,
        }
    )
    vcs = [VectorCollection([PolygonFeature(SQUARE)]), VectorCollection([PolygonFeature(RECT)])]
    encoded = [enc.encode(vc, 64, 64) for vc in vcs]
    assert any(t["tracer_window_mask"].any() for t in encoded)

    img = torch.randn(2, 3, 64, 64)
    batch = {k: torch.stack([t[k] for t in encoded]) for k in encoded[0]}
    batch["image"] = img
    batch["vectors"] = vcs

    # forward_raw returns stride-4 feature maps
    raw = model.forward_raw(img)
    assert raw["tracer_features"].shape[0] == 2
    assert raw["tracer_features"].shape[-2:] == (16, 16)

    # Training forward + loss + backward
    model.train()
    out = model(batch)
    assert "refined_points" in out and "corner_logits" in out
    assert out["refined_points"].shape[0] > 0
    losses = model.compute_loss(out, batch)
    for k in ("loss", "loss_reg", "loss_cls", "loss_angle"):
        assert k in losses and torch.isfinite(losses[k])
    losses["loss"].backward()
    tracer_grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
    assert tracer_grads and all(torch.isfinite(g).all() for g in tracer_grads)
    # Frozen backbone receives no gradients
    assert all(p.grad is None for p in model.tracer.backbone.parameters())

    # Postprocess refines batch["vectors"] into valid polygons with corner_scores
    model.eval()
    res = model.postprocess({}, batch)
    assert len(res) == 2
    for vc in res:
        assert len(vc) >= 1
        for feat in vc:
            assert isinstance(feat, PolygonFeature)
            assert feat.geometry.is_valid and feat.geometry.area > 0
            assert feat.properties.get("traced") is True
            assert feat.corner_scores is not None
            assert len(feat.corner_scores) == len(feat.geometry.exterior.coords) - 1


# --------------------------------------------------------------------------- #
# Full two-stage HoliTracerVectorizer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("use_tracer", [True, False])
def test_holitracer_vectorizer_pipeline(use_tracer):
    model = MODELS.build(
        {
            "type": "holitracer",
            "backbone": FAST_SWIN_CFG,
            "pretrained": False,
            "use_context": True,
            "use_tracer": use_tracer,
            "train_tracer": use_tracer,
            "min_area": 16.0,
            "seg": {"fpn_dim": 32},
            "tracer": SMALL_TRACER_KW,
        }
    )
    enc = ENCODERS.build(
        {
            "type": "holitracer",
            "tracer": {
                "num_points": SMALL_TRACER_KW["num_points"],
                "d": SMALL_TRACER_KW["d"],
                "margin": SMALL_TRACER_KW["crop_margin"],
                "max_windows": 4,
                "simplify_tolerance": 1.0,
                "max_morph": 1,
                "max_shift": 1.0,
                "seed": 7,
            },
        }
    )
    vc = VectorCollection([PolygonFeature(SQUARE)])
    sample = enc.encode(vc, 64, 64)
    img = torch.randn(1, 3, 3, 64, 64)
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    batch["image"] = img
    batch["vectors"] = [vc]

    model.train()
    out = model.forward_raw(img)
    assert out["seg_logits"].shape == (1, 2, 64, 64)
    losses = model.compute_loss(out, batch)
    assert torch.isfinite(losses["loss"])
    if use_tracer:
        assert "tracer_loss" in losses and torch.isfinite(losses["tracer_loss"])
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # Postprocess on synthetic sharp seg logits
    model.eval()
    sharp = _sharp_seg_logits(sample["mask"].numpy())
    if use_tracer:
        # Keep initial points near the contour so random weights still produce valid traced polygons
        with torch.no_grad():
            for ev in model.tracer_model.tracer.evolvers:
                ev.prediction.prediction[-1].weight.zero_()
                ev.prediction.prediction[-1].bias.zero_()
            model.tracer_model.tracer.classifier.classifier[-1].bias.fill_(2.0)

    results = model.postprocess({"seg_logits": sharp}, batch)
    assert len(results) == 1 and len(results[0]) >= 1
    feat = results[0][0]
    assert isinstance(feat, PolygonFeature)
    assert feat.geometry.is_valid and feat.geometry.area > 100.0
    if use_tracer:
        assert feat.properties.get("traced") is True
        assert feat.corner_scores is not None
        assert len(feat.corner_scores) == len(feat.geometry.exterior.coords) - 1
        assert np.all(feat.corner_scores > 0.5)
    else:
        assert feat.corner_scores is None


def test_legacy_vector_api_import(monkeypatch):
    import importlib.util
    import sys
    import types
    from pathlib import Path

    utils = types.ModuleType("earthvec.vector.engine.utils")
    for name in (
        "prepare_image", "group_points_func", "restore_group_points",
        "interpolate_polygon_by_distance", "compute_polygon_angles",
    ):
        setattr(utils, name, lambda *args: None)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    path = Path(__file__).parents[1] / "earthvec" / "vector" / "engine" / "api.py"
    spec = importlib.util.spec_from_file_location("earthvec.vector.engine.api", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.vector_predict_api)


# --------------------------------------------------------------------------- #
# Legacy checkpoint compatibility
# --------------------------------------------------------------------------- #
def test_legacy_checkpoint_compatibility(tmp_path):
    torch.manual_seed(123)
    src = HoliTracerVectorizer(
        backbone=FAST_SWIN_CFG,
        pretrained=False,
        use_context=True,
        use_tracer=True,
        seg={"fpn_dim": 32},
        tracer=SMALL_TRACER_KW,
    ).eval()
    # Randomise weights so zero-init parameters don't hide mismatches
    with torch.no_grad():
        for p in src.parameters():
            p.normal_(0.0, 0.05)

    # 1. Build legacy UPerNet state dict and verify key names against earthvec/seg/models/unpernet.py + GCM.py
    seg_legacy = to_legacy_seg_state_dict(src.seg_model.segmentor.state_dict())
    for expected in (
        "backbone.patch_embed.proj.weight",
        "backbone.norm3.weight",
        "GCM.attention12.0.in_proj_weight",
        "GCM.attention13.2.out_proj.weight",
        "GCM.Squeue.0.weight",
        "ppm_conv.0.0.weight",
        "ppm_last_conv.0.weight",
        "fpn_in.0.0.weight",
        "fpn_out.0.0.0.weight",
        "conv_fusion.0.weight",
        "object_head.0.0.weight",
        "object_head.1.weight",
    ):
        assert expected in seg_legacy, expected

    # Inject legacy SynchronizedBatchNorm2d scratch buffers + DDP module. prefix
    seg_legacy_with_syncbn = {"module." + k: v.clone() for k, v in seg_legacy.items()}
    seg_legacy_with_syncbn["module.ppm_conv.0.1._tmp_running_mean"] = torch.zeros(512)
    seg_legacy_with_syncbn["module.ppm_conv.0.1._tmp_running_var"] = torch.ones(512)
    seg_legacy_with_syncbn["module.ppm_conv.0.1._running_iter"] = torch.ones(1)

    # 2. Build legacy VLRAsModel state dict and verify key names against earthvec/vector/models/base.py
    tracer_legacy = to_legacy_tracer_state_dict(src.tracer_model.tracer.state_dict())
    for expected in (
        "backbone.patch_embed.proj.weight",
        "evolve_vlr0.input_linear.weight",
        "evolve_vlr0.positional_encoding.pe",
        "evolve_vlr0.transformer_blocks.0.self_attn.in_proj_weight",
        "evolve_vlr0.fusion.fusion_linear.weight",
        "evolve_vlr0.prediction.prediction.4.bias",
        "evolve_vlr1.input_linear.weight",
        "vlr_cls.input_linear.weight",
        "vlr_cls.classifier.3.weight",
    ):
        assert expected in tracer_legacy, expected

    # Check direct dict converters
    assert set(convert_legacy_seg_state_dict(seg_legacy_with_syncbn)) == set(src.seg_model.segmentor.state_dict())
    assert set(convert_legacy_tracer_state_dict(tracer_legacy)) == set(src.tracer_model.tracer.state_dict())

    # Save checkpoints in legacy formats (seg uses {"model": ...}, tracer uses {"model_state_dict": ...})
    seg_ckpt = tmp_path / "legacy_seg.pth"
    tracer_ckpt = tmp_path / "legacy_tracer.pth"
    torch.save({"model": seg_legacy_with_syncbn}, seg_ckpt)
    torch.save({"model_state_dict": {"module." + k: v.clone() for k, v in tracer_legacy.items()}}, tracer_ckpt)

    # 3. Load via load_legacy_holitracer_checkpoint (both stages)
    loaded = load_legacy_holitracer_checkpoint(
        seg_path=seg_ckpt,
        tracer_path=tracer_ckpt,
        strict=True,
        backbone=FAST_SWIN_CFG,
        use_context=True,
        seg={"fpn_dim": 32},
        tracer=SMALL_TRACER_KW,
    ).eval()
    assert isinstance(loaded, HoliTracerVectorizer)

    # 4. Also test load_legacy_state_dict directly on a fresh model
    loaded2 = HoliTracerVectorizer(
        backbone=FAST_SWIN_CFG,
        pretrained=False,
        use_context=True,
        use_tracer=True,
        seg={"fpn_dim": 32},
        tracer=SMALL_TRACER_KW,
    ).eval()
    loaded2.load_legacy_state_dict({"seg": seg_ckpt, "tracer": tracer_ckpt}, strict=True)

    # 5. Verify identical outputs for BOTH stage 1 and stage 2
    x_seg = torch.randn(1, 3, 3, 64, 64)
    x_crop = torch.randn(2, 3, 64, 64)
    pts = torch.rand(2, SMALL_TRACER_KW["num_points"], 2) * 14.0 + 1.0
    valid = torch.ones(2, SMALL_TRACER_KW["num_points"])
    with torch.no_grad():
        ref_seg = src.forward_raw(x_seg)["seg_logits"]
        got_seg = loaded.forward_raw(x_seg)["seg_logits"]
        got_seg2 = loaded2.forward_raw(x_seg)["seg_logits"]
        assert torch.allclose(ref_seg, got_seg, atol=1e-6)
        assert torch.allclose(ref_seg, got_seg2, atol=1e-6)

        ref_pts, ref_cls = src.tracer_model.tracer(x_crop, pts, valid)
        got_pts, got_cls = loaded.tracer_model.tracer(x_crop, pts, valid)
        got_pts2, got_cls2 = loaded2.tracer_model.tracer(x_crop, pts, valid)
        assert torch.allclose(ref_pts, got_pts, atol=1e-6)
        assert torch.allclose(ref_cls, got_cls, atol=1e-6)
        assert torch.allclose(ref_pts, got_pts2, atol=1e-6)
        assert torch.allclose(ref_cls, got_cls2, atol=1e-6)

    # 6. Test single-stage convenience loading (seg-only and tracer-only)
    seg_only = load_legacy_holitracer_checkpoint(
        seg_path=seg_ckpt,
        strict=True,
        backbone=FAST_SWIN_CFG,
        use_context=True,
        seg={"fpn_dim": 32},
    ).eval()
    assert isinstance(seg_only, HoliTracerVectorizer) and not seg_only.use_tracer
    with torch.no_grad():
        assert torch.allclose(ref_seg, seg_only.forward_raw(x_seg)["seg_logits"], atol=1e-6)

    tracer_only = load_legacy_holitracer_checkpoint(
        tracer_path=tracer_ckpt,
        strict=True,
        backbone=FAST_SWIN_CFG,
        **SMALL_TRACER_KW,
    ).eval()
    assert isinstance(tracer_only, HoliTracerTracer)
    with torch.no_grad():
        t_pts, t_cls = tracer_only.tracer(x_crop, pts, valid)
        assert torch.allclose(ref_pts, t_pts, atol=1e-6)
        assert torch.allclose(ref_cls, t_cls, atol=1e-6)


# --------------------------------------------------------------------------- #
# HoliTracerH5Dataset (seg + vector modes)
# --------------------------------------------------------------------------- #
def test_holitracer_h5_dataset_seg_mode(tmp_path):
    h5py = pytest.importorskip("h5py")
    h5_path = tmp_path / "seg_train.h5"
    rng = np.random.default_rng(0)
    n, h, w = 4, 64, 64
    img1 = rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)
    img3 = rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)
    labels = np.zeros((n, h, w), dtype=np.uint8)
    labels[:, 16:48, 16:48] = 1

    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("image1", data=img1)
        hf.create_dataset("image2", data=img2)
        hf.create_dataset("image3", data=img3)
        hf.create_dataset("label", data=labels)

    ds = DATASETS.build({"type": "holitracer_h5", "path": str(h5_path), "mode": "seg"})
    assert len(ds) == n
    sample = ds[0]
    assert sample["image"].shape == (3, 3, h, w) and sample["image"].dtype == torch.float32
    assert sample["mask"].shape == (h, w) and sample["mask"].dtype == torch.int64
    assert int(sample["mask"].sum()) == 32 * 32

    # Batch through DataLoader + HoliTracerSeg
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
    batch = next(iter(loader))
    model = HoliTracerSeg(backbone="resnet18", pretrained=False, use_context=True, fpn_dim=32)
    out = model.forward_raw(batch["image"])
    loss = model.compute_loss(out, batch)["loss"]
    assert torch.isfinite(loss)
    ds.close()

    # Single-scale view + auto mode detection + augmentation
    ds_single = DATASETS.build(
        {"type": "holitracer_h5", "path": str(h5_path), "mode": "auto", "use_context": False, "augment": True}
    )
    assert ds_single.mode == "seg"
    s0 = ds_single[0]
    assert s0["image"].shape == (3, h, w)
    ds_single.close()


def test_holitracer_h5_dataset_vector_mode(tmp_path):
    h5py = pytest.importorskip("h5py")
    h5_path = tmp_path / "vector_train.h5"
    rng = np.random.default_rng(1)
    L = SMALL_TRACER_KW["num_points"]

    with h5py.File(h5_path, "w") as hf:
        for i in range(3):
            grp = hf.create_group(f"sample_{i}")
            # Varying crop sizes like tools/dataset/make_vector_h5.py
            ch, cw = 80 + i * 16, 96 + i * 8
            grp.create_dataset("image", data=rng.integers(0, 255, (ch, cw, 3), dtype=np.uint8))
            pred_pts = np.zeros((L, 2), dtype=np.float32)
            gt_pts = np.zeros((L, 2), dtype=np.float32)
            valid = np.zeros((L,), dtype=np.int32)
            corner = np.zeros((L,), dtype=np.int32)
            nv = L - 4 if i == 0 else L
            t = np.linspace(0, 2 * np.pi, nv, endpoint=False)
            pred_pts[:nv, 0] = cw * 0.5 + cw * 0.25 * np.cos(t)
            pred_pts[:nv, 1] = ch * 0.5 + ch * 0.25 * np.sin(t)
            gt_pts[:nv] = pred_pts[:nv] + 1.5
            valid[:nv] = 1
            corner[:nv:4] = 1
            grp.create_dataset("pred_points", data=pred_pts)
            grp.create_dataset("gt_points", data=gt_pts)
            grp.create_dataset("is_corner", data=corner)
            grp.create_dataset("valid_mask", data=valid)

    ds = DATASETS.build({"type": "holitracer_h5", "path": str(h5_path), "mode": "auto", "crop_size": 64})
    assert ds.mode == "vector" and len(ds) == 3
    s0 = ds[0]
    assert s0["image"].shape == (3, 64, 64)
    assert s0["tracer_points"].shape == (1, L, 2)
    assert s0["tracer_gt"].shape == (1, L, 2)
    assert s0["tracer_corner"].shape == (1, L)
    assert s0["tracer_valid"].shape == (1, L)
    assert s0["tracer_boxes"].shape == (1, 4)
    assert s0["tracer_window_mask"].shape == (1,) and bool(s0["tracer_window_mask"][0])
    # Padded entries remain zero; valid entries carry LEGACY_OFFSET
    assert torch.all(s0["tracer_points"][0, L - 4 :] == 0.0)
    assert float(s0["tracer_points"][0, : L - 4].min()) >= LEGACY_OFFSET

    # Collate + run directly through HoliTracerTracer
    loader = DataLoader(ds, batch_size=3, collate_fn=collate_fn)
    batch = next(iter(loader))
    model = HoliTracerTracer(backbone="resnet18", pretrained=False, **SMALL_TRACER_KW)
    out = model(batch)
    losses = model.compute_loss(out, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    ds.close()


# --------------------------------------------------------------------------- #
# Benchmark YAML configs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "filename,expected_dataset,expected_factors",
    [
        ("holitracer_whubuilding.yaml", "whu_building", [1, 3, 6]),
        ("holitracer_glhwater.yaml", "glh_water", [1, 5, 10]),
        ("holitracer_vhrroad.yaml", "vhr_road", [1, 5, 10]),
    ],
)
def test_holitracer_configs_load_and_build(filename, expected_dataset, expected_factors):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "polygon" / filename
    cfg = load_config(str(cfg_path), overrides=["model.pretrained=false"])
    for section in ("model", "data", "encoder", "train", "infer"):
        assert section in cfg
    assert cfg.model.type == "holitracer"
    assert list(cfg.model.multiscale_factors) == expected_factors
    assert cfg.data.train.type == expected_dataset
    assert cfg.data.val.type == expected_dataset
    assert cfg.encoder.type in ENCODERS

    # Validate full unmodified config (real swin_l channels/layers) on meta device in milliseconds
    with torch.device("meta"):
        meta_model = build_model(cfg.model.to_dict())
    assert isinstance(meta_model, HoliTracerVectorizer)
    assert list(meta_model.multiscale_factors) == expected_factors
    assert meta_model.seg_model.segmentor.backbone.out_channels == [192, 384, 768, 1536]

    # Also validate real CPU instantiation with a lightweight backbone override
    fast_cfg = load_config(str(cfg_path), overrides=["model.pretrained=false", "model.backbone=resnet18"])
    model = build_model(fast_cfg.model.to_dict())
    assert isinstance(model, HoliTracerVectorizer)
    assert list(model.multiscale_factors) == expected_factors


def test_angle_loss_gradient_opt_in_and_collinear_stability():
    from earthvec.models.polygon.holitracer.losses import TracerLoss

    points = torch.tensor([[[0., 0.], [1., 0.], [2., 0.], [3., .5], [3., 3.]]], requires_grad=True)
    labels = torch.tensor([[0., 1., 1., 0., 0.]])
    valid = torch.ones_like(labels)
    values = []
    for options in ({}, {"angle_loss_grad": True}, {"angle_grad": True}):
        criterion = TracerLoss(weight_regression=0, weight_classification=0, **options)
        out = criterion(points, points.detach(), labels, labels, valid)
        grad, = torch.autograd.grad(out["loss"], points)
        assert torch.isfinite(grad).all()
        assert bool(grad.abs().sum() > 0) == bool(options)
        values.append(out["loss_angle"].item())
    assert values[0] == values[1] == values[2]


def test_joint_tracer_yaml_has_both_target_encoders():
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/polygon/holitracer_whubuilding_tracer.yaml"))
    assert cfg.model.train_tracer and cfg.model.tracer.loss.angle_loss_grad
    assert cfg.model.tracer.pretrained and cfg.model.tracer.freeze_backbone
    enc = ENCODERS.build(cfg.encoder.to_dict())
    targets = enc.encode(VectorCollection([PolygonFeature(SQUARE)]), 64, 64)
    assert "mask" in targets and targets["tracer_points"].shape == (16, 32, 2)
