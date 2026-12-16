"""Fast CPU tests for polygon-query training, assignment and decoding."""

from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import MultiPolygon, Polygon, box

from earthvec.core.config import load_config
from earthvec.core.registry import ENCODERS, MODELS
from earthvec.core.structures import GeoMeta, PolygonFeature, VectorCollection
from earthvec.datasets import build_encoder, collate_fn
from earthvec.deploy.export_onnx import export_onnx, verify_onnx
from earthvec.models import build_model
from earthvec.models.polygon.polybuilding import (
    PolyBuildingEncoder,
    PolyBuildingLoss,
    PolyBuildingVectorizer,
    PolygonHungarianMatcher,
    PolygonQueryTransformer,
    PositionEmbeddingSine2D,
)

SMALL = dict(type="polybuilding", backbone="resnet18", pretrained=False, hidden_dim=16,
             num_queries=4, num_vertices=8, nheads=4, num_encoder_layers=1,
             num_decoder_layers=1, dim_feedforward=32, dropout=0.0)
SQUARE = box(8, 8, 40, 40)
L_SHAPE = Polygon([(8, 8), (40, 8), (40, 24), (24, 24), (24, 40), (8, 40)])


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _batch(polygons, height=64, width=80):
    encoder = PolyBuildingEncoder(num_vertices=8)
    samples = []
    for parts in polygons:
        meta = GeoMeta(height=height, width=width)
        collection = VectorCollection([PolygonFeature(p) for p in parts], meta)
        samples.append({"image": torch.randn(3, height, width), "meta": meta,
                        "vectors": collection, **encoder.encode(collection, height, width)})
    return collate_fn(samples)


@pytest.mark.parametrize("shift", range(4))
def test_matcher_cyclic_shift_and_instance_assignment(shift):
    square = torch.tensor([[.1, .1], [.6, .1], [.6, .6], [.1, .6]])
    second = square * .4 + .6
    predicted = torch.stack([second, square])[None]
    targets = [{"poly_coords": torch.stack([square.roll(shift, 0), second.roll(1, 0)]),
                "poly_valid": torch.tensor([True, True]), "vertex_valid": torch.ones(2, 4, dtype=torch.bool)}]
    outputs = {"poly_coords": predicted, "class_logits": torch.tensor([[[-4., 4.], [-4., 4.]]])}
    queries, objects, shifts = PolygonHungarianMatcher()(outputs, targets)[0]
    assert queries.tolist() == [0, 1] and objects.tolist() == [1, 0]
    assert shifts.tolist() == [1, shift]
    for q, obj, offset in zip(queries, objects, shifts):
        torch.testing.assert_close(predicted[0, q], targets[0]["poly_coords"][obj].roll(-int(offset), 0))


@pytest.mark.parametrize("empty", [True, False])
def test_matcher_empty_and_poisoned_padding(empty):
    count = 0 if empty else 2
    coords = torch.full((count, 4, 2), float("nan"))
    valid = torch.zeros(count, dtype=torch.bool)
    if count:
        coords[0] = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        valid[0] = True
    targets = [{"poly_coords": coords, "poly_valid": valid,
                "vertex_valid": torch.ones(count, 4, dtype=torch.bool)}]
    outputs = {"poly_coords": torch.zeros(1, 3, 4, 2), "class_logits": torch.zeros(1, 3, 2)}
    queries, objects, shifts = PolygonHungarianMatcher()(outputs, targets)[0]
    assert len(queries) == len(objects) == len(shifts) == (0 if empty else 1)
    if count:
        assert objects.tolist() == [0]


@pytest.mark.parametrize("polygons", [[], [SQUARE], [L_SHAPE], [MultiPolygon([SQUARE, box(48, 8, 60, 20)])]])
def test_encoder_normalized_corner_preserving_targets(polygons):
    encoder = ENCODERS.build({"type": "polybuilding", "num_vertices": 8})
    collection = VectorCollection([PolygonFeature(p) for p in polygons])
    targets = encoder.encode(collection, 64, 80)
    count = sum(len(p.geoms) if isinstance(p, MultiPolygon) else 1 for p in polygons)
    assert targets["poly_coords"].shape == (count, 8, 2)
    assert targets["corner_targets"].shape == targets["vertex_valid"].shape == (count, 8)
    assert targets["poly_valid"].shape == (count,)
    assert ((targets["poly_coords"] >= 0) & (targets["poly_coords"] <= 1)).all()
    assert targets["vertex_valid"].all() and targets["poly_valid"].all()
    if count == 1:
        points = targets["poly_coords"][0].numpy() * [80, 64]
        recovered = Polygon(points[targets["corner_targets"][0].numpy() > .5])
        assert recovered.hausdorff_distance(polygons[0]) < 1e-5
        assert targets["corner_targets"].sum() == len(polygons[0].exterior.coords) - 1


def test_encoder_clips_repairs_and_handles_vertex_budget():
    encoder = PolyBuildingEncoder(8)
    invalid = Polygon([(4, 4), (20, 20), (4, 20), (20, 4)])
    targets = encoder.encode(VectorCollection([PolygonFeature(box(-10, -10, 30, 30)), PolygonFeature(invalid)]), 24, 24)
    assert len(targets["poly_coords"]) >= 2 and torch.isfinite(targets["poly_coords"]).all()
    ring = Polygon(np.stack([32 + 10 * np.cos(np.arange(20) * np.pi / 10),
                             32 + 10 * np.sin(np.arange(20) * np.pi / 10)], -1))
    budget = encoder.encode(VectorCollection([PolygonFeature(ring)]), 64, 64)
    assert budget["poly_coords"].shape == (1, 8, 2) and budget["corner_targets"].sum() == 8
    with pytest.raises(ValueError):
        PolyBuildingEncoder(2)


def test_transformer_position_shapes_and_backward():
    features = torch.randn(2, 16, 3, 5, requires_grad=True)
    position = PositionEmbeddingSine2D(16)(features)
    assert position.shape == features.shape and torch.isfinite(position).all()
    assert not torch.equal(position[:, :, 0, 0], position[:, :, 1, 0])
    transformer = PolygonQueryTransformer(16, 4, 4, 1, 1, 32, 0)
    output = transformer(features)
    assert output.shape == (2, 4, 16)
    output.square().mean().backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0


@pytest.mark.parametrize("height,width", [(64, 80), (65, 81)])
@pytest.mark.parametrize("parts", [[[SQUARE], []], [[SQUARE], [L_SHAPE]], [[], []]])
def test_forward_loss_backward_and_postprocess(height, width, parts):
    model = build_model(SMALL)
    batch = _batch(parts, height, width)
    outputs = model.forward_raw(batch["image"])
    assert outputs["class_logits"].shape == (2, 4, 2)
    assert outputs["poly_coords"].shape == (2, 4, 8, 2)
    assert outputs["corner_logits"].shape == (2, 4, 8)
    assert ((outputs["poly_coords"] >= 0) & (outputs["poly_coords"] <= 1)).all()
    torch.testing.assert_close(outputs["image_size"], torch.tensor([[height, width]] * 2, dtype=torch.float32))
    losses = model.compute_loss(outputs, batch)
    assert set(losses) == {"loss", "loss_class", "loss_coords", "loss_corner"}
    assert all(loss.ndim == 0 and torch.isfinite(loss) for loss in losses.values())
    losses["loss"].backward()
    for module in (model.backbone, model.transformer, model.class_head, model.coord_head, model.corner_head):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        if any(parts) or module in (model.backbone, model.transformer, model.class_head):
            assert sum(g.abs().sum() for g in gradients) > 0
    model.eval()
    result = model.postprocess({key: value.detach() for key, value in outputs.items()}, batch)
    assert len(result) == 2
    assert all(collection.coord_space == "pixel" for collection in result)
    assert all(feature.geometry.is_valid for collection in result for feature in collection)


@pytest.mark.parametrize("shape", [SQUARE, L_SHAPE])
def test_perfect_synthetic_prediction_recovers_geometry_and_corner_scores(shape):
    model = build_model(SMALL)
    batch = _batch([[shape]])
    targets = batch["poly_coords"]
    outputs = {"class_logits": torch.tensor([[[-12., 12.], [12., -12.], [12., -12.], [12., -12.]]]),
               "poly_coords": torch.zeros(1, 4, 8, 2), "corner_logits": torch.full((1, 4, 8), -12.),
               "image_size": torch.tensor([[64., 80.]])}
    outputs["poly_coords"][0, 0] = targets[0, 0]
    outputs["corner_logits"][0, 0] = (batch["corner_targets"][0, 0] * 2 - 1) * 12
    for metadata in (None, batch):
        result = model.postprocess(outputs, metadata)[0]
        assert len(result) == 1 and isinstance(result[0], PolygonFeature)
        prediction = result[0].geometry
        assert prediction.intersection(shape).area / prediction.union(shape).area > .99
        assert len(result[0].corner_scores) == len(prediction.exterior.coords) - 1
        assert np.all(result[0].corner_scores > .99)
    outputs["corner_logits"].fill_(-12)
    assert len(model.postprocess(outputs)[0]) == 0


def test_loss_shift_alignment_and_invalid_vertex_padding():
    model = build_model(SMALL)
    batch = _batch([[SQUARE]])
    outputs = model(batch["image"])
    outputs["poly_coords"] = batch["poly_coords"].repeat(1, 4, 1, 1).detach().requires_grad_()
    reference = model.compute_loss(outputs, batch)
    assert reference["loss_coords"] == 0
    shifted = dict(batch)
    for key in ("poly_coords", "corner_targets", "vertex_valid"):
        shifted[key] = batch[key].roll(3, dims=2)
    actual = model.compute_loss(outputs, shifted)
    torch.testing.assert_close(actual["loss_coords"], reference["loss_coords"])
    torch.testing.assert_close(actual["loss_corner"], reference["loss_corner"])
    shifted["vertex_valid"][0, 0, 0] = False
    shifted["poly_coords"][0, 0, 0] = float("nan")
    shifted["corner_targets"][0, 0, 0] = float("nan")
    loss = model.compute_loss(outputs, shifted)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_onnx_export_dynamic_batch_size_and_parity(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = build_model(SMALL)
    path = str(tmp_path / "polybuilding.onnx")
    metadata = export_onnx(model, path, tile_size=64, dynamic_size=True)
    assert metadata["max_abs_error"] < 1e-6
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert not any("Memcpy" in node.op_type for node in graph.graph.node)
    image = torch.randn(2, 3, 65, 81)
    assert verify_onnx(path, model, image, metadata["output_names"]) < 1e-6
    with torch.no_grad():
        size = model.forward_raw(image)["image_size"]
    torch.testing.assert_close(size, torch.tensor([[65, 81], [65, 81]], dtype=image.dtype), rtol=0, atol=0)
    assert metadata["output_names"] == ["class_logits", "poly_coords", "corner_logits", "image_size"]


def test_yaml_config_registry_and_build():
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/polygon/polybuilding_crowdai.yaml"))
    assert cfg.model.pretrained is False
    model = build_model(cfg.model.to_dict()).eval()
    encoder = build_encoder(cfg.encoder.to_dict())
    assert isinstance(model, PolyBuildingVectorizer) and isinstance(encoder, PolyBuildingEncoder)
    assert MODELS.get("polybuilding") is PolyBuildingVectorizer
    assert model.default_encoder == cfg.encoder.type
    assert model.num_vertices == encoder.num_vertices
    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 64, 64))
    assert outputs["poly_coords"].shape == (1, cfg.model.num_queries, cfg.model.num_vertices, 2)


DEFORM = dict(SMALL, architecture="deformable", num_decoder_layers=2, num_sampling_points=2)


@pytest.mark.parametrize("parts", [[[], []], [[SQUARE, L_SHAPE], []]])
def test_deformable_cpu_autocast_empty_and_ragged_targets(parts):
    from earthvec.models.polygon.polybuilding.matcher import batch_targets

    model = build_model(DEFORM)
    batch = _batch(parts)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(batch)
        losses = model.compute_loss(out, batch)
    assert out["poly_coords"].dtype == torch.bfloat16
    targets = batch_targets(batch, out)
    assert all(t["poly_coords"].dtype == torch.float32 for t in targets)
    assert all(torch.isfinite(v) for v in losses.values())
    for name in ("loss_bbox", "loss_giou"):
        assert (losses[name].item() > 0) == bool(parts[0])
    losses["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_phase_and_step_lr_resume_at_boundary(tmp_path):
    from earthvec.engine.trainer import Trainer

    batch = _batch([[SQUARE]])
    samples = [{k: v[0] for k, v in batch.items()}]
    options = dict(device="cpu", work_dir=str(tmp_path), num_workers=0, batch_size=1, optimizer="sgd",
                   lr=1e-5, scheduler="step", step_size=1, phase1_epochs=1, checkpoint_ext=".pt", save_best=False)
    first = Trainer(build_model(DEFORM), samples, epochs=1, **options)
    assert first.fit()["training_phase"] == 1
    assert first.optimizer.param_groups[0]["lr"] == pytest.approx(options["lr"])
    assert not (tmp_path / "best.pt").exists()
    resumed = Trainer(build_model(dict(DEFORM, training_phase=1)), samples, epochs=2,
                      resume=str(tmp_path / "last.pt"), **options)
    record = resumed.fit()
    assert resumed.raw_model.training_phase == record["training_phase"] == 2
    assert resumed.global_step == 2 and resumed.best == record["train_loss"]


def test_deformable_pixel_centers_and_joint_level_normalization():
    from earthvec.models.polygon.polybuilding import MultiScaleDeformableAttention

    attn = MultiScaleDeformableAttention(4, 2, 2, 1)
    with torch.no_grad():
        for projection in (attn.value_proj, attn.output_proj):
            projection.weight.copy_(torch.eye(4))
        attn.sampling_offsets.bias.zero_()
    values = torch.arange(5.).reshape(1, 5, 1).expand(-1, -1, 4)
    reference = torch.tensor([[[.25, .25], [.75, .75]]])
    result = attn(torch.zeros(1, 2, 4), reference, values, [(2, 2), (1, 1)], torch.tensor([[[2, 2], [1, 1]]]))
    # The 1x1 plane receives 0.75**2 of its value at both positions under zero padding.
    torch.testing.assert_close(result, torch.tensor([[[1.125] * 4, [2.625] * 4]]))


@pytest.mark.parametrize("empty", [False, True])
def test_four_scale_decoder_auxiliary_gradients_and_boxes(empty):
    model = build_model(DEFORM)
    batch = _batch([[] if empty else [SQUARE, L_SHAPE], []], 65, 81)
    levels = model.input_proj(model.backbone(batch["image"]))
    assert [x.shape[-2:] for x in levels] == [(9, 11), (5, 6), (3, 3), (2, 2)]
    out = model(batch)
    assert len(out["aux_outputs"]) == 1
    assert out["pred_boxes"].shape == (2, 4, 4)
    assert ((out["pred_boxes"] >= 0) & (out["pred_boxes"] <= 1)).all()
    losses = model.compute_loss(out, batch)
    assert all(torch.isfinite(v) for v in losses.values())
    for key in ("class", "bbox", "giou", "corner", "coords"):
        assert f"loss_{key}_aux_0" in losses
    criterion = model.criterion
    final = criterion({k: v for k, v in out.items() if k != "aux_outputs"}, batch)["loss"]
    aux = criterion(out["aux_outputs"][0], batch)["loss"]
    torch.testing.assert_close(losses["loss"], final + aux)
    losses["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    if empty:
        assert losses["loss_bbox"] == losses["loss_giou"] == 0
    else:
        assert losses["loss_giou"] > 0 and losses["loss_bbox"] > 0
        for layer in [*model.transformer.encoder, *model.transformer.decoder]:
            assert layer.attn.sampling_offsets.weight.grad.abs().sum() > 0
            assert layer.attn.attention_weights.weight.grad.abs().sum() > 0
        assert model.bbox_head[-1].weight.grad.abs().sum() > 0
        for layer in [*model.input_proj.projections, model.input_proj.extra]:
            assert layer[0].weight.grad.abs().sum() > 0


def test_generalized_iou_and_box_only_assignment():
    from earthvec.models.polygon.polybuilding.matcher import generalized_box_iou, polygon_boxes

    points = torch.tensor([[[0., 0.], [.25, .25], [float("nan"), 0]],
                           [[.75, 0.], [1., .25], [0., 0.]]])
    mask = torch.tensor([[True, True, False]] * 2)
    boxes = polygon_boxes(points, mask)
    torch.testing.assert_close(boxes[0], torch.tensor([.125, .125, .25, .25]))
    torch.testing.assert_close(generalized_box_iou(boxes, boxes), torch.tensor([[1., -.5], [-.5, 1.]]))
    out = {"pred_boxes": boxes.flip(0)[None], "poly_coords": torch.zeros(1, 2, 3, 2),
           "class_logits": torch.zeros(1, 2, 2)}
    target = {"poly_coords": points, "poly_valid": torch.ones(2).bool(), "vertex_valid": mask}
    for bbox, giou in [(0, 1), (1, 0)]:
        matcher = PolygonHungarianMatcher(0, 0, bbox, giou)
        assert matcher(out, [target])[0][1].tolist() == [1, 0]


def test_uniform_sampling_two_training_phases():
    shape = Polygon([(11, 7), (47, 9), (52, 33), (8, 40)])
    targets = PolyBuildingEncoder(8, uniform_sampling=True).encode(VectorCollection([PolygonFeature(shape)]), 64, 64)
    assert targets["corner_targets"].sum() == 4
    torch.testing.assert_close(targets["poly_coords"][0, 0] * 64, torch.tensor([11., 7.]))
    assert Polygon(targets["poly_coords"][0].numpy()).is_valid
    batch = {k: v[None] for k, v in targets.items()}
    model = build_model(dict(DEFORM, aux_loss=False, training_phase=1))
    outputs = model(torch.randn(1, 3, 64, 64))
    assert "aux_outputs" not in outputs
    outputs["corner_logits"] = torch.full_like(outputs["corner_logits"], 10.)
    phase1 = model.compute_loss(outputs, batch)
    model.criterion.training_phase = 2
    phase2 = model.compute_loss(outputs, batch)
    assert phase1["loss_corner"] < 0.001 and phase2["loss_corner"] > 4
    for name in ("loss_coords", "loss_class", "loss_bbox", "loss_giou"):
        torch.testing.assert_close(phase1[name], phase2[name])


def test_deformable_prior_and_reference_residuals():
    torch.manual_seed(7)
    model = build_model(DEFORM)
    prior = model.class_head.bias.softmax(0)
    torch.testing.assert_close(prior, torch.tensor([.99, .01]))
    for head in (model.bbox_head, model.coord_head):
        assert not head[-1].bias.count_nonzero()
        assert 0 < head[-1].weight.abs().max() < .01

    image = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        levels = model.input_proj(model.backbone(image))
        layers, ref = model.transformer(levels, return_reference=True)
        assert isinstance(model.transformer(levels), list)
        for head in (model.coord_head, model.bbox_head):
            head[-1].weight.zero_()
        model.bbox_head[-1].bias.copy_(torch.tensor([0., 0., 1., -1.]))
        assert len(layers) == 2

    outputs = model(image)
    for out in [outputs, *outputs["aux_outputs"]]:
        foreground = out["class_logits"].softmax(-1)[..., 1]
        torch.testing.assert_close(foreground, torch.full_like(foreground, .01))
        torch.testing.assert_close(out["pred_boxes"][..., :2], ref)
        torch.testing.assert_close(out["poly_coords"], ref[:, :, None, :].expand_as(out["poly_coords"]))
        sizes = out["pred_boxes"][..., 2:]
        torch.testing.assert_close(sizes, torch.tensor([1., -1.]).sigmoid().expand_as(sizes))
    # Zero residual weights isolate the direct gradient through the reference.
    outputs["poly_coords"].sum().backward()
    assert model.transformer.reference.weight.grad.abs().sum() > 0


def test_deformable_losses_invariant_to_vertex_budget():
    criterion = PolyBuildingLoss(deformable=True)
    square = torch.tensor([[.25, .25], [.25, .75], [.75, .75], [.75, .25]])
    for n in (8, 96, 192):
        batch = dict(poly_coords=square.repeat(n // 4, 1)[None, None],
                     poly_valid=torch.ones(1, 1, dtype=torch.bool),
                     vertex_valid=torch.ones(1, 1, n, dtype=torch.bool),
                     corner_targets=torch.zeros(1, 1, n))
        outputs = dict(poly_coords=torch.full((1, 1, n, 2), .5), corner_logits=torch.zeros(1, 1, n),
                       class_logits=torch.tensor([[[.99, .01]]]).log(),
                       pred_boxes=torch.tensor([[[.75, .75, .25, .25]]]))
        losses = criterion(outputs, batch)
        assert losses["loss_coords"].item() == pytest.approx(.5)
        assert losses["loss_corner"].item() == pytest.approx(np.log(2))
        assert all(.1 < losses["loss_" + key] < 2 for key in ("coords", "corner", "class", "bbox", "giou"))
        if n == 8:
            baseline = losses
        else:
            torch.testing.assert_close(losses, baseline)


@pytest.mark.parametrize("deformable", [False, True])
def test_zero_image_batch_keeps_zero_gradients(deformable):
    outputs = dict(poly_coords=torch.empty(0, 2, 8, 2), class_logits=torch.empty(0, 2, 2),
                   corner_logits=torch.empty(0, 2, 8))
    if deformable:
        outputs["pred_boxes"] = torch.empty(0, 2, 4)
    for t in outputs.values():
        t.requires_grad_()
    losses = PolyBuildingLoss(deformable=deformable)(outputs, {})
    assert all(x == 0 for x in losses.values())
    losses["loss"].backward()
    assert all(t.grad is not None for t in outputs.values())


def test_deformable_one_cost_transfer_per_layer(monkeypatch):
    b, q, n = 64, 4, 8
    batch = _batch([[SQUARE, L_SHAPE], [], [SQUARE], []] * (b // 4))
    layer = dict(poly_coords=torch.rand(b, q, n, 2), class_logits=torch.randn(b, q, 2),
                 corner_logits=torch.randn(b, q, n), pred_boxes=torch.rand(b, q, 4))
    transfers = []
    cpu = torch.Tensor.cpu

    def track(tensor, *args, **kwargs):
        assert tensor.is_contiguous()
        transfers.append(tensor.shape)
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", track)
    criterion = PolyBuildingLoss(deformable=True)
    criterion(dict(layer, aux_outputs=[layer] * 5), batch)
    assert transfers == [(b, q + 1, 2)] * 6


@pytest.mark.parametrize("deformable", [False, True])
def test_ragged_matches_losses_and_gradients_against_per_image_reference(deformable):
    from scipy.optimize import linear_sum_assignment
    from torch.nn import functional as F

    from earthvec.models.polygon.polybuilding.matcher import batch_targets, generalized_box_iou, polygon_boxes

    torch.manual_seed(41)
    b, q, n = 4, 3, 8
    batch = _batch([[SQUARE], [], [L_SHAPE, SQUARE, SQUARE], [L_SHAPE] * 5])
    batch["poly_valid"][2][1] = False
    batch["vertex_valid"][2][0, 3:] = False
    batch["vertex_valid"][3][2] = False
    for i in (2, 3):
        mask = ~batch["vertex_valid"][i] | ~batch["poly_valid"][i][:, None]
        batch["poly_coords"][i][mask] = float("nan")
        batch["corner_targets"][i][mask] = float("nan")
    outputs = dict(poly_coords=torch.rand(b, q, n, 2), class_logits=torch.randn(b, q, 2),
                   corner_logits=torch.randn(b, q, n))
    if deformable:
        outputs["pred_boxes"] = torch.rand(b, q, 4)
    for t in outputs.values():
        t.requires_grad_()
    criterion = PolyBuildingLoss(deformable=deformable)
    targets = batch_targets(batch, outputs)
    matches = criterion.matcher(outputs, targets)
    labels = torch.zeros(b, q, dtype=torch.long)
    coords = corner = bbox = giou = 0.
    count = 0
    for i, (rows, objects, shifts) in enumerate(matches):
        target = targets[i]
        valid = target["vertex_valid"]
        usable = torch.where(target["poly_valid"] & valid.any(-1))[0]
        if not len(usable):
            assert not len(rows)
            continue
        if deformable:
            gt = polygon_boxes(target["poly_coords"][usable], valid[usable])
            boxes = outputs["pred_boxes"][i]
            p = outputs["class_logits"][i].softmax(-1)[:, 1]
            cls = -.25 * (1 - p).square() * p.log() + .75 * p.square() * (1 - p).log()
            cost = 2 * cls[:, None] + 5 * torch.cdist(boxes, gt, p=1) - 2 * generalized_box_iou(boxes, gt)
            r, c = linear_sum_assignment(cost.detach().numpy())
            np.testing.assert_array_equal(rows.numpy(), r)
            torch.testing.assert_close(objects, usable[c])
            assert not shifts.any()
        labels[i, rows] = 1
        for row, obj, shift in zip(rows, objects, shifts):
            slots = (torch.arange(n) + shift) % n
            slots = slots[valid[obj, slots]]
            keep = valid[obj].roll(-int(shift))
            points = target["poly_coords"][obj, slots]
            coords = coords + (outputs["poly_coords"][i, row, keep] - points).abs().sum()
            corner = corner + F.binary_cross_entropy_with_logits(
                outputs["corner_logits"][i, row, keep], target["corner_targets"][obj, slots], reduction="sum"
            )
            count += len(slots)
            if deformable:
                gt = polygon_boxes(points, torch.ones(len(points), dtype=torch.bool))
                pred = outputs["pred_boxes"][i, row]
                bbox = bbox + (pred - gt).abs().sum()
                giou = giou + 1 - generalized_box_iou(pred[None], gt[None])[0, 0]

    logits = outputs["class_logits"].transpose(1, 2)
    expected = {"loss_corner": corner / count, "loss_coords": coords / (count if deformable else 2 * count)}
    if deformable:
        matched = labels.sum()
        ce = F.cross_entropy(logits, labels, reduction="none")
        alpha = torch.where(labels.bool(), .25, .75)
        expected.update(loss_class=(alpha * (1 - (-ce).exp()).square() * ce).sum() / matched,
                        loss_bbox=bbox / matched, loss_giou=giou / matched)
    else:
        assert any(shifts.any() for _, _, shifts in matches)
        expected["loss_class"] = F.cross_entropy(logits, labels, weight=criterion.class_weights)
    expected["loss"] = sum(criterion.loss_weights[k[5:]] * v for k, v in expected.items())
    actual = criterion(outputs, batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    gradients = [torch.autograd.grad(loss["loss"], tuple(outputs.values())) for loss in (actual, expected)]
    torch.testing.assert_close(*gradients, rtol=0, atol=1e-5)


def test_corner_nms_wraps_ring_and_filters_straight_edge_neighbors():
    from earthvec.models.polygon.polybuilding import corner_nms_1d

    logits = torch.tensor([10., 6., 9., -6., 9., -6., 9., 7.])
    assert np.flatnonzero(corner_nms_1d(logits.numpy())).tolist() == [0, 2, 4, 6]
    coords = _batch([[SQUARE]])["poly_coords"]
    out = {"corner_logits": logits[None, None], "class_logits": torch.tensor([[[-8., 8.]]]),
           "poly_coords": coords, "image_size": torch.tensor([[64, 80]])}
    model = build_model(DEFORM)
    assert model.postprocess(out)[0][0].geometry.hausdorff_distance(SQUARE) < 1e-6
    assert len(model.postprocess(out)[0][0].corner_scores) == 4
    model.corner_nms = False
    assert len(model.postprocess(out)[0][0].corner_scores) == 6


def test_deformable_opset17_dynamic_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = build_model(DEFORM).eval()
    path = str(tmp_path / "multi.onnx")
    meta = export_onnx(model, path, tile_size=64, dynamic_size=True, opset=17)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert sum(n.op_type == "GridSample" for n in graph.graph.node) == 12
    assert "pred_boxes" in meta["output_names"] and "aux_outputs" not in meta["output_names"]
    assert meta["max_abs_error"] < 1e-4
    assert verify_onnx(path, model, torch.randn(2, 3, 81, 97), meta["output_names"]) < 1e-4


@pytest.mark.parametrize("dataset", ["crowdai", "inria"])
def test_polybuilding_paper_config(dataset):
    cfg = load_config(str(Path(__file__).resolve().parents[1] / f"configs/polygon/polybuilding_{dataset}_paper.yaml"))
    assert cfg.model.pretrained and cfg.train.phase1_epochs == 100 and cfg.train.epochs == 150
    model = build_model(dict(cfg.model.to_dict(), pretrained=False))
    assert model.architecture == "deformable"
    assert model.corner_nms and (model.score_threshold, model.corner_threshold) == (0.10, 0.05)
    assert model.num_queries == 300 and model.num_vertices == build_encoder(cfg.encoder.to_dict()).num_vertices == 96
    assert len(model.transformer.encoder) == len(model.transformer.decoder) == 6
    assert cfg.infer.tile_size == 320 and cfg.data.train.type == dataset
