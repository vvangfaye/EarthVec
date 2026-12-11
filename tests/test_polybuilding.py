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
