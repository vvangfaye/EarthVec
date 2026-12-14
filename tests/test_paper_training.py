"""CPU training through the CLI dataset builder, Trainer and the paper checkpoint loader.

Set EARTHVEC_TRAIN_DATA_ROOT to the benchmark collection for full paper models
and real samples (requires cached ImageNet weights). Offline runs use tiny fixtures.
"""

import json
import math
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import Subset

from earthvec.cli import build_datasets_from_config
from earthvec.core.config import load_config
from earthvec.datasets import build_dataset
from earthvec.engine.trainer import Trainer
from earthvec.models import build_model
from tools.reproduce.eval_paper import load_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _fixture(root, dataset):
    image = np.full((64, 64, 3), 127, np.uint8)
    if dataset == "crowdai":
        folder = root / "val"
        (folder / "images").mkdir(parents=True)
        images = [dict(id=i, file_name=f"{i}.png", width=64, height=64) for i in range(2)]
        for item in images:
            assert cv2.imwrite(str(folder / "images" / item["file_name"]), image)
        ann = dict(id=1, image_id=0, category_id=100, segmentation=[[4, 4, 40, 4, 40, 40, 4, 40]])
        (folder / "annotation-small.json").write_text(json.dumps(dict(images=images, annotations=[ann])))
        return [
            "model.pretrained=false",
            "model.backbone=resnet18",
            "model.hidden_dim=32",
            "model.num_encoder_layers=1",
            "model.num_decoder_layers=2",
            "model.num_queries=8",
        ]
    city = dataset == "cityscale"
    folder = root / ("20cities" if city else "RGB_1.0_meter")
    folder.mkdir(parents=True)
    (root / "data_split.json").write_text(json.dumps(dict(train=[1], validation=[2], test=[3])))
    for i in (1, 2, 3):
        rgb = f"region_{i}_sat.png" if city else f"{i}__rgb.png"
        label = f"region_{i}_refine_gt_graph.p" if city else f"{i}__gt_graph.p"
        assert cv2.imwrite(str(folder / rgb), image)
        (folder / label).write_bytes(pickle.dumps({(12, 8): [(12, 30)]}))
    return ["model.backbone={type: dla_sat2graph, base_channels: 2}", "data.tile_size=64"]


@pytest.mark.parametrize("dataset", ["cityscale", "spacenet", "crowdai"])
def test_paper_training_and_strict_reload(dataset, tmp_path):
    collection = os.getenv("EARTHVEC_TRAIN_DATA_ROOT")
    polygon = dataset == "crowdai"
    folder = {"cityscale": "cityscale/data", "spacenet": "spacenet_1m", "crowdai": "crowdai"}[dataset]
    root = Path(collection or tmp_path) / folder
    config = "polygon/polybuilding" if polygon else "line/sat2graph"
    overrides = [f"data.train.root={root}", f"data.val.root={root}"]
    if not collection:
        overrides.extend(_fixture(root, dataset))
    if polygon:
        overrides.extend(
            ["data.train.split=val", "data.train.small=true", "data.val.small=true", "train.phase1_epochs=1"]
        )
    cfg = load_config(str(CONFIGS / f"{config}_{dataset}_paper.yaml"), overrides)
    torch.manual_seed(2333)
    model = build_model(cfg.model.to_dict())
    train, val = build_datasets_from_config(cfg, model)
    if polygon:
        assert len(train) == len(val) == (1820 if collection else 2)
        assert val[0]["poly_coords"].shape[1:] == (96, 2)
    else:
        test = build_dataset(dict(type=cfg.data.train.type, root=str(root), split="test", tile_size=None))
        expected = (144, 9, 27) if dataset == "cityscale" else (2040, 127, 382)
        assert tuple(len(d.image_paths) for d in (train, val, test)) == (expected if collection else (1, 1, 1))
        assert val[0]["gte"].shape == (19, cfg.data.tile_size, cfg.data.tile_size)
        assert val[0]["gte"][0].sum() > 0

    size = 2 if polygon else 1
    options = dict(cfg.train.to_dict(), epochs=2 if polygon else 1, batch_size=size, num_workers=0)
    with TemporaryDirectory(dir=tmp_path) as work:
        trainer = Trainer(
            model,
            Subset(train, range(size)),
            Subset(val, [0]),
            work_dir=work,
            device="cpu",
            config=cfg.to_dict(),
            **options,
        )
        weight = next(model.parameters())
        before = weight.detach().clone()
        record = trainer.fit()
        assert trainer.global_step == options["epochs"]
        assert torch.isfinite(weight).all() and not torch.equal(before, weight)
        assert math.isfinite(record["train_loss"]) and math.isfinite(record["val_loss"])
        if polygon:
            assert [row["training_phase"] for row in trainer.history] == [1, 2]
            assert model.training_phase == 2 and trainer.best == record["val_loss"]
            assert record["train_loss_bbox"] > 0 and record["train_loss_giou"] > 0
        else:
            assert record["train_loss_evec"] > 0
        for filename in ("best.pt", "last.pt"):
            restored = load_model(cfg.model.type, cfg.model.to_dict(), [Path(work) / filename])
            state = restored.state_dict()
            assert all(torch.equal(tensor, state[key]) for key, tensor in model.state_dict().items())
            del restored, state
