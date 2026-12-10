"""Train a polygon vectorization model (HiSup / FFL / HoliTracer / PolyWorld / PolyBuilding / SegPolygon).

Example:
    python examples/train_polygon.py --config configs/polygon/hisup_crowdai.yaml \
        --work-dir runs/hisup_crowdai
"""

from __future__ import annotations

import argparse

import earthvec as ev
from earthvec.cli import build_datasets_from_config
from earthvec.metrics import make_model_evaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a polygon vectorization model")
    parser.add_argument("--config", "-c", required=True)
    parser.add_argument("--work-dir", default="runs/polygon_exp")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--override", "-o", nargs="*", default=[])
    args = parser.parse_args()

    cfg = ev.load_config(args.config, args.override)
    model = ev.build_model(cfg.model.to_dict())
    train_ds, val_ds = build_datasets_from_config(cfg, model)

    evaluator = make_model_evaluator("polygon", metrics=["iou", "ap", "ciou", "polis"]) if val_ds is not None else None
    tcfg = dict(cfg.train.to_dict()) if cfg.get("train") else {}
    tcfg.pop("type", None)
    work_dir = args.work_dir or tcfg.pop("work_dir", None) or "runs/polygon_exp"
    tcfg.pop("work_dir", None)
    trainer = ev.Trainer(
        model,
        train_ds,
        val_ds,
        work_dir=work_dir,
        device=args.device,
        evaluator=evaluator,
        config=cfg.to_dict(),
        **tcfg,
    )
    summary = trainer.fit()
    print("Training complete:", summary)


if __name__ == "__main__":
    main()
