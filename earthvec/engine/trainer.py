"""Unified training loop: CPU / single GPU / multi-GPU DDP (torchrun), AMP, schedulers,
gradient clipping, checkpointing, early stopping and optional vector-metric validation."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from earthvec.core.config import save_config
from earthvec.datasets.base import collate_fn

from .hooks import Hook

logger = logging.getLogger("earthvec.trainer")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _move(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _dist_info() -> tuple:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    return world, rank, local


class Trainer:
    """Train any :class:`~earthvec.models.base.BaseVectorizer`.

    Parameters
    ----------
    model, train_dataset, val_dataset:
        Datasets must return EarthVec sample dicts (see :mod:`earthvec.datasets`).
    evaluator:
        Optional callable ``(model, val_loader, device) -> dict`` (e.g.
        :func:`earthvec.metrics.evaluator.evaluate_model`); its results are logged and can be
        monitored for checkpoint selection.
    monitor, monitor_mode:
        Metric used to select the best checkpoint (default ``val_loss``, minimized).
    phase1_epochs:
        For two-phase models, switch supervision after this many epochs. Zero
        leaves the model's configured phase unchanged.
    save_best, checkpoint_ext:
        Save the best weights alongside periodic last checkpoints. The default
        extension is ``.pth``. Paper training configs select ``.pt``.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        work_dir: str = "runs/exp",
        epochs: int = 50,
        batch_size: int = 8,
        val_batch_size: Optional[int] = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        optimizer: str = "adamw",
        scheduler: Optional[str] = "cosine",
        warmup_epochs: float = 0.0,
        min_lr_ratio: float = 0.01,
        step_size: int = 30,
        gamma: float = 0.1,
        amp: bool = True,
        grad_clip: Optional[float] = None,
        accumulate_steps: int = 1,
        num_workers: int = 4,
        device: Optional[str] = "auto",
        seed: int = 2333,
        log_interval: int = 20,
        val_interval: int = 1,
        save_interval: int = 1,
        early_stopping_patience: Optional[int] = None,
        monitor: str = "val_loss",
        monitor_mode: str = "min",
        evaluator: Optional[Callable[..., Dict[str, float]]] = None,
        resume: Optional[str] = None,
        hooks: Optional[Sequence[Hook]] = None,
        config: Optional[Dict[str, Any]] = None,
        max_steps_per_epoch: Optional[int] = None,
        sync_bn: bool = True,
        phase1_epochs: int = 0,
        save_best: bool = True,
        checkpoint_ext: str = ".pth",
    ) -> None:
        self.world_size, self.rank, self.local_rank = _dist_info()
        self.distributed = self.world_size > 1
        if self.distributed and not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
            dist.init_process_group(backend=backend, init_method="env://")
        if device in (None, "auto"):
            device = f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        set_seed(seed + self.rank)

        self.raw_model = model.to(self.device)
        if self.distributed:
            if sync_bn and self.device.type == "cuda":
                self.raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(self.raw_model)
            self.model: nn.Module = nn.parallel.DistributedDataParallel(
                self.raw_model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        else:
            self.model = self.raw_model

        self.work_dir = work_dir
        self.epochs = int(epochs)
        if not isinstance(phase1_epochs, int) or phase1_epochs < 0:
            raise ValueError("phase1_epochs must be a nonnegative integer")
        if phase1_epochs and not hasattr(self.raw_model, "set_training_phase"):
            raise ValueError("phase1_epochs requires a model with set_training_phase")
        self.phase1_epochs = phase1_epochs
        if checkpoint_ext not in (".pt", ".pth"):
            raise ValueError("checkpoint_ext must be .pt or .pth")
        self.checkpoint_ext = checkpoint_ext
        self.save_best = save_best
        self.amp = bool(amp) and self.device.type == "cuda"
        self.grad_clip = grad_clip
        self.accumulate_steps = max(1, int(accumulate_steps))
        self.log_interval = log_interval
        self.val_interval = max(1, int(val_interval))
        self.save_interval = max(1, int(save_interval))
        self.patience = early_stopping_patience
        self.monitor, self.monitor_mode = monitor, monitor_mode
        self.evaluator = evaluator
        self.hooks: List[Hook] = list(hooks or [])
        self.max_steps_per_epoch = max_steps_per_epoch

        self.train_sampler = DistributedSampler(train_dataset, shuffle=True) if self.distributed else None
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=self.train_sampler is None,
            sampler=self.train_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=self.device.type == "cuda",
            drop_last=len(train_dataset) > batch_size,
            persistent_workers=num_workers > 0,
        )
        self.val_loader = None
        if val_dataset is not None:
            vs = DistributedSampler(val_dataset, shuffle=False) if self.distributed else None
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=val_batch_size or batch_size,
                shuffle=False,
                sampler=vs,
                num_workers=num_workers,
                collate_fn=collate_fn,
            )

        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        self.optimizer = self._build_optimizer(optimizer, params, lr, weight_decay)
        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / self.accumulate_steps))
        if max_steps_per_epoch:
            steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
        self.scheduler = self._build_scheduler(
            scheduler, steps_per_epoch, warmup_epochs, min_lr_ratio, step_size, gamma
        )
        self.scaler = (
            torch.amp.GradScaler(self.device.type, enabled=self.amp)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=self.amp)
        )

        self.epoch = 0
        self.global_step = 0
        self.best: Optional[float] = None
        self.bad_epochs = 0
        self.history: List[Dict[str, Any]] = []
        if self.is_main:
            os.makedirs(work_dir, exist_ok=True)
            if config is not None:
                save_config(config, os.path.join(work_dir, "config.yaml"))
        if resume:
            self.load(resume)

    # ------------------------------------------------------------------ #
    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @staticmethod
    def _build_optimizer(name: str, params, lr: float, wd: float) -> torch.optim.Optimizer:
        name = name.lower()
        if name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        if name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=wd)
        if name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
        raise ValueError(f"Unknown optimizer {name!r}")

    def _build_scheduler(self, name, steps_per_epoch, warmup_epochs, min_lr_ratio, step_size, gamma):
        if not name or name == "none":
            return None
        total = self.epochs * steps_per_epoch
        warm = int(warmup_epochs * steps_per_epoch)
        if name == "cosine":

            def f(step: int) -> float:
                if step < warm:
                    return (step + 1) / max(1, warm)
                t = (step - warm) / max(1, total - warm)
                return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

        elif name == "poly":

            def f(step: int) -> float:
                if step < warm:
                    return (step + 1) / max(1, warm)
                return max(min_lr_ratio, (1 - (step - warm) / max(1, total - warm)) ** 0.9)

        elif name == "step":

            def f(step: int) -> float:
                # Restart the step schedule when switching to corner refinement.
                epoch = step // steps_per_epoch
                if epoch >= self.phase1_epochs:
                    epoch -= self.phase1_epochs
                return gamma ** (epoch // step_size)

        else:
            raise ValueError(f"Unknown scheduler {name!r}")
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, f)

    # ------------------------------------------------------------------ #
    def fit(self) -> Dict[str, Any]:
        """Run the full training loop and return the final log record."""
        self._call("on_train_begin")
        record: Dict[str, Any] = {}
        for epoch in range(self.epoch, self.epochs):
            self.epoch = epoch
            if self.phase1_epochs:
                phase = 1 if epoch < self.phase1_epochs else 2
                self.raw_model.set_training_phase(phase)
                if epoch == self.phase1_epochs:
                    # The corner targets change, so phase 1 losses cannot select a phase 2 checkpoint.
                    self.best, self.bad_epochs = None, 0
            if hasattr(self.raw_model, "set_epoch"):
                self.raw_model.set_epoch(epoch)
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            t0 = time.time()
            train_stats = self.train_one_epoch()
            record = {"epoch": epoch + 1, "time": round(time.time() - t0, 2), **{f"train_{k}": v for k, v in train_stats.items()}}
            if self.phase1_epochs:
                record["training_phase"] = phase
            record["lr"] = self.optimizer.param_groups[0]["lr"]
            if self.val_loader is not None and (epoch + 1) % self.val_interval == 0:
                record.update(self.validate())
            self.history.append(record)
            stop = self._end_epoch(record)
            self._call("on_epoch_end", record)
            if stop:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break
        self.epoch = self.epochs
        self._call("on_train_end", record)
        return record

    def train_one_epoch(self) -> Dict[str, float]:
        self.model.train()
        sums: Dict[str, float] = {}
        n = 0
        self.optimizer.zero_grad(set_to_none=True)
        pending = 0
        for i, batch in enumerate(self.train_loader):
            if self.max_steps_per_epoch and i >= self.max_steps_per_epoch * self.accumulate_steps:
                break
            batch = _move(batch, self.device)
            with torch.autocast(self.device.type, enabled=self.amp):
                outputs = self.model(batch)
                losses = self.raw_model.compute_loss(outputs, batch)
            loss = losses["loss"] / self.accumulate_steps
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {self.global_step}: {losses}")
            self.scaler.scale(loss).backward()
            pending += 1
            if pending == self.accumulate_steps:
                self._optimizer_step()
                pending = 0
            for k, v in losses.items():
                if isinstance(v, torch.Tensor) and v.numel() == 1:
                    sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
            if self.is_main and self.log_interval and (i + 1) % self.log_interval == 0:
                logger.info(
                    "epoch %d iter %d/%d loss %.4f lr %.2e",
                    self.epoch + 1,
                    i + 1,
                    len(self.train_loader),
                    float(losses["loss"].detach()),
                    self.optimizer.param_groups[0]["lr"],
                )
            self._call(
                "on_step_end",
                {k: float(v.detach()) for k, v in losses.items() if isinstance(v, torch.Tensor) and v.numel() == 1},
            )
        if pending > 0:
            self._optimizer_step()
        return self._reduce({k: v / max(n, 1) for k, v in sums.items()})

    def _optimizer_step(self) -> None:
        if self.grad_clip:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip, error_if_nonfinite=not self.amp)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self.global_step += 1

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        assert self.val_loader is not None
        self.model.eval()
        sums: Dict[str, float] = {}
        n = 0
        for batch in self.val_loader:
            batch = _move(batch, self.device)
            with torch.autocast(self.device.type, enabled=self.amp):
                outputs = self.raw_model(batch)
                try:
                    losses = self.raw_model.compute_loss(outputs, batch)
                except (KeyError, TypeError):
                    losses = {}
            for k, v in losses.items():
                if isinstance(v, torch.Tensor) and v.numel() == 1:
                    sums[k] = sums.get(k, 0.0) + float(v)
            n += 1
        out = {f"val_{k}": v / max(n, 1) for k, v in self._reduce(sums).items()}
        if self.evaluator is not None and self.is_main:
            metrics = self.evaluator(self.raw_model, self.val_loader, self.device)
            out.update({f"val_{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        return out

    def _reduce(self, stats: Dict[str, float]) -> Dict[str, float]:
        if not self.distributed or not stats:
            return stats
        keys = sorted(stats)
        t = torch.tensor([stats[k] for k in keys], device=self.device)
        dist.all_reduce(t)
        t /= self.world_size
        return {k: float(v) for k, v in zip(keys, t)}

    # ------------------------------------------------------------------ #
    def _end_epoch(self, record: Dict[str, Any]) -> bool:
        if not self.is_main:
            return False
        with open(os.path.join(self.work_dir, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        logger.info("epoch %s: %s", record["epoch"], {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()})
        value = record.get(self.monitor)
        if value is None and self.val_loader is None:
            value = record.get("train_loss")
        if value is not None:
            improved = self.best is None or (value < self.best if self.monitor_mode == "min" else value > self.best)
            if improved:
                self.best = float(value)
                self.bad_epochs = 0
                if self.save_best:
                    self.save(os.path.join(self.work_dir, "best" + self.checkpoint_ext))
            else:
                self.bad_epochs += 1
        if (self.epoch + 1) % self.save_interval == 0:
            self.save(os.path.join(self.work_dir, "last" + self.checkpoint_ext))
        return bool(self.patience and self.bad_epochs >= self.patience)

    def save(self, path: str) -> None:
        state = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch + 1,
            "global_step": self.global_step,
            "best": self.best,
            "model_class": type(self.raw_model).__name__,
        }
        torch.save(state, path)

    def load(self, path: str, weights_only: bool = False) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(state["model"])
        if weights_only:
            return
        if state.get("optimizer"):
            self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.epoch = int(state.get("epoch", 0))
        self.global_step = int(state.get("global_step", 0))
        self.best = state.get("best")

    def _call(self, name: str, *args: Any) -> None:
        for h in self.hooks:
            getattr(h, name)(self, *args)


__all__ = ["Trainer", "set_seed"]
