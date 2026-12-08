"""Minimal trainer callbacks."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional


class Hook:
    """Base callback; override any subset of the methods."""

    def on_train_begin(self, trainer: Any) -> None: ...

    def on_step_end(self, trainer: Any, losses: Dict[str, float]) -> None: ...

    def on_epoch_end(self, trainer: Any, record: Dict[str, Any]) -> None: ...

    def on_train_end(self, trainer: Any, record: Optional[Dict[str, Any]] = None) -> None: ...


class LoggingHook(Hook):
    """Log the epoch record with the standard ``logging`` module."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger("earthvec")

    def on_epoch_end(self, trainer: Any, record: Dict[str, Any]) -> None:
        self.logger.info("%s", record)


class TensorBoardHook(Hook):
    """Write scalars to TensorBoard (requires ``tensorboard``)."""

    def __init__(self, log_dir: Optional[str] = None) -> None:
        self.log_dir = log_dir
        self.writer = None

    def on_train_begin(self, trainer: Any) -> None:
        if trainer.is_main:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(self.log_dir or trainer.work_dir)

    def on_step_end(self, trainer: Any, losses: Dict[str, float]) -> None:
        if self.writer is not None:
            for k, v in losses.items():
                self.writer.add_scalar(f"train_step/{k}", v, trainer.global_step)

    def on_epoch_end(self, trainer: Any, record: Dict[str, Any]) -> None:
        if self.writer is not None:
            for k, v in record.items():
                if isinstance(v, (int, float)) and k != "epoch":
                    self.writer.add_scalar(k, v, record["epoch"])

    def on_train_end(self, trainer: Any, record: Optional[Dict[str, Any]] = None) -> None:
        if self.writer is not None:
            self.writer.close()


__all__ = ["Hook", "LoggingHook", "TensorBoardHook"]
