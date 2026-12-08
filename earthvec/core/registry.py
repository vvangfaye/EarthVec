"""A minimal, dependency-free registry used to make every EarthVec component pluggable.

Example
-------
>>> from earthvec.core.registry import MODELS
>>> @MODELS.register("my_model")
... class MyModel: ...
>>> MODELS.build({"type": "my_model"})
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Iterator, Optional


class Registry:
    """Map string names to classes or factory functions."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Callable[..., Any]] = {}

    # ------------------------------------------------------------------ #
    def register(
        self, name: Optional[str] = None, obj: Optional[Callable[..., Any]] = None, force: bool = False
    ) -> Callable[..., Any]:
        """Register ``obj`` under ``name``. Usable as decorator or plain call."""

        def _do_register(o: Callable[..., Any]) -> Callable[..., Any]:
            key = (name or o.__name__).lower()
            if key in self._items and not force and self._items[key] is not o:
                raise KeyError(f"'{key}' is already registered in registry '{self.name}'")
            self._items[key] = o
            return o

        if obj is not None:
            return _do_register(obj)
        return _do_register

    def get(self, name: str) -> Callable[..., Any]:
        key = name.lower()
        if key not in self._items:
            raise KeyError(
                f"'{name}' is not registered in registry '{self.name}'. "
                f"Available: {sorted(self._items)}"
            )
        return self._items[key]

    def build(self, cfg: Any = None, **kwargs: Any) -> Any:
        """Build an object from a config dict ``{"type": name, **kwargs}`` or a name string."""
        if cfg is None:
            cfg = {}
        if isinstance(cfg, str):
            cfg = {"type": cfg}
        cfg = dict(cfg)
        cfg.update(kwargs)
        if "type" not in cfg:
            raise KeyError(f"Config for registry '{self.name}' needs a 'type' key: {cfg}")
        obj = self.get(cfg.pop("type"))
        return obj(**cfg)

    # ------------------------------------------------------------------ #
    def __contains__(self, name: str) -> bool:
        return name.lower() in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def keys(self):
        return sorted(self._items)

    def __repr__(self) -> str:
        return f"Registry(name={self.name!r}, items={self.keys()})"

    def signature(self, name: str) -> inspect.Signature:
        return inspect.signature(self.get(name))


BACKBONES = Registry("backbones")
MODELS = Registry("models")
DATASETS = Registry("datasets")
ENCODERS = Registry("target_encoders")
POSTPROCESSORS = Registry("postprocessors")
METRICS = Registry("metrics")
TRANSFORMS = Registry("transforms")

__all__ = [
    "Registry",
    "BACKBONES",
    "MODELS",
    "DATASETS",
    "ENCODERS",
    "POSTPROCESSORS",
    "METRICS",
    "TRANSFORMS",
]
