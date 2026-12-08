"""Lightweight YAML configuration with ``_base_`` inheritance and dot-key overrides.

A config file may contain ``_base_: other.yaml`` (or a list of files). Base files are
loaded first and recursively merged; the current file wins.

>>> cfg = load_config("configs/polygon/hisup_crowdai.yaml", overrides=["train.batch_size=8"])
>>> cfg.train.batch_size
8
"""

from __future__ import annotations

import copy
import os
from typing import Any, Iterable, Mapping, Optional

import yaml


class Config(dict):
    """A ``dict`` with attribute access (recursively)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            self[k] = _wrap(v)

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(item) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = _wrap(value)

    def __delattr__(self, item: str) -> None:
        del self[item]

    def __deepcopy__(self, memo: dict) -> "Config":
        return Config(copy.deepcopy(dict(self), memo))

    def to_dict(self) -> dict:
        return _unwrap(self)

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            else:
                return default
        return node


def _wrap(v: Any) -> Any:
    if isinstance(v, Config):
        return v
    if isinstance(v, Mapping):
        return Config(v)
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


def _unwrap(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _unwrap(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unwrap(x) for x in v]
    return v


def merge_dict(base: Mapping, override: Mapping) -> dict:
    """Recursively merge ``override`` into a copy of ``base``.

    A mapping containing ``_delete_: true`` replaces instead of merging.
    """
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and v.get("_delete_", False):
            v = {kk: vv for kk, vv in v.items() if kk != "_delete_"}
            out[k] = copy.deepcopy(dict(v))
        elif isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: Mapping, overrides: Optional[Iterable[str]]) -> dict:
    """Apply ``["a.b.c=1", "model.backbone=hrnet32"]`` style overrides."""
    out = copy.deepcopy(_unwrap(cfg))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be of form key=value, got: {item!r}")
        key, value = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = _parse_value(value.strip())
    return out


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def load_config(
    path_or_dict: Any, overrides: Optional[Iterable[str]] = None
) -> Config:
    """Load a YAML config file (with ``_base_`` inheritance) or wrap a dict."""
    if isinstance(path_or_dict, Mapping):
        data = copy.deepcopy(_unwrap(path_or_dict))
    else:
        path = os.fspath(path_or_dict)
        data = _load_yaml(path)
        bases = data.pop("_base_", None)
        if bases:
            if isinstance(bases, str):
                bases = [bases]
            merged: dict = {}
            for b in bases:
                bpath = b if os.path.isabs(b) else os.path.join(os.path.dirname(path), b)
                merged = merge_dict(merged, load_config(bpath).to_dict())
            data = merge_dict(merged, data)
    data = apply_overrides(data, overrides)
    return Config(data)


def save_config(cfg: Mapping, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_unwrap(cfg), f, sort_keys=False, allow_unicode=True)


__all__ = ["Config", "load_config", "save_config", "merge_dict", "apply_overrides"]
