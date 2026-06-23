"""YAML configuration loading with explicit path resolution."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into ``base`` without mutating either input."""
    merged = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config.

    A config may include a top-level ``base`` field containing one path or a
    list of paths. Relative base paths are resolved relative to the including
    file.
    """
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    base_items = cfg.pop("base", [])
    if isinstance(base_items, (str, Path)):
        base_items = [base_items]

    merged: dict[str, Any] = {}
    for item in base_items:
        base_path = Path(item).expanduser()
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        merged = deep_update(merged, load_config(base_path))
    return deep_update(merged, cfg)


def resolve_path(value: str | Path, root: str | Path | None = None) -> Path:
    """Resolve a path from config; no project-specific defaults are assumed."""
    path = Path(value).expanduser()
    if not path.is_absolute() and root is not None:
        path = Path(root).expanduser() / path
    return path.resolve()

