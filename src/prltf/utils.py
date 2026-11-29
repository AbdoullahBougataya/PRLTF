"""Small helpers shared across the framework: seeding, devices, dynamic imports, nested dicts."""

from __future__ import annotations

import importlib
import random
from collections.abc import Iterable, MutableMapping
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and PyTorch's global RNGs.

    Environments are seeded separately, through ``reset(seed=...)``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(spec: str) -> torch.device:
    """Turn a device string into a ``torch.device``; ``"auto"`` = CUDA if available, else CPU."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def import_modules(names: Iterable[str]) -> None:
    """Import modules by name, e.g. to run their agent/env registration side effects."""
    for name in names:
        importlib.import_module(name)


def import_object(path: str) -> Any:
    """Import an object from ``"package.module:attr"`` (preferred) or ``"package.module.attr"``."""
    if ":" in path:
        module_name, _, attr_path = path.partition(":")
    else:
        module_name, _, attr_path = path.rpartition(".")
    if not module_name or not attr_path:
        raise ValueError(f"Expected an import path like 'package.module:attr', got {path!r}")
    obj: Any = importlib.import_module(module_name)
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    return obj


def set_by_path(tree: MutableMapping[str, Any], dotted_path: str, value: Any) -> None:
    """Set ``tree["a"]["b"]["c"] = value`` for ``dotted_path="a.b.c"``, creating missing dicts."""
    *parents, leaf = dotted_path.split(".")
    node = tree
    for key in parents:
        child = node.setdefault(key, {})
        if not isinstance(child, MutableMapping):
            raise TypeError(
                f"Cannot set {dotted_path!r}: {key!r} holds a {type(child).__name__}, not a mapping"
            )
        node = child
    node[leaf] = value
