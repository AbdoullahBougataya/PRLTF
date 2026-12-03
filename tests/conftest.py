"""Shared test fixtures: Hydra config composition and a recording tracker."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from prltf.cli import CONFIG_PATH  # noqa: E402
from prltf.config import EnvConfig  # noqa: E402
from prltf.envs.factory import EnvFactory  # noqa: E402

ComposeFn = Callable[..., dict[str, Any]]


@pytest.fixture
def compose_config() -> ComposeFn:
    """Compose a config from ``configs/`` exactly like the CLI does, as a plain dict."""

    def _compose(config_name: str = "train", overrides: Sequence[str] = ()) -> dict[str, Any]:
        with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
            cfg = compose(config_name=config_name, overrides=list(overrides))
        container = OmegaConf.to_container(cfg, resolve=True)
        assert isinstance(container, dict)
        return container

    return _compose


@pytest.fixture
def point_reach_factory() -> EnvFactory:
    """Factory for the fast custom PointReach env."""
    return EnvFactory(EnvConfig(id="prltf/PointReach-v0"))


class RecordingTracker:
    """In-memory tracker that records every call."""

    def __init__(self) -> None:
        self.params: list[Mapping[str, Any]] = []
        self.metrics: list[tuple[int, dict[str, float]]] = []
        self.artifacts: list[Path] = []
        self.images: list[tuple[int, str]] = []
        self.videos: list[tuple[int, str, Path]] = []
        self.closed_with: bool | None = None

    def log_params(self, params: Mapping[str, Any]) -> None:
        self.params.append(params)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        self.metrics.append((step, dict(metrics)))

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        assert image.ndim == 3 and image.dtype == np.uint8
        self.images.append((step, key))

    def log_video(self, key: str, path: Path, step: int) -> None:
        assert path.is_file()
        self.videos.append((step, key, path))

    def log_artifact(self, path: Path) -> None:
        self.artifacts.append(path)

    def close(self, failed: bool = False) -> None:
        self.closed_with = failed


@pytest.fixture
def recording_tracker() -> RecordingTracker:
    """A fresh ``RecordingTracker``."""
    return RecordingTracker()
