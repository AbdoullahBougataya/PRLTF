"""The ``Tracker`` protocol plus the always-on console tracker and the fan-out composite."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("prltf")


class Tracker(Protocol):
    """Destination for run parameters, metrics and artifacts."""

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Record the (nested) run configuration."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Record scalar metrics at env step ``step``."""
        ...

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Record an ``HxWx3`` uint8 image (a figure, a rendered frame...) at env step ``step``."""
        ...

    def log_video(self, key: str, path: Path, step: int) -> None:
        """Record an MP4 video file at env step ``step``."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Upload a file or a directory."""
        ...

    def close(self, failed: bool = False) -> None:
        """Finish the run, marking it failed if ``failed``."""
        ...


class ConsoleTracker:
    """Logs evaluation metrics at INFO level and every other metric at DEBUG level."""

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log the config at DEBUG level (Hydra already saves it to the run dir)."""
        log.debug("params: %s", params)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Log one line per call, at INFO level if it contains ``eval/`` metrics."""
        text = " ".join(f"{key}={value:.4g}" for key, value in metrics.items())
        is_eval = any(key.startswith("eval/") for key in metrics)
        log.log(logging.INFO if is_eval else logging.DEBUG, "step %d | %s", step, text)

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Images are already saved in the run dir; log the key at DEBUG level."""
        log.debug("step %d | image %s", step, key)

    def log_video(self, key: str, path: Path, step: int) -> None:
        """Videos are already saved in the run dir; log the path at DEBUG level."""
        log.debug("step %d | video %s: %s", step, key, path)

    def log_artifact(self, path: Path) -> None:
        """Artifacts are already on disk in the run dir; nothing to do."""

    def close(self, failed: bool = False) -> None:
        """Nothing to close."""


class CompositeTracker:
    """Forwards every call to several trackers, in order."""

    def __init__(self, trackers: Sequence[Tracker]) -> None:
        self.trackers = tuple(trackers)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Forward to every tracker."""
        for tracker in self.trackers:
            tracker.log_params(params)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Forward to every tracker."""
        for tracker in self.trackers:
            tracker.log_metrics(metrics, step)

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Forward to every tracker."""
        for tracker in self.trackers:
            tracker.log_image(key, image, step)

    def log_video(self, key: str, path: Path, step: int) -> None:
        """Forward to every tracker."""
        for tracker in self.trackers:
            tracker.log_video(key, path, step)

    def log_artifact(self, path: Path) -> None:
        """Forward to every tracker."""
        for tracker in self.trackers:
            tracker.log_artifact(path)

    def close(self, failed: bool = False) -> None:
        """Close every tracker in reverse order of creation."""
        for tracker in reversed(self.trackers):
            tracker.close(failed=failed)
