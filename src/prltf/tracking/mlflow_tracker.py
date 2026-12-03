"""MLflow tracker. Defaults to MLflow's local store (``sqlite:///mlflow.db`` in the working dir)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

# MLflow prints a hint about its tracing skills on import; it's noise for RL runs.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys: ``{"a": {"b": 1}} -> {"a.b": 1}``."""
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


class MLflowTracker:
    """Logs one MLflow run. Nested config params are flattened to dotted keys."""

    def __init__(self, *, tracking_uri: str | None, experiment: str, run_name: str) -> None:
        if tracking_uri is not None:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self._run = mlflow.start_run(run_name=run_name)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log the flattened config as MLflow params."""
        mlflow.log_params({key: str(value) for key, value in flatten(params).items()})

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Log metrics at ``step``."""
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Log an image under ``key`` at ``step``: the run page shows it with a step slider."""
        # Synchronous: the asynchronous default can still be uploading when the run ends.
        mlflow.log_image(image, key=key, step=step, synchronous=True)

    def log_video(self, key: str, path: Path, step: int) -> None:
        """Log the video file as an artifact under ``media/<key>/``."""
        mlflow.log_artifact(str(path), artifact_path=f"media/{key}")

    def log_artifact(self, path: Path) -> None:
        """Log a file, or a directory under its own name."""
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=path.name)
        else:
            mlflow.log_artifact(str(path))

    def close(self, failed: bool = False) -> None:
        """End the run with status FINISHED or FAILED."""
        mlflow.end_run(status="FAILED" if failed else "FINISHED")
