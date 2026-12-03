"""Weights & Biases tracker."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import wandb


class WandbTracker:
    """Logs one W&B run. Files go under ``<run_dir>/wandb``.

    Metrics are plotted against a ``global_step`` metric instead of W&B's internal step. Agents
    log at different cadences, and W&B drops writes whose internal step goes backwards.
    """

    def __init__(
        self,
        *,
        project: str,
        entity: str | None,
        mode: str,
        tags: Sequence[str],
        run_name: str,
        group: str,
        run_dir: Path,
    ) -> None:
        self._run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            group=group,
            tags=list(tags),
            mode=mode,
            dir=str(run_dir),
        )
        self._run.define_metric("global_step")
        self._run.define_metric("*", step_metric="global_step")

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Store the nested config as the W&B run config."""
        self._run.config.update(dict(params), allow_val_change=True)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Log metrics together with ``global_step=step``."""
        self._run.log(
            {**{key: float(value) for key, value in metrics.items()}, "global_step": step}
        )

    def log_image(self, key: str, image: np.ndarray, step: int) -> None:
        """Log an image under ``key`` together with ``global_step=step``."""
        self._run.log({key: wandb.Image(image), "global_step": step})

    def log_video(self, key: str, path: Path, step: int) -> None:
        """Log the MP4 file under ``key`` together with ``global_step=step``."""
        self._run.log({key: wandb.Video(str(path), format="mp4"), "global_step": step})

    def log_artifact(self, path: Path) -> None:
        """Upload a file or a directory as a W&B artifact named ``<run id>-<file name>``."""
        artifact_type = "model" if path.is_dir() else "file"
        artifact = wandb.Artifact(name=f"{self._run.id}-{path.name}", type=artifact_type)
        if path.is_dir():
            artifact.add_dir(str(path))
        else:
            artifact.add_file(str(path))
        self._run.log_artifact(artifact)

    def close(self, failed: bool = False) -> None:
        """Finish the run with a non-zero exit code if ``failed``."""
        self._run.finish(exit_code=1 if failed else 0)
