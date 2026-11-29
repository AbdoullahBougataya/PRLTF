"""Experiment tracking. ``build_tracker`` assembles the backends enabled in the config.

MLflow and W&B are imported only when enabled, so a disabled backend costs no import time.
"""

from __future__ import annotations

from pathlib import Path

from prltf.config import TrackingConfig
from prltf.tracking.base import CompositeTracker, ConsoleTracker, Tracker

__all__ = ["CompositeTracker", "ConsoleTracker", "Tracker", "build_tracker"]


def build_tracker(
    cfg: TrackingConfig, *, run_dir: Path, run_name: str, experiment: str
) -> CompositeTracker:
    """Return the console tracker plus every enabled backend, behind one ``CompositeTracker``."""
    trackers: list[Tracker] = [ConsoleTracker()]
    if cfg.mlflow.enabled:
        from prltf.tracking.mlflow_tracker import MLflowTracker

        trackers.append(
            MLflowTracker(
                tracking_uri=cfg.mlflow.tracking_uri, experiment=experiment, run_name=run_name
            )
        )
    if cfg.wandb.enabled:
        from prltf.tracking.wandb_tracker import WandbTracker

        trackers.append(
            WandbTracker(
                project=cfg.wandb.project,
                entity=cfg.wandb.entity,
                mode=cfg.wandb.mode,
                tags=cfg.wandb.tags,
                run_name=run_name,
                group=experiment,
                run_dir=run_dir,
            )
        )
    return CompositeTracker(trackers)
