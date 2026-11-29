"""End-to-end training runs through ``run_training``, with and without real trackers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import prltf.training.runner as runner_module
from prltf.agents.random_agent import RandomAgent
from prltf.agents.registry import register_agent
from prltf.config import RunConfig
from prltf.training.runner import run_training

TINY = [
    "agent=random",
    "env=point_reach",
    "total_timesteps=400",
    "eval.every_steps=200",
    "eval.n_episodes=1",
]


def test_run_writes_models_and_config(compose_config, tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(compose_config("train", [*TINY, "checkpoint.every_steps=200"]))
    result = run_training(cfg, tmp_path / "run")

    run_dir = tmp_path / "run"
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "final" / "params.json").is_file()
    assert (run_dir / "best").is_dir()
    assert sorted(p.name for p in (run_dir / "checkpoints").iterdir()) == [
        "step_000000200",
        "step_000000400",
    ]
    assert result.final_step == 400
    assert result.final_eval.mean_length == 200


@register_agent("test_exploding")
class ExplodingAgent(RandomAgent):
    """Fails in the middle of training."""

    def learn(self, total_timesteps: int, hooks: Any) -> None:
        raise RuntimeError("boom")


def test_failure_propagates_and_marks_tracker_failed(
    compose_config, tmp_path: Path, monkeypatch, recording_tracker
) -> None:
    monkeypatch.setattr(runner_module, "build_tracker", lambda *a, **k: recording_tracker)
    raw = compose_config("train", TINY)
    raw["agent"]["name"] = "test_exploding"
    with pytest.raises(RuntimeError, match="boom"):
        run_training(RunConfig.model_validate(raw), tmp_path)
    assert recording_tracker.closed_with is True


def test_mlflow_tracking(compose_config, tmp_path: Path, monkeypatch) -> None:
    import mlflow

    monkeypatch.chdir(tmp_path)  # MLflow puts artifacts in ./mlruns next to a SQLite store
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    overrides = [
        *TINY,
        "tracking.mlflow.enabled=true",
        f"tracking.mlflow.tracking_uri={uri}",
        "tracking.experiment=test-exp",
        "tracking.run_name=test-run",
    ]
    run_training(RunConfig.model_validate(compose_config("train", overrides)), tmp_path / "run")

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("test-exp")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.run_name == "test-run"
    assert run.info.status == "FINISHED"
    assert "eval/mean_return" in run.data.metrics
    assert run.data.params["agent.name"] == "random"
    artifact_names = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"config.yaml", "final", "best"} <= artifact_names


def test_wandb_offline_tracking(compose_config, tmp_path: Path) -> None:
    overrides = [*TINY, "tracking.wandb.enabled=true", "tracking.wandb.mode=offline"]
    run_training(RunConfig.model_validate(compose_config("train", overrides)), tmp_path / "run")
    offline_runs = list((tmp_path / "run" / "wandb").glob("offline-run-*"))
    assert len(offline_runs) == 1


def test_mlflow_flatten() -> None:
    from prltf.tracking.mlflow_tracker import flatten

    nested: Mapping[str, Any] = {"a": {"b": 1, "c": {"d": [1, 2]}}, "e": {}, "f": None}
    assert flatten(nested) == {"a.b": 1, "a.c.d": [1, 2], "e": {}, "f": None}
