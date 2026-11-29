"""Optuna tuning: trial config construction, pruning, and a tiny end-to-end study."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from prltf.config import SearchSpace, TuneSettings
from prltf.training.evaluation import EvalResult
from prltf.tuning import build_trial_config, make_pruning_listener, run_study
from prltf.utils import set_by_path

TINY = [
    "agent=random",
    "env=point_reach",
    "total_timesteps=400",
    "eval.every_steps=200",
    "eval.n_episodes=1",
]


def test_build_trial_config_sets_nested_values(compose_config) -> None:
    base = compose_config("train", ["agent=sb3_ppo"])
    cfg = build_trial_config(
        base, {"agent.params.kwargs.learning_rate": 0.123}, run_name="study-trial000"
    )
    assert cfg.agent.params["kwargs"]["learning_rate"] == 0.123
    assert cfg.tracking.run_name == "study-trial000"
    assert base["agent"]["params"]["kwargs"]["learning_rate"] != 0.123  # base left untouched


def test_set_by_path_refuses_to_descend_into_scalars() -> None:
    tree = {"a": 1}
    with pytest.raises(TypeError, match="not a mapping"):
        set_by_path(tree, "a.b", 2)


def test_pruning_listener_raises_when_pruner_says_so() -> None:
    study = optuna.create_study(pruner=optuna.pruners.ThresholdPruner(lower=0.0))
    trial = study.ask()
    listener = make_pruning_listener(trial)
    with pytest.raises(optuna.TrialPruned):
        listener(10, EvalResult(returns=(-5.0,), lengths=(200,)))


def test_tiny_study_runs_trials(compose_config, tmp_path: Path) -> None:
    base = compose_config("train", TINY)
    space = SearchSpace.model_validate(
        {"params": {"eval.n_episodes": {"type": "int", "low": 1, "high": 2}}}
    )
    settings = TuneSettings(n_trials=2, storage=f"sqlite:///{tmp_path / 'db' / 'optuna.db'}")
    study = run_study(base, space, settings, study_name="tiny", out_dir=tmp_path)

    assert len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))) == 2
    assert (tmp_path / "trial_000" / "final").is_dir()
    assert (tmp_path / "trial_001" / "final").is_dir()

    # Same storage + name resumes the study.
    resumed = run_study(
        base,
        space,
        settings.model_copy(update={"n_trials": 1}),
        study_name="tiny",
        out_dir=tmp_path,
    )
    assert len(resumed.trials) == 3
