"""Hyperparameter tuning with Optuna.

Each trial samples values for the dotted config paths of a ``SearchSpace``, writes them into a
copy of the base training config, validates it, and runs a normal training job. Periodic eval
returns are reported to Optuna, so the pruner can stop bad trials early. The objective is the
final mean eval return.

Studies live in ``TuneSettings.storage`` (SQLite by default) and are resumable. Several
``prltf-tune`` processes on the same storage run trials in parallel.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import optuna

from prltf.config import (
    CategoricalParam,
    FloatParam,
    IntParam,
    RunConfig,
    SearchSpace,
    TuneSettings,
)
from prltf.training.evaluation import EvalResult
from prltf.training.hooks import EvalListener
from prltf.training.runner import run_training
from prltf.utils import set_by_path

log = logging.getLogger(__name__)


def make_pruning_listener(trial: optuna.Trial) -> EvalListener:
    """Return an eval listener that reports to ``trial`` and raises ``TrialPruned`` when told to."""

    def listener(step: int, result: EvalResult) -> None:
        trial.report(result.mean_return, step)
        if trial.should_prune():
            raise optuna.TrialPruned(
                f"Pruned at step {step} (mean return {result.mean_return:.2f})"
            )

    return listener


def sample_params(trial: optuna.Trial, space: SearchSpace) -> dict[str, Any]:
    """Sample one value per search-space entry, keyed by its dotted config path."""
    sampled: dict[str, Any] = {}
    for path, spec in space.params.items():
        match spec:
            case FloatParam():
                sampled[path] = trial.suggest_float(
                    path, spec.low, spec.high, log=spec.log, step=spec.step
                )
            case IntParam():
                sampled[path] = trial.suggest_int(
                    path, spec.low, spec.high, log=spec.log, step=spec.step
                )
            case CategoricalParam():
                sampled[path] = trial.suggest_categorical(path, spec.choices)
    return sampled


def build_trial_config(
    base_config: Mapping[str, Any], sampled: Mapping[str, Any], *, run_name: str
) -> RunConfig:
    """Apply sampled values to a deep copy of ``base_config`` and validate the result."""
    raw = copy.deepcopy(dict(base_config))
    for path, value in sampled.items():
        set_by_path(raw, path, value)
    set_by_path(raw, "tracking.run_name", run_name)
    return RunConfig.model_validate(raw)


def run_study(
    base_config: Mapping[str, Any],
    space: SearchSpace,
    settings: TuneSettings,
    *,
    study_name: str,
    out_dir: Path,
) -> optuna.Study:
    """Create (or resume) the study and run ``settings.n_trials`` more trials into ``out_dir``."""
    RunConfig.model_validate(base_config)  # fail before the first trial if the base is broken

    sampler: optuna.samplers.BaseSampler = (
        optuna.samplers.TPESampler(seed=settings.sampler.seed)
        if settings.sampler.type == "tpe"
        else optuna.samplers.RandomSampler(seed=settings.sampler.seed)
    )
    pruner: optuna.pruners.BasePruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=settings.pruner.n_startup_trials,
            n_warmup_steps=settings.pruner.n_warmup_steps,
        )
        if settings.pruner.type == "median"
        else optuna.pruners.NopPruner()
    )
    _ensure_sqlite_parent_dir(settings.storage)
    study = optuna.create_study(
        study_name=study_name,
        storage=settings.storage,
        sampler=sampler,
        pruner=pruner,
        direction=settings.direction,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        cfg = build_trial_config(
            base_config,
            sample_params(trial, space),
            run_name=f"{study_name}-trial{trial.number:03d}",
        )
        result = run_training(
            cfg,
            out_dir / f"trial_{trial.number:03d}",
            eval_listeners=[make_pruning_listener(trial)],
        )
        return result.final_eval.mean_return

    study.optimize(objective, n_trials=settings.n_trials, timeout=settings.timeout_s)
    return study


def _ensure_sqlite_parent_dir(storage: str | None) -> None:
    """SQLite creates the database file but not its parent directory."""
    prefix = "sqlite:///"
    if storage and storage.startswith(prefix) and storage != f"{prefix}:memory:":
        Path(storage.removeprefix(prefix)).parent.mkdir(parents=True, exist_ok=True)
