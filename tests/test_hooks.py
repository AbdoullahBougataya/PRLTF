"""TrainingHooks schedules: thresholds with jumping steps, best-model saving, final eval reuse."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import prltf.training.hooks as hooks_module
from prltf.agents.random_agent import RandomAgent
from prltf.config import EvalConfig, MediaConfig
from prltf.training.evaluation import EvalResult
from prltf.training.hooks import TrainingHooks, next_threshold


class SaveRecordingAgent(RandomAgent):
    """Random agent that records save paths instead of writing files."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.saved: list[Path] = []

    def save(self, path: Path) -> None:
        self.saved.append(path)


@pytest.fixture
def make_hooks(point_reach_factory, recording_tracker, tmp_path, monkeypatch):
    def _make(*, eval_every: int, checkpoint_every: int, returns: list[float], media_every=0):
        agent = SaveRecordingAgent(point_reach_factory, {}, seed=0, device=torch.device("cpu"))
        scripted = iter(returns)
        monkeypatch.setattr(
            hooks_module,
            "evaluate",
            lambda *args, **kwargs: EvalResult(returns=(next(scripted),), lengths=(1,)),
        )
        hooks = TrainingHooks(
            agent=agent,
            # Never stepped (evaluate is scripted); recordings check its render mode.
            eval_env=SimpleNamespace(render_mode="rgb_array"),
            eval_config=EvalConfig(every_steps=eval_every, n_episodes=1),
            eval_seed=0,
            checkpoint_every=checkpoint_every,
            run_dir=tmp_path,
            tracker=recording_tracker,
            media_config=MediaConfig(every_steps=media_every),
        )
        return hooks, agent

    return _make


def test_next_threshold() -> None:
    assert next_threshold(0, 5) == 5
    assert next_threshold(4, 5) == 5
    assert next_threshold(5, 5) == 10
    assert next_threshold(23, 5) == 25


def test_eval_and_checkpoint_schedules_handle_step_jumps(make_hooks, tmp_path, recording_tracker):
    hooks, agent = make_hooks(eval_every=5, checkpoint_every=10, returns=[1.0, 2.0, 3.0])
    for step in [3, 7, 10, 13, 25]:
        assert hooks.on_step(step)

    eval_steps = [step for step, m in recording_tracker.metrics if "eval/mean_return" in m]
    assert eval_steps == [7, 10, 25]
    checkpoints = [p for p in agent.saved if p.parent.name == "checkpoints"]
    assert checkpoints == [tmp_path / "checkpoints" / f"step_{s:09d}" for s in (10, 25)]


def test_best_model_saved_only_on_improvement(make_hooks, tmp_path):
    hooks, agent = make_hooks(eval_every=1, checkpoint_every=0, returns=[1.0, 3.0, 2.0])
    for step in [1, 2, 3]:
        hooks.on_step(step)
    assert agent.saved == [tmp_path / "best", tmp_path / "best"]
    assert hooks.best is not None and hooks.best[0] == 2


def test_final_evaluation_reuses_eval_at_same_step(make_hooks):
    hooks, _ = make_hooks(eval_every=5, checkpoint_every=0, returns=[1.0, 2.0])
    hooks.on_step(10)
    assert hooks.final_evaluation().mean_return == 1.0  # reused, no second eval
    hooks.on_step(12)
    assert hooks.final_evaluation().mean_return == 2.0  # new eval at step 12


def test_request_stop(make_hooks):
    hooks, _ = make_hooks(eval_every=0, checkpoint_every=0, returns=[])
    assert hooks.on_step(1)
    hooks.request_stop()
    assert not hooks.on_step(2)


@pytest.fixture
def recorded_steps(monkeypatch) -> list[int]:
    """Replaces episode recording (which needs rendering) by a list of the recorded steps."""
    steps: list[int] = []
    monkeypatch.setattr(
        hooks_module.MediaWriter, "episode", lambda self, key, *a, step, **k: steps.append(step)
    )
    return steps


def test_recordings_follow_schedule_and_final_one_is_not_repeated(make_hooks, recorded_steps):
    hooks, _ = make_hooks(eval_every=0, checkpoint_every=0, returns=[], media_every=10)
    for step in [4, 12, 20, 25]:
        hooks.on_step(step)
    hooks.final_recording()
    hooks.final_recording()
    assert recorded_steps == [12, 20, 25]

    hooks.on_step(30)
    hooks.final_recording()  # already recorded at the last step
    assert recorded_steps == [12, 20, 25, 30]


def test_no_recording_when_media_is_off(make_hooks, recorded_steps):
    hooks, _ = make_hooks(eval_every=0, checkpoint_every=0, returns=[])
    hooks.on_step(100)
    hooks.final_recording()
    assert recorded_steps == []


def test_learning_curve_needs_two_evaluations(make_hooks, tmp_path, recording_tracker):
    hooks, _ = make_hooks(eval_every=5, checkpoint_every=0, returns=[1.0, 2.0])
    hooks.on_step(5)
    hooks.log_learning_curve()
    assert not (tmp_path / "media").exists()

    hooks.on_step(10)
    hooks.log_learning_curve()
    assert (tmp_path / "media" / "eval" / "learning_curve" / "step_000000010.png").is_file()
    assert recording_tracker.images == [(10, "eval/learning_curve")]


def test_recording_needs_an_rgb_array_eval_env(point_reach_factory, recording_tracker, tmp_path):
    agent = SaveRecordingAgent(point_reach_factory, {}, seed=0, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="rgb_array"):
        TrainingHooks(
            agent=agent,
            eval_env=SimpleNamespace(render_mode=None),
            eval_config=EvalConfig(),
            eval_seed=0,
            checkpoint_every=0,
            run_dir=tmp_path,
            tracker=recording_tracker,
            media_config=MediaConfig(every_steps=10),
        )
