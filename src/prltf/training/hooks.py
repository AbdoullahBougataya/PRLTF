"""``TrainingHooks``: the narrow object an agent calls from inside its own training loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym

from prltf.config import EvalConfig
from prltf.training.evaluation import EvalResult, evaluate

if TYPE_CHECKING:
    from prltf.agents.base import Agent
    from prltf.tracking.base import Tracker

EvalListener = Callable[[int, EvalResult], None]
"""Called as ``listener(step, result)`` after every evaluation, e.g. for Optuna pruning.

A listener may raise (``optuna.TrialPruned`` aborts the run) or call ``hooks.request_stop()``.
"""


def next_threshold(step: int, every: int) -> int:
    """First multiple of ``every`` strictly greater than ``step``.

    Agents may advance by more than one step per call (``n_envs``, whole rollouts), so the
    schedules key on thresholds rather than exact step equality.
    """
    return (step // every + 1) * every


class TrainingHooks:
    """Gives every agent periodic evaluation, checkpoints, best-model saving and logging.

    The agent calls ``log(metrics, step)`` whenever it has metrics, and ``on_step(step)``
    regularly with its total env-step count. It must stop when ``on_step`` returns ``False``.
    """

    def __init__(
        self,
        *,
        agent: Agent,
        eval_env: gym.Env,
        eval_config: EvalConfig,
        eval_seed: int,
        checkpoint_every: int,
        run_dir: Path,
        tracker: Tracker,
        eval_listeners: Sequence[EvalListener] = (),
    ) -> None:
        self._agent = agent
        self._eval_env = eval_env
        self._eval_config = eval_config
        self._eval_seed = eval_seed
        self._checkpoint_every = checkpoint_every
        self._run_dir = run_dir
        self._tracker = tracker
        self._listeners = tuple(eval_listeners)

        self._next_eval = eval_config.every_steps or None
        self._next_checkpoint = checkpoint_every or None
        self._stop_requested = False
        self.last_step = 0
        self.last_eval: tuple[int, EvalResult] | None = None
        self.best: tuple[int, EvalResult] | None = None

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        """Send metrics to the trackers."""
        self._tracker.log_metrics(metrics, step)

    def on_step(self, step: int) -> bool:
        """Run the evaluation/checkpoint due at ``step``. Return ``False`` to stop training."""
        self.last_step = max(self.last_step, step)
        if self._next_eval is not None and step >= self._next_eval:
            self.evaluate(step)
            self._next_eval = next_threshold(step, self._eval_config.every_steps)
        if self._next_checkpoint is not None and step >= self._next_checkpoint:
            self._agent.save(self._run_dir / "checkpoints" / f"step_{step:09d}")
            self._next_checkpoint = next_threshold(step, self._checkpoint_every)
        return not self._stop_requested

    def evaluate(self, step: int) -> EvalResult:
        """Evaluate now, log the result, update ``best/``, then notify the listeners."""
        result = evaluate(
            self._agent,
            self._eval_env,
            self._eval_config.n_episodes,
            seed=self._eval_seed,
            deterministic=self._eval_config.deterministic,
        )
        self._tracker.log_metrics(result.to_metrics(), step)
        self.last_eval = (step, result)
        if self.best is None or result.mean_return > self.best[1].mean_return:
            self.best = (step, result)
            self._agent.save(self._run_dir / "best")
        for listener in self._listeners:
            listener(step, result)
        return result

    def final_evaluation(self) -> EvalResult:
        """Evaluate at the last reported step, reusing a periodic eval already done there."""
        if self.last_eval is not None and self.last_eval[0] == self.last_step:
            return self.last_eval[1]
        return self.evaluate(self.last_step)

    def request_stop(self) -> None:
        """Ask the agent to stop: the next ``on_step`` call returns ``False``."""
        self._stop_requested = True
