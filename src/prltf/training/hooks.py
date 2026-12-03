"""``TrainingHooks``: the narrow object an agent calls from inside its own training loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym

from prltf.config import EvalConfig, MediaConfig
from prltf.media import EpisodeRecording, MediaWriter, learning_curve_figure
from prltf.training.evaluation import EvalResult, evaluate

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.figure import Figure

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
    """Gives every agent periodic evaluation, checkpoints, recordings, best-model saving, logging.

    The agent calls ``log(metrics, step)`` whenever it has metrics, and ``on_step(step)``
    regularly with its total env-step count. It must stop when ``on_step`` returns ``False``.
    It may also call ``log_figure`` / ``log_image`` to save its own plots under ``media/``.

    Recordings (``media.every_steps > 0``) render episodes on ``eval_env``, which must then be
    made with ``render_mode="rgb_array"``.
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
        media_config: MediaConfig | None = None,
    ) -> None:
        self._agent = agent
        self._eval_env = eval_env
        self._eval_config = eval_config
        self._eval_seed = eval_seed
        self._checkpoint_every = checkpoint_every
        self._run_dir = run_dir
        self._tracker = tracker
        self._listeners = tuple(eval_listeners)
        self._media_config = media_config or MediaConfig()
        self._media = MediaWriter(run_dir / "media", tracker)
        if self._media_config.every_steps and eval_env.render_mode != "rgb_array":
            raise ValueError(
                "Recording (media.every_steps > 0) needs an eval env made with "
                f"render_mode='rgb_array', got {eval_env.render_mode!r}"
            )

        self._next_eval = eval_config.every_steps or None
        self._next_checkpoint = checkpoint_every or None
        self._next_record = self._media_config.every_steps or None
        self._last_record_step: int | None = None
        self._stop_requested = False
        self.last_step = 0
        self.last_eval: tuple[int, EvalResult] | None = None
        self.best: tuple[int, EvalResult] | None = None
        self.eval_history: list[tuple[int, EvalResult]] = []

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        """Send metrics to the trackers."""
        self._tracker.log_metrics(metrics, step)

    def log_image(self, key: str, image: np.ndarray, step: int) -> Path:
        """Save an ``HxWx3`` uint8 image and send it to the trackers.

        The file is ``media/<key>/step_<step>.png``; its path is returned.
        """
        return self._media.image(key, image, step)

    def log_figure(self, key: str, figure: Figure, step: int) -> Path:
        """Save a Matplotlib figure as an image and send it to the trackers.

        The file is ``media/<key>/step_<step>.png``; its path is returned. The figure is left
        open: build it with ``matplotlib.figure.Figure`` or close it with ``plt.close(fig)``.
        """
        return self._media.figure(key, figure, step)

    def on_step(self, step: int) -> bool:
        """Run the evaluation/checkpoint/recording due at ``step``. ``False`` means stop."""
        self.last_step = max(self.last_step, step)
        if self._next_eval is not None and step >= self._next_eval:
            self.evaluate(step)
            self._next_eval = next_threshold(step, self._eval_config.every_steps)
        if self._next_checkpoint is not None and step >= self._next_checkpoint:
            self._agent.save(self._run_dir / "checkpoints" / f"step_{step:09d}")
            self._next_checkpoint = next_threshold(step, self._checkpoint_every)
        if self._next_record is not None and step >= self._next_record:
            self.record(step)
            self._next_record = next_threshold(step, self._media_config.every_steps)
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
        self.eval_history.append(self.last_eval)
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

    def record(self, step: int) -> EpisodeRecording:
        """Render one evaluation episode and save its video, snapshots and trajectory plot.

        The episode uses the first evaluation seed and the evaluation ``deterministic`` setting,
        so it shows the first episode of an evaluation. Files go to ``media/eval/<kind>/``.
        """
        deterministic = self._eval_config.deterministic
        recording = self._media.episode(
            "eval",
            lambda obs: self._agent.predict(obs, deterministic),
            self._eval_env,
            seed=self._eval_seed,
            config=self._media_config,
            step=step,
        )
        self._last_record_step = step
        return recording

    def final_recording(self) -> None:
        """Record the final policy if recording is on, unless that was done at the last step."""
        if self._media_config.every_steps and self._last_record_step != self.last_step:
            self.record(self.last_step)

    def log_learning_curve(self) -> None:
        """Plot the evaluation returns as ``media/eval/learning_curve/``, given two or more."""
        if len(self.eval_history) >= 2:
            figure = learning_curve_figure(self.eval_history)
            self._media.figure("eval/learning_curve", figure, self.last_step)

    def request_stop(self) -> None:
        """Ask the agent to stop: the next ``on_step`` call returns ``False``."""
        self._stop_requested = True
