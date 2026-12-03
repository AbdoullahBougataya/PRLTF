"""Render episodes and save what they show: videos, snapshot strips and plots.

- ``record_episode`` runs one episode on an env made with ``render_mode="rgb_array"``. It streams
  every frame to a callback (for example a video writer) and keeps only a few evenly spaced
  frames, so long episodes don't fill the memory.
- ``trajectory_figure``, ``snapshot_figure`` and ``learning_curve_figure`` build Matplotlib
  figures without pyplot, so they work headless and need no GUI backend.
- ``MediaWriter`` saves images, figures and recorded episodes under a directory and, if it has a
  tracker, logs them there too.

MuJoCo renders off-screen through the OpenGL backend named by ``MUJOCO_GL``: ``glfw`` (needs a
display), ``egl`` (GPU or Mesa, headless) or ``osmesa`` (CPU, headless). When it's unset,
Gymnasium tries them in that order.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import imageio.v2 as imageio_v2
import imageio.v3 as iio
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from prltf.config import RecordConfig
from prltf.training.evaluation import EvalResult

if TYPE_CHECKING:
    from prltf.tracking.base import Tracker

Policy = Callable[[Any], Any]
"""Maps one observation to one action, e.g. ``lambda obs: agent.predict(obs, True)``."""

Snapshot = tuple[int, np.ndarray]
"""``(env step within the episode, HxWx3 uint8 frame)``."""

# Above this many dimensions, actions/observations are drawn as a heatmap instead of lines.
_MAX_LINES = 8


@dataclass(frozen=True)
class EpisodeRecording:
    """One rendered episode: its per-step data and a few evenly spaced frames.

    ``observations`` has ``length + 1`` rows (the reset observation first), ``actions`` and
    ``rewards`` have ``length``. Observations and actions are flattened with
    ``gymnasium.spaces.flatten``, so discrete actions appear one-hot encoded.
    """

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    snapshots: tuple[Snapshot, ...]

    @property
    def length(self) -> int:
        """Number of env steps."""
        return len(self.rewards)

    @property
    def episode_return(self) -> float:
        """Undiscounted sum of the rewards."""
        return float(self.rewards.sum())


class SnapshotSampler:
    """Picks ``n`` evenly spaced frames from a stream of unknown length, in bounded memory.

    Frames whose step is a multiple of ``stride`` are kept. When more than ``capacity`` are
    kept, every second one is dropped and the stride doubles, so the kept frames stay evenly
    spaced over the whole stream. ``select`` then picks the kept frames closest to ``n`` evenly
    spaced steps; for ``n >= 2`` these include the first and the last frame.
    """

    def __init__(self, n: int, capacity: int | None = None) -> None:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        self.n = n
        self.capacity = capacity if capacity is not None else 8 * n
        if n > 0 and self.capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {self.capacity}")
        self._stride = 1
        self._kept: list[Snapshot] = []
        self._last: Snapshot | None = None

    def add(self, step: int, frame: np.ndarray) -> None:
        """Offer the frame rendered at ``step``. Steps must start at 0 and increase by 1."""
        if self.n == 0:
            return
        # Copies: some renderers reuse their output buffer from one frame to the next.
        if step % self._stride == 0:
            self._kept.append((step, frame.copy()))
            if len(self._kept) > self.capacity:
                self._kept = self._kept[::2]
                self._stride *= 2
        self._last = (step, frame.copy())

    def select(self) -> tuple[Snapshot, ...]:
        """Return up to ``n`` snapshots in step order (fewer if the stream was shorter)."""
        if self._last is None:
            return ()
        candidates = list(self._kept)
        if candidates[-1][0] != self._last[0]:
            candidates.append(self._last)
        steps = np.array([step for step, _ in candidates])
        targets = np.linspace(0, steps[-1], self.n)
        picks = sorted({int(np.abs(steps - target).argmin()) for target in targets})
        return tuple(candidates[i] for i in picks)


def record_episode(
    policy: Policy,
    env: gym.Env,
    *,
    seed: int,
    n_snapshots: int = 5,
    on_frame: Callable[[np.ndarray], object] | None = None,
) -> EpisodeRecording:
    """Run one episode with ``policy``, rendering after the reset and after every step.

    ``env`` must be made with ``render_mode="rgb_array"``. Every frame is passed to ``on_frame``
    as soon as it's rendered; only ``n_snapshots`` frames are kept in the result.
    """
    if env.render_mode != "rgb_array":
        raise ValueError(f"Recording needs render_mode='rgb_array', got {env.render_mode!r}")
    sampler = SnapshotSampler(n_snapshots)

    def render(step: int) -> None:
        frame = env.render()
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise RuntimeError(f"env.render() returned {type(frame).__name__}, not an RGB image")
        sampler.add(step, frame)
        if on_frame is not None:
            on_frame(frame)

    obs, _ = env.reset(seed=seed)
    observations = [gym.spaces.flatten(env.observation_space, obs)]
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    render(0)
    done = False
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(gym.spaces.flatten(env.observation_space, obs))
        actions.append(gym.spaces.flatten(env.action_space, action))
        rewards.append(float(reward))
        render(len(rewards))
        done = terminated or truncated

    return EpisodeRecording(
        observations=np.asarray(observations),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        snapshots=sampler.select(),
    )


# --- Figures ---------------------------------------------------------------------------------


def trajectory_figure(recording: EpisodeRecording) -> Figure:
    """Rewards, actions and observations of one episode against the env step."""
    fig = Figure(figsize=(9, 7.5), layout="constrained")
    ax_reward, ax_action, ax_obs = fig.subplots(3, 1, sharex=True)
    steps = np.arange(recording.length + 1)

    ax_reward.plot(steps[1:], recording.rewards, linewidth=1)
    ax_reward.set_ylabel("reward")
    ax_reward.set_title(
        f"Return {recording.episode_return:.2f} over {recording.length} steps", fontsize=11
    )
    ax_reward.grid(alpha=0.3)
    _plot_signals(fig, ax_action, steps[1:], recording.actions, "action")
    _plot_signals(fig, ax_obs, steps, recording.observations, "observation")
    ax_obs.set_xlabel("env step")
    ax_obs.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def _plot_signals(fig: Figure, ax: Any, steps: np.ndarray, values: np.ndarray, name: str) -> None:
    """Draw one line per dimension when there are few, otherwise a heatmap."""
    n_dims = values.shape[1]
    if n_dims <= _MAX_LINES:
        ax.plot(steps, values, linewidth=1)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        if n_dims > 1:
            labels = [f"{name}[{i}]" for i in range(n_dims)]
            ax.legend(labels, fontsize="x-small", ncols=min(n_dims, 4), loc="upper right")
        return
    # Dimensions can differ in scale by orders of magnitude, so each one is standardized.
    std = values.std(axis=0)
    zscores = (values - values.mean(axis=0)) / np.where(std > 0, std, 1.0)
    image = ax.imshow(
        zscores.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-3,
        vmax=3,
        extent=(steps[0] - 0.5, steps[-1] + 0.5, -0.5, n_dims - 0.5),
    )
    ax.set_ylabel(f"{name} dimension")
    fig.colorbar(image, ax=ax, label="z-score")


def snapshot_figure(snapshots: Sequence[Snapshot]) -> Figure:
    """The snapshot frames side by side, each titled with its env step."""
    if not snapshots:
        raise ValueError("No snapshots to draw")
    height, width = snapshots[0][1].shape[:2]
    # Panels 3 inches wide, as tall as the frames' aspect ratio needs, plus room for titles.
    figsize = (3.0 * len(snapshots), 3.0 * height / width + 0.35)
    fig = Figure(figsize=figsize, dpi=120, layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(snapshots)))
    for ax, (step, frame) in zip(axes, snapshots, strict=True):
        ax.imshow(frame)
        ax.set_title(f"step {step}", fontsize=10)
        ax.set_axis_off()
    return fig


def learning_curve_figure(history: Sequence[tuple[int, EvalResult]]) -> Figure:
    """Mean evaluation return, with a band of one standard deviation, against env steps."""
    if not history:
        raise ValueError("No evaluations to draw")
    steps = np.array([step for step, _ in history])
    mean = np.array([result.mean_return for _, result in history])
    std = np.array([result.std_return for _, result in history])
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    ax.plot(steps, mean, marker="o", markersize=3)
    ax.fill_between(steps, mean - std, mean + std, alpha=0.25, linewidth=0)
    ax.set(xlabel="env steps", ylabel="eval return", title="Evaluation return (mean ± std)")
    ax.grid(alpha=0.3)
    return fig


def figure_to_array(figure: Figure) -> np.ndarray:
    """Render a figure to an ``HxWx3`` uint8 array, whatever its canvas or backend."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return iio.imread(buffer.getvalue(), extension=".png")[..., :3]


# --- Saving and logging ----------------------------------------------------------------------


class MediaWriter:
    """Saves media under ``root`` and logs it to ``tracker``, if one is given.

    With a ``step``, a file goes to ``root/<key>/step_<step>.<ext>`` (one file per step) and is
    logged to the tracker at that step. Without one, it goes to ``root/<key>.<ext>``. Logging to
    a tracker needs a step.
    """

    def __init__(self, root: Path, tracker: Tracker | None = None) -> None:
        self.root = root
        self._tracker = tracker

    def image(self, key: str, image: np.ndarray, step: int | None = None) -> Path:
        """Save an ``HxWx3`` uint8 image as PNG."""
        self._check_step(step)
        path = self._path(key, step, ".png")
        iio.imwrite(path, image)
        if self._tracker is not None and step is not None:
            self._tracker.log_image(key, image, step)
        return path

    def figure(self, key: str, figure: Figure, step: int | None = None) -> Path:
        """Save a Matplotlib figure as PNG. The figure is left open."""
        return self.image(key, figure_to_array(figure), step)

    def episode(
        self,
        key: str,
        policy: Policy,
        env: gym.Env,
        *,
        seed: int,
        config: RecordConfig,
        step: int | None = None,
    ) -> EpisodeRecording:
        """Record one episode and save ``<key>/video``, ``<key>/snapshots``, ``<key>/trajectory``.

        Each output can be turned off in ``config``. The video is an MP4 written frame by frame.
        """
        self._check_step(step)
        if config.video:
            fps = config.fps or env.metadata.get("render_fps")
            if fps is None:
                raise ValueError("The env metadata has no render_fps: set the media fps option")
            path = self._path(f"{key}/video", step, ".mp4")
            with imageio_v2.get_writer(path, fps=fps) as video:
                recording = record_episode(
                    policy, env, seed=seed, n_snapshots=config.snapshots, on_frame=video.append_data
                )
            if self._tracker is not None and step is not None:
                self._tracker.log_video(f"{key}/video", path, step)
        else:
            recording = record_episode(policy, env, seed=seed, n_snapshots=config.snapshots)

        if recording.snapshots:
            self.figure(f"{key}/snapshots", snapshot_figure(recording.snapshots), step)
        if config.trajectory:
            self.figure(f"{key}/trajectory", trajectory_figure(recording), step)
        return recording

    def _check_step(self, step: int | None) -> None:
        if self._tracker is not None and step is None:
            raise ValueError("A step is required when the MediaWriter logs to a tracker")

    def _path(self, key: str, step: int | None, suffix: str) -> Path:
        relative = key if step is None else f"{key}/step_{step:09d}"
        path = self.root / f"{relative}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
