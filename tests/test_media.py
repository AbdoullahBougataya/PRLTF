"""Media: snapshot sampling, episode recording, figures, and saving/logging media.

Tests that render need an OpenGL backend for MuJoCo (a display, or ``MUJOCO_GL=egl|osmesa``).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import pytest
from matplotlib.figure import Figure

from prltf.config import EnvConfig, RecordConfig
from prltf.envs.factory import EnvFactory
from prltf.media import (
    EpisodeRecording,
    MediaWriter,
    SnapshotSampler,
    figure_to_array,
    record_episode,
    trajectory_figure,
)


def _frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value % 256, dtype=np.uint8)


# --- SnapshotSampler (no rendering) ----------------------------------------------------------


def test_sampler_spreads_snapshots_over_a_long_stream_in_bounded_memory() -> None:
    sampler = SnapshotSampler(5, capacity=16)
    peak = 0
    for step in range(1001):
        sampler.add(step, _frame(step))
        peak = max(peak, len(sampler._kept))
    snapshots = sampler.select()

    steps = [step for step, _ in snapshots]
    assert steps[0] == 0 and steps[-1] == 1000
    # Kept frames are at most 2 * 1000 / 16 steps apart, so each pick is close to its target.
    assert np.allclose(steps, np.linspace(0, 1000, 5), atol=1000 / 16)
    assert peak <= 16
    assert all(frame[0, 0, 0] == step % 256 for step, frame in snapshots)


def test_sampler_with_short_stream_or_disabled() -> None:
    short = SnapshotSampler(5)
    for step in range(3):
        short.add(step, _frame(step))
    assert [step for step, _ in short.select()] == [0, 1, 2]

    disabled = SnapshotSampler(0)
    for step in range(10):
        disabled.add(step, _frame(step))
    assert disabled.select() == ()


def test_sampler_copies_frames_because_renderers_may_reuse_buffers() -> None:
    sampler = SnapshotSampler(2)
    buffer = _frame(0)
    sampler.add(0, buffer)
    buffer[:] = 9
    sampler.add(1, buffer)
    (_, first), (_, last) = sampler.select()
    assert first[0, 0, 0] == 0 and last[0, 0, 0] == 9


# --- Figures (no rendering) ------------------------------------------------------------------


def _synthetic_recording(obs_dims: int, action_dims: int, length: int = 20) -> EpisodeRecording:
    rng = np.random.default_rng(0)
    observations = rng.normal(size=(length + 1, obs_dims))
    observations[:, 0] = 3.0  # a constant dimension must not break the z-scored heatmap
    return EpisodeRecording(
        observations=observations,
        actions=rng.uniform(-1, 1, size=(length, action_dims)),
        rewards=rng.normal(size=length),
        snapshots=(),
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("obs_dims", "action_dims"), [(3, 1), (40, 17)])
def test_trajectory_figure_draws_lines_or_heatmaps(obs_dims: int, action_dims: int) -> None:
    image = figure_to_array(trajectory_figure(_synthetic_recording(obs_dims, action_dims)))
    assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8


def test_writer_saves_and_logs_figures(tmp_path: Path, recording_tracker) -> None:
    fig = Figure(figsize=(2, 1), dpi=50)
    fig.subplots().plot([0, 1])
    path = MediaWriter(tmp_path, recording_tracker).figure("plots/line", fig, step=5)

    assert path == tmp_path / "plots" / "line" / "step_000000005.png"
    assert iio.imread(path).shape == (50, 100, 3)
    assert recording_tracker.images == [(5, "plots/line")]


def test_writer_without_step_uses_flat_names(tmp_path: Path) -> None:
    path = MediaWriter(tmp_path).image("media/frame", np.zeros((8, 8, 3), dtype=np.uint8))
    assert path == tmp_path / "media" / "frame.png"


def test_writer_with_tracker_needs_a_step(tmp_path: Path, recording_tracker) -> None:
    with pytest.raises(ValueError, match="step"):
        MediaWriter(tmp_path, recording_tracker).image("x", np.zeros((8, 8, 3), dtype=np.uint8))


# --- Recording (renders PointReach off-screen) ----------------------------------------------


@pytest.fixture
def small_rgb_env() -> Iterator[gym.Env]:
    config = EnvConfig(
        id="prltf/PointReach-v0", kwargs={"width": 64, "height": 64}, max_episode_steps=30
    )
    env = EnvFactory(config).make(render_mode="rgb_array")
    env.action_space.seed(0)
    yield env
    env.close()


def test_record_episode_streams_every_frame(small_rgb_env: gym.Env) -> None:
    frames: list[np.ndarray] = []
    recording = record_episode(
        lambda obs: small_rgb_env.action_space.sample(),
        small_rgb_env,
        seed=0,
        n_snapshots=3,
        on_frame=frames.append,
    )
    assert recording.length == 30
    assert len(frames) == 31 and frames[0].shape == (64, 64, 3)
    assert recording.observations.shape == (31, 6) and recording.actions.shape == (30, 2)
    first, middle, last = (step for step, _ in recording.snapshots)
    # 31 frames exceed the sampler's capacity (24), so it keeps every 2nd one: 15 isn't kept.
    assert (first, last) == (0, 30) and abs(middle - 15) <= 1
    assert recording.episode_return == pytest.approx(recording.rewards.sum())


def test_record_episode_needs_an_rgb_array_env(point_reach_factory: EnvFactory) -> None:
    env = point_reach_factory.make()
    try:
        with pytest.raises(ValueError, match="rgb_array"):
            record_episode(lambda obs: env.action_space.sample(), env, seed=0)
    finally:
        env.close()


def test_writer_saves_episode_media_and_logs_it(
    small_rgb_env: gym.Env, tmp_path: Path, recording_tracker
) -> None:
    writer = MediaWriter(tmp_path, recording_tracker)
    writer.episode(
        "eval",
        lambda obs: small_rgb_env.action_space.sample(),
        small_rgb_env,
        seed=0,
        config=RecordConfig(snapshots=4),
        step=100,
    )
    video = tmp_path / "eval" / "video" / "step_000000100.mp4"
    assert iio.imread(video, plugin="FFMPEG").shape == (31, 64, 64, 3)
    assert (tmp_path / "eval" / "snapshots" / "step_000000100.png").is_file()
    assert (tmp_path / "eval" / "trajectory" / "step_000000100.png").is_file()
    assert recording_tracker.videos == [(100, "eval/video", video)]
    assert recording_tracker.images == [(100, "eval/snapshots"), (100, "eval/trajectory")]


def test_writer_skips_disabled_outputs(small_rgb_env: gym.Env, tmp_path: Path) -> None:
    MediaWriter(tmp_path).episode(
        "media",
        lambda obs: small_rgb_env.action_space.sample(),
        small_rgb_env,
        seed=0,
        config=RecordConfig(video=False, snapshots=0, trajectory=True),
    )
    assert sorted(p.name for p in (tmp_path / "media").iterdir()) == ["trajectory.png"]
