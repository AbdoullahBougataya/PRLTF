"""ReplayBuffer: ring wraparound, sampling, and NEXT_STEP autoreset masking."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from prltf.agents.native.buffers import ReplayBuffer

CPU = torch.device("cpu")


def _step(buffer: ReplayBuffer, obs: list[float], terminated: list[bool], next_obs=None) -> None:
    n = len(obs)
    o = np.array(obs, dtype=np.float32)[:, None]
    buffer.add(
        obs=o,
        actions=np.zeros((n, 1), dtype=np.float32),
        rewards=np.ones(n, dtype=np.float32),
        next_obs=o + 1 if next_obs is None else np.array(next_obs, dtype=np.float32)[:, None],
        terminated=np.array(terminated),
        truncated=np.zeros(n, dtype=bool),
    )


def test_ring_buffer_keeps_most_recent_transitions() -> None:
    buffer = ReplayBuffer(5, (1,), (1,), n_envs=1)
    for i in range(7):
        _step(buffer, [float(i)], [False])
    assert len(buffer) == 5
    assert sorted(buffer.obs[:, 0].tolist()) == [2.0, 3.0, 4.0, 5.0, 6.0]


def test_transition_after_episode_end_is_dropped() -> None:
    buffer = ReplayBuffer(10, (1,), (1,), n_envs=2)
    _step(buffer, [0.0, 0.0], [True, False])  # env 0 ends its episode
    assert len(buffer) == 2
    _step(buffer, [9.0, 1.0], [False, False])  # env 0 only resets: must be dropped
    assert len(buffer) == 3
    _step(buffer, [0.0, 2.0], [False, False])
    assert len(buffer) == 5
    assert 9.0 not in buffer.obs[: len(buffer), 0]


def test_sample_shapes_and_errors() -> None:
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(1, (3,), (2,), n_envs=2)
    buffer = ReplayBuffer(10, (3,), (2,), n_envs=1, seed=0)
    with pytest.raises(ValueError, match="empty"):
        buffer.sample(4, CPU)
    buffer.add(
        np.ones((1, 3)),
        np.ones((1, 2)),
        np.ones(1),
        np.ones((1, 3)),
        np.zeros(1, bool),
        np.zeros(1, bool),
    )
    batch = buffer.sample(4, CPU)
    assert batch.obs.shape == (4, 3)
    assert batch.actions.shape == (4, 2)
    assert batch.rewards.shape == (4,)
    assert batch.obs.dtype == torch.float32


class CounterEnv(gym.Env):
    """obs = number of steps taken in the episode; terminates after 3 steps."""

    observation_space = gym.spaces.Box(0, 10, (1,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0], np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t)], np.float32), 1.0, self.t >= 3, False, {}


def test_buffer_with_real_vector_env_stores_only_real_transitions() -> None:
    """Regression guard: storing the autoreset step would create a (3 -> 0) transition."""
    envs = gym.vector.SyncVectorEnv([CounterEnv for _ in range(3)])
    buffer = ReplayBuffer(1000, (1,), (1,), n_envs=3)
    obs, _ = envs.reset(seed=0)
    for _ in range(20):
        actions = envs.action_space.sample()
        next_obs, rewards, terminated, truncated, _ = envs.step(actions)
        buffer.add(obs, actions, rewards, next_obs, terminated, truncated)
        obs = next_obs
    envs.close()

    stored = slice(0, len(buffer))
    deltas = buffer.next_obs[stored, 0] - buffer.obs[stored, 0]
    assert np.all(deltas == 1.0)
    assert np.all((buffer.next_obs[stored, 0] == 3.0) == (buffer.terminated[stored] == 1.0))
