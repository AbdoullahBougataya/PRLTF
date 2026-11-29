"""Replay buffer for off-policy agents trained on ``gymnasium.vector`` envs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Batch:
    """A minibatch of transitions as tensors on the training device."""

    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor


class ReplayBuffer:
    """Fixed-capacity FIFO ring buffer fed one vector-env step at a time.

    Gymnasium vector envs default to NEXT_STEP autoreset. After a sub-env ends an episode, the
    *next* ``step()`` call only resets it: the returned obs is the new episode's first obs and
    the action is ignored. That "transition" (final obs → reset obs) is not real, so ``add``
    drops it. Only ``terminated`` is stored for bootstrapping: a time-limit truncation still
    bootstraps from the next state.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        n_envs: int,
        *,
        seed: int | None = None,
    ) -> None:
        if capacity < n_envs:
            raise ValueError(f"capacity ({capacity}) must be >= n_envs ({n_envs})")
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self._prev_done = np.zeros(n_envs, dtype=bool)
        self._pos = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
    ) -> None:
        """Store one vector-env step. Every array has a leading ``n_envs`` dimension."""
        valid = np.flatnonzero(~self._prev_done)
        self._prev_done = np.logical_or(terminated, truncated)
        if valid.size == 0:
            return

        rows = (self._pos + np.arange(valid.size)) % self.capacity
        self.obs[rows] = obs[valid]
        self.actions[rows] = actions[valid]
        self.rewards[rows] = rewards[valid]
        self.next_obs[rows] = next_obs[valid]
        self.terminated[rows] = terminated[valid]
        self._pos = (self._pos + valid.size) % self.capacity
        self._size = min(self._size + valid.size, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Batch:
        """Sample ``batch_size`` transitions uniformly, with replacement."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        idx = self._rng.integers(0, self._size, size=batch_size)

        def to_tensor(array: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(array[idx], device=device)

        return Batch(
            obs=to_tensor(self.obs),
            actions=to_tensor(self.actions),
            rewards=to_tensor(self.rewards),
            next_obs=to_tensor(self.next_obs),
            terminated=to_tensor(self.terminated),
        )
