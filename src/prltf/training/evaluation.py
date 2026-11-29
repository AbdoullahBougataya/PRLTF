"""Backend-agnostic policy evaluation: runs any ``Agent`` through ``predict`` on a single env."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from prltf.agents.base import Agent


@dataclass(frozen=True)
class EvalResult:
    """Undiscounted returns and lengths of the evaluation episodes."""

    returns: tuple[float, ...]
    lengths: tuple[int, ...]

    @property
    def mean_return(self) -> float:
        """Mean episode return."""
        return float(np.mean(self.returns))

    @property
    def std_return(self) -> float:
        """Standard deviation of the episode returns."""
        return float(np.std(self.returns))

    @property
    def mean_length(self) -> float:
        """Mean episode length in env steps."""
        return float(np.mean(self.lengths))

    def to_metrics(self, prefix: str = "eval/") -> dict[str, float]:
        """Summary metrics for trackers, e.g. ``{"eval/mean_return": ...}``."""
        return {
            f"{prefix}mean_return": self.mean_return,
            f"{prefix}std_return": self.std_return,
            f"{prefix}mean_length": self.mean_length,
        }


def evaluate(
    agent: Agent,
    env: gym.Env,
    n_episodes: int,
    *,
    seed: int,
    deterministic: bool = True,
) -> EvalResult:
    """Run ``n_episodes`` full episodes and collect their returns.

    Episode ``i`` is reset with ``seed + i``, so repeated evaluations see the same start states
    and are comparable across training. Episodes must end on their own: register the env with a
    ``max_episode_steps`` or set one in the env config.
    """
    if n_episodes < 1:
        raise ValueError(f"n_episodes must be >= 1, got {n_episodes}")
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        episode_return, episode_length, done = 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.predict(obs, deterministic))
            episode_return += float(reward)
            episode_length += 1
            done = terminated or truncated
        returns.append(episode_return)
        lengths.append(episode_length)
    return EvalResult(returns=tuple(returns), lengths=tuple(lengths))
