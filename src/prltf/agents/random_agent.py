"""Uniform-random agent: a performance baseline and a quick smoke test for new environments."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from prltf.agents.base import Agent
from prltf.agents.registry import register_agent

if TYPE_CHECKING:
    from prltf.envs.factory import EnvFactory
    from prltf.training.hooks import TrainingHooks


class RandomParams(BaseModel):
    """The random agent has no hyperparameters; this only rejects unexpected keys."""

    model_config = ConfigDict(extra="forbid")


@register_agent("random")
class RandomAgent(Agent):
    """Samples actions uniformly from the action space.

    ``learn`` doesn't learn anything. It steps a real env for ``total_timesteps`` and logs episode
    returns, which exercises a new env end to end and gives a baseline score to beat.
    """

    def __init__(
        self,
        env_factory: EnvFactory,
        params: Mapping[str, Any],
        *,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__(env_factory, params, seed=seed, device=device)
        self.params = RandomParams.model_validate(params)
        _, self.action_space = env_factory.spaces()
        self.action_space.seed(seed)

    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None:
        """Step one env with random actions, logging each finished episode."""
        env = self.env_factory.make()
        try:
            env.reset(seed=self.seed)
            episode_return, episode_length = 0.0, 0
            for step in range(1, total_timesteps + 1):
                _, reward, terminated, truncated, _ = env.step(self.action_space.sample())
                episode_return += float(reward)
                episode_length += 1
                if terminated or truncated:
                    hooks.log(
                        {"rollout/ep_return": episode_return, "rollout/ep_length": episode_length},
                        step,
                    )
                    env.reset()
                    episode_return, episode_length = 0.0, 0
                if not hooks.on_step(step):
                    break
        finally:
            env.close()

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return a random action. ``obs`` and ``deterministic`` are ignored."""
        return self.action_space.sample()

    def save(self, path: Path) -> None:
        """Write the (empty) params so the run directory layout matches other agents."""
        path.mkdir(parents=True, exist_ok=True)
        (path / "params.json").write_text(json.dumps(self.params.model_dump(), indent=2))

    @classmethod
    def load(cls, path: Path, env_factory: EnvFactory, *, seed: int, device: torch.device) -> Self:
        """Rebuild the agent from ``params.json``."""
        params = json.loads((path / "params.json").read_text())
        return cls(env_factory, params, seed=seed, device=device)
