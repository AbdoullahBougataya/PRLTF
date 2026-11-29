"""The ``Agent`` interface that every algorithm implements.

Design rule: **the agent owns its training loop; the framework owns everything around it.**
On-policy, off-policy, model-based and evolutionary methods differ too much to share one loop, so
the framework never steps the env for the agent. Instead it hands the agent:

- an ``EnvFactory``: the agent builds whatever env batching it needs from it;
- a ``TrainingHooks`` object: the agent reports progress through it, and the framework uses it to
  run periodic evaluation, checkpointing, best-model saving, metric logging and early stopping.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import torch

if TYPE_CHECKING:
    from prltf.envs.factory import EnvFactory
    from prltf.training.hooks import TrainingHooks


class Agent(ABC):
    """An RL algorithm behind a uniform interface.

    Contract for implementations:

    - ``__init__`` validates ``params`` (ideally with a Pydantic model using ``extra="forbid"``,
      so typos fail at startup) and builds networks. It should not start training.
    - ``learn`` runs the training loop for about ``total_timesteps`` env steps. It must call
      ``hooks.on_step(num_timesteps)`` regularly (every env step or at least once per rollout)
      and stop when it returns ``False``. It may call ``hooks.log(metrics, step)`` at any time.
    - ``predict`` maps one unbatched observation, as returned by a single env from
      ``env_factory.make()``, to one action. It must not change the agent's training state.
    - ``save(path)`` writes everything ``load(path, ...)`` needs into the directory ``path``.
    - ``close`` releases resources the agent holds across calls, such as vector envs or worker
      processes. It is always called, even after a failure or an early stop.

    Register an implementation with ``@register_agent("name")`` (see ``prltf.agents.registry``),
    or reference it from config as ``"package.module:ClassName"``.
    """

    def __init__(
        self,
        env_factory: EnvFactory,
        params: Mapping[str, Any],
        *,
        seed: int,
        device: torch.device,
    ) -> None:
        self.env_factory = env_factory
        self.seed = seed
        self.device = device

    @abstractmethod
    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None:
        """Train for about ``total_timesteps`` env steps, reporting through ``hooks``."""

    @abstractmethod
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return the action for a single (unbatched) observation."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save the agent into directory ``path`` (create it if needed)."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path, env_factory: EnvFactory, *, seed: int, device: torch.device) -> Self:
        """Rebuild an agent saved with ``save(path)``."""

    def close(self) -> None:  # noqa: B027  (optional hook with a no-op default)
        """Release long-lived resources. The default does nothing."""
