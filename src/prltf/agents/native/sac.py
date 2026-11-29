"""Reference Soft Actor-Critic in plain PyTorch, a template for writing your own algorithms.

Features: twin Q-networks with clipped double-Q targets, Polyak-averaged target critic and
automatic entropy tuning (Haarnoja et al., 2018). It trains on ``gymnasium.vector`` envs built
from the ``EnvFactory`` and reports progress through ``TrainingHooks``.

To write a new algorithm, copy this file, change ``SACParams`` / ``learn`` / ``_update``, and
register it under a new name with ``@register_agent``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from prltf.agents.base import Agent
from prltf.agents.native.buffers import Batch, ReplayBuffer
from prltf.agents.native.networks import SquashedGaussianActor, TwinQCritic
from prltf.agents.registry import register_agent

if TYPE_CHECKING:
    from prltf.envs.factory import EnvFactory
    from prltf.training.hooks import TrainingHooks


class SACParams(BaseModel):
    """SAC hyperparameters. Step counts are in env steps, summed over all vector envs."""

    model_config = ConfigDict(extra="forbid")

    n_envs: int = Field(default=1, ge=1)
    vectorization: Literal["sync", "async"] = "sync"
    buffer_size: int = Field(default=1_000_000, gt=0)
    batch_size: int = Field(default=256, gt=0)
    learning_starts: int = Field(default=5_000, ge=0)
    lr: float = Field(default=3e-4, gt=0)
    gamma: float = Field(default=0.99, gt=0, le=1)
    tau: float = Field(default=0.005, gt=0, le=1)
    alpha: float = Field(default=0.2, gt=0)
    autotune_alpha: bool = True
    target_entropy: float | None = None
    hidden_sizes: list[int] = Field(default_factory=lambda: [256, 256])
    train_freq: int = Field(default=1, ge=1)
    gradient_steps: int = Field(default=1, ge=1)
    log_every: int = Field(default=1_000, ge=1)


@register_agent("torch_sac")
class TorchSACAgent(Agent):
    """Soft Actor-Critic for flat ``Box`` observations and finite-bounds ``Box`` actions."""

    def __init__(
        self,
        env_factory: EnvFactory,
        params: Mapping[str, Any],
        *,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__(env_factory, params, seed=seed, device=device)
        self.params = SACParams.model_validate(params)
        obs_space, action_space = env_factory.spaces()
        _check_spaces(obs_space, action_space)

        self._obs_dim = int(obs_space.shape[0])
        self._action_dim = int(action_space.shape[0])
        self._action_low = action_space.low.astype(np.float32)
        self._action_high = action_space.high.astype(np.float32)

        p = self.params
        self.actor = SquashedGaussianActor(self._obs_dim, self._action_dim, p.hidden_sizes).to(
            device
        )
        self.critic = TwinQCritic(self._obs_dim, self._action_dim, p.hidden_sizes).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=p.lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=p.lr)

        self.target_entropy = (
            p.target_entropy if p.target_entropy is not None else -float(self._action_dim)
        )
        self.log_alpha = torch.tensor(
            float(np.log(p.alpha)), dtype=torch.float32, device=device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=p.lr)

    # --- Agent interface ---------------------------------------------------------------------

    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None:
        """Collect experience and update the networks every ``train_freq`` vector steps."""
        p = self.params
        envs = self._make_vector_env()
        try:
            envs.action_space.seed(self.seed)
            buffer = ReplayBuffer(
                p.buffer_size, (self._obs_dim,), (self._action_dim,), p.n_envs, seed=self.seed
            )
            obs, _ = envs.reset(seed=self.seed)

            # Episode bookkeeping, aware of NEXT_STEP autoreset (see ReplayBuffer).
            ep_return = np.zeros(p.n_envs)
            ep_length = np.zeros(p.n_envs, dtype=int)
            resetting = np.zeros(p.n_envs, dtype=bool)

            num_timesteps, iteration, next_log = 0, 0, p.log_every
            update_metrics: dict[str, float] = {}
            while num_timesteps < total_timesteps:
                if num_timesteps < p.learning_starts:
                    unit_actions = self._to_unit(envs.action_space.sample())
                else:
                    unit_actions = self._act(obs, deterministic=False)
                next_obs, rewards, terminated, truncated, _ = envs.step(
                    self._from_unit(unit_actions)
                )
                buffer.add(obs, unit_actions, rewards, next_obs, terminated, truncated)
                obs = next_obs
                num_timesteps += p.n_envs
                iteration += 1

                live = ~resetting
                ep_return[live] += rewards[live]
                ep_length[live] += 1
                for i in np.flatnonzero(live & (terminated | truncated)):
                    hooks.log(
                        {
                            "rollout/ep_return": float(ep_return[i]),
                            "rollout/ep_length": int(ep_length[i]),
                        },
                        num_timesteps,
                    )
                    ep_return[i], ep_length[i] = 0.0, 0
                resetting = terminated | truncated

                if num_timesteps >= p.learning_starts and iteration % p.train_freq == 0:
                    for _ in range(p.gradient_steps):
                        update_metrics = self._update(buffer.sample(p.batch_size, self.device))
                if update_metrics and num_timesteps >= next_log:
                    hooks.log(update_metrics, num_timesteps)
                    next_log = (num_timesteps // p.log_every + 1) * p.log_every
                if not hooks.on_step(num_timesteps):
                    break
        finally:
            envs.close()

    @torch.no_grad()
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return the env-scaled action for a single observation."""
        return self._from_unit(self._act(obs[None], deterministic=deterministic))[0]

    def save(self, path: Path) -> None:
        """Write network/optimizer state (``model.pt``) and ``params.json``. Skips the buffer."""
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }
        torch.save(state, path / "model.pt")
        (path / "params.json").write_text(self.params.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path, env_factory: EnvFactory, *, seed: int, device: torch.device) -> Self:
        """Rebuild the agent from a directory written by ``save``."""
        params = json.loads((path / "params.json").read_text())
        agent = cls(env_factory, params, seed=seed, device=device)
        state = torch.load(path / "model.pt", map_location=device, weights_only=True)
        agent.actor.load_state_dict(state["actor"])
        agent.critic.load_state_dict(state["critic"])
        agent.critic_target.load_state_dict(state["critic_target"])
        with torch.no_grad():
            agent.log_alpha.copy_(state["log_alpha"])
        agent.actor_optimizer.load_state_dict(state["actor_optimizer"])
        agent.critic_optimizer.load_state_dict(state["critic_optimizer"])
        agent.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        return agent

    # --- Internals ---------------------------------------------------------------------------

    def _update(self, batch: Batch) -> dict[str, float]:
        """One gradient step on the critics, the actor and (optionally) the temperature."""
        p = self.params
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_actions, next_log_prob = self.actor(batch.next_obs)
            target_q1, target_q2 = self.critic_target(batch.next_obs, next_actions)
            soft_value = torch.min(target_q1, target_q2) - alpha * next_log_prob
            target = batch.rewards + p.gamma * (1.0 - batch.terminated) * soft_value

        q1, q2 = self.critic(batch.obs, batch.actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actions, log_prob = self.actor(batch.obs)
        q1_pi, q2_pi = self.critic(batch.obs, actions)
        actor_loss = (alpha * log_prob - torch.min(q1_pi, q2_pi)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        if p.autotune_alpha:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        with torch.no_grad():
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters(), strict=True
            ):
                target_param.lerp_(param, p.tau)

        return {
            "train/critic_loss": critic_loss.item(),
            "train/actor_loss": actor_loss.item(),
            "train/alpha": self.log_alpha.exp().item(),
            "train/entropy": -log_prob.mean().item(),
            "train/q_mean": q1.mean().item(),
        }

    @torch.no_grad()
    def _act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        """Batched policy query; returns actions in ``[-1, 1]``."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions, _ = self.actor(obs_t, deterministic=deterministic)
        return actions.cpu().numpy()

    def _to_unit(self, actions: np.ndarray) -> np.ndarray:
        scale = self._action_high - self._action_low
        return (2.0 * (actions - self._action_low) / scale - 1.0).astype(np.float32)

    def _from_unit(self, unit_actions: np.ndarray) -> np.ndarray:
        scale = self._action_high - self._action_low
        return (self._action_low + 0.5 * (unit_actions + 1.0) * scale).astype(np.float32)

    def _make_vector_env(self) -> gym.vector.VectorEnv:
        thunks = [self.env_factory.thunk() for _ in range(self.params.n_envs)]
        if self.params.vectorization == "async":
            return gym.vector.AsyncVectorEnv(thunks)
        return gym.vector.SyncVectorEnv(thunks)


def _check_spaces(obs_space: gym.Space, action_space: gym.Space) -> None:
    if not (isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 1):
        raise ValueError(
            f"TorchSAC needs a flat Box observation space, got {obs_space}. "
            "Add a gymnasium.wrappers.FlattenObservation wrapper in the env config."
        )
    if not isinstance(action_space, gym.spaces.Box) or len(action_space.shape) != 1:
        raise ValueError(f"TorchSAC needs a 1-D Box action space, got {action_space}")
    if not (np.all(np.isfinite(action_space.low)) and np.all(np.isfinite(action_space.high))):
        raise ValueError(
            f"TorchSAC needs finite action bounds, got {action_space}. "
            "Note that gymnasium's ClipAction wrapper makes the bounds infinite."
        )
