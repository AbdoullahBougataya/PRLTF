"""Stable-Baselines3 adapter: run any SB3 (or sb3-contrib) algorithm behind the ``Agent`` interface.

Two small bridges connect SB3 to the framework:

- ``_HooksCallback`` (an SB3 ``BaseCallback``) forwards ``num_timesteps`` to ``hooks.on_step``,
  which drives evaluation, checkpointing and early stopping.
- ``_HooksOutputFormat`` (an SB3 ``KVWriter``) forwards SB3's own logger records
  (``rollout/*``, ``train/*``, ``time/*``) to ``hooks.log``, so they reach MLflow / W&B.
"""

from __future__ import annotations

import json
import numbers
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from stable_baselines3 import A2C, DDPG, DQN, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HumanOutputFormat, KVWriter, Logger
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecMonitor,
    VecNormalize,
)

from prltf.agents.base import Agent
from prltf.agents.registry import register_agent
from prltf.utils import import_object

if TYPE_CHECKING:
    from prltf.envs.factory import EnvFactory
    from prltf.training.hooks import TrainingHooks

ALGORITHMS: dict[str, type[BaseAlgorithm]] = {
    "A2C": A2C,
    "DDPG": DDPG,
    "DQN": DQN,
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
}

# policy_kwargs entries that SB3 expects as classes; YAML gives them as import-path strings.
_CLASS_VALUED_POLICY_KWARGS = ("activation_fn", "optimizer_class", "features_extractor_class")


class NormalizeParams(BaseModel):
    """``VecNormalize`` settings. Stats are saved with the model and frozen at evaluation."""

    model_config = ConfigDict(extra="forbid")

    obs: bool = True
    reward: bool = True
    clip_obs: float = 10.0


class ActionNoiseParams(BaseModel):
    """Exploration noise for deterministic off-policy algorithms (TD3, DDPG)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["normal", "ornstein_uhlenbeck"] = "normal"
    sigma: float = Field(default=0.1, gt=0)


class SB3Params(BaseModel):
    """Hyperparameters of the SB3 adapter. ``kwargs`` go straight to the SB3 algorithm class."""

    model_config = ConfigDict(extra="forbid")

    algo: str
    policy: str = "MlpPolicy"
    n_envs: int = Field(default=1, ge=1)
    vec_env: Literal["dummy", "subproc"] = "dummy"
    normalize: NormalizeParams | None = None
    action_noise: ActionNoiseParams | None = None
    verbose: int = 0
    log_interval: int | None = Field(default=None, ge=1)
    kwargs: dict[str, Any] = Field(default_factory=dict)


def resolve_algorithm(algo: str) -> type[BaseAlgorithm]:
    """Map a built-in name (``"PPO"``) or an import path (``"sb3_contrib:TQC"``) to a class."""
    if algo in ALGORITHMS:
        return ALGORITHMS[algo]
    if ":" not in algo:
        raise ValueError(
            f"Unknown SB3 algorithm {algo!r}. Built-ins: {sorted(ALGORITHMS)}; "
            "use 'package.module:Class' for others (e.g. 'sb3_contrib:TQC')."
        )
    cls = import_object(algo)
    if not (isinstance(cls, type) and issubclass(cls, BaseAlgorithm)):
        raise TypeError(f"{algo!r} is not an SB3 BaseAlgorithm subclass")
    return cls


class _HooksCallback(BaseCallback):
    """Forwards SB3's step counter to ``TrainingHooks.on_step``."""

    def __init__(self, hooks: TrainingHooks) -> None:
        super().__init__()
        self._hooks = hooks

    def _on_step(self) -> bool:
        return self._hooks.on_step(self.num_timesteps)


class _HooksOutputFormat(KVWriter):
    """Forwards the scalar records of SB3's logger to ``TrainingHooks.log``."""

    def __init__(self, hooks: TrainingHooks) -> None:
        self._hooks = hooks

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        metrics = {
            key: float(value)
            for key, value in key_values.items()
            if isinstance(value, numbers.Real) and not isinstance(value, bool)
        }
        if metrics:
            self._hooks.log(metrics, step)

    def close(self) -> None:
        pass


@register_agent("sb3")
class SB3Agent(Agent):
    """Any SB3 algorithm, selected by ``params.algo``.

    Env pipeline: ``Dummy/SubprocVecEnv`` → ``VecMonitor`` (raw episode stats) → optional
    ``VecNormalize``. A loaded agent has its normalization stats frozen, which suits evaluation.
    """

    def __init__(
        self,
        env_factory: EnvFactory,
        params: Mapping[str, Any],
        *,
        seed: int,
        device: torch.device,
        load_dir: Path | None = None,
    ) -> None:
        super().__init__(env_factory, params, seed=seed, device=device)
        self.params = SB3Params.model_validate(params)
        self._algo_cls = resolve_algorithm(self.params.algo)
        self._vec_env, self._vec_normalize = self._make_vec_env(load_dir)

        if load_dir is None:
            self.model = self._algo_cls(
                self.params.policy,
                self._vec_env,
                seed=seed,
                device=device,
                verbose=self.params.verbose,
                **self._algorithm_kwargs(),
            )
        else:
            self.model = self._algo_cls.load(
                load_dir / "model.zip", env=self._vec_env, device=device
            )
            self.model.set_random_seed(seed)

    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None:
        """Run ``model.learn`` with SB3's logger and callbacks routed to ``hooks``."""
        output_formats: list[KVWriter] = [_HooksOutputFormat(hooks)]
        if self.params.verbose >= 1:
            output_formats.append(HumanOutputFormat(sys.stdout))
        self.model.set_logger(Logger(folder=None, output_formats=output_formats))

        learn_kwargs: dict[str, Any] = {}
        if self.params.log_interval is not None:
            learn_kwargs["log_interval"] = self.params.log_interval
        self.model.learn(total_timesteps, callback=_HooksCallback(hooks), **learn_kwargs)

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Normalize ``obs`` with the current (not updated) stats, then query the policy."""
        if self._vec_normalize is not None:
            obs = self._vec_normalize.normalize_obs(obs)
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return action

    def save(self, path: Path) -> None:
        """Write ``model.zip``, ``params.json`` and, if used, ``vecnormalize.pkl``."""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "model.zip")
        (path / "params.json").write_text(self.params.model_dump_json(indent=2))
        if self._vec_normalize is not None:
            self._vec_normalize.save(str(path / "vecnormalize.pkl"))

    @classmethod
    def load(cls, path: Path, env_factory: EnvFactory, *, seed: int, device: torch.device) -> Self:
        """Rebuild the agent from a directory written by ``save``."""
        params = json.loads((path / "params.json").read_text())
        return cls(env_factory, params, seed=seed, device=device, load_dir=path)

    def close(self) -> None:
        """Close the vector env (and its worker processes, for ``subproc``)."""
        self._vec_env.close()

    def _make_vec_env(self, load_dir: Path | None) -> tuple[VecEnv, VecNormalize | None]:
        vec_env_cls = DummyVecEnv if self.params.vec_env == "dummy" else SubprocVecEnv
        venv: VecEnv = VecMonitor(
            vec_env_cls([self.env_factory.thunk() for _ in range(self.params.n_envs)])
        )
        norm = self.params.normalize
        if norm is None:
            return venv, None
        if load_dir is not None:
            vec_normalize = VecNormalize.load(str(load_dir / "vecnormalize.pkl"), venv)
            vec_normalize.training = False
            vec_normalize.norm_reward = False
        else:
            vec_normalize = VecNormalize(
                venv,
                norm_obs=norm.obs,
                norm_reward=norm.reward,
                clip_obs=norm.clip_obs,
                gamma=self.params.kwargs.get("gamma", 0.99),
            )
        return vec_normalize, vec_normalize

    def _algorithm_kwargs(self) -> dict[str, Any]:
        """Copy ``params.kwargs``, resolving import-path strings and building action noise."""
        kwargs = dict(self.params.kwargs)
        policy_kwargs = dict(kwargs.get("policy_kwargs") or {})
        for key in _CLASS_VALUED_POLICY_KWARGS:
            if isinstance(policy_kwargs.get(key), str):
                policy_kwargs[key] = import_object(policy_kwargs[key])
        if policy_kwargs:
            kwargs["policy_kwargs"] = policy_kwargs

        noise = self.params.action_noise
        if noise is not None:
            n_actions = int(np.prod(self._vec_env.action_space.shape))
            mean, sigma = np.zeros(n_actions), noise.sigma * np.ones(n_actions)
            noise_cls = (
                NormalActionNoise if noise.type == "normal" else OrnsteinUhlenbeckActionNoise
            )
            kwargs["action_noise"] = noise_cls(mean=mean, sigma=sigma)
        return kwargs
