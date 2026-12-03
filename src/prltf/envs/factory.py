"""Build environment instances from an ``EnvConfig``.

Agents receive an ``EnvFactory`` rather than a ready-made env, so each agent can choose its own
vectorization (SB3 ``VecEnv``, ``gymnasium.vector``, a single env, a population of envs...).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import gymnasium as gym

import prltf.envs.custom  # noqa: F401  (registers custom envs, also inside subprocess workers)
from prltf.config import EnvConfig
from prltf.utils import import_modules, import_object


@dataclass(frozen=True)
class EnvFactory:
    """Picklable recipe for creating environments.

    ``imports`` are modules imported before every ``make`` so that env registrations done in user
    modules also happen in spawned subprocess workers.
    """

    config: EnvConfig
    imports: tuple[str, ...] = ()

    def make(self, render_mode: str | None = None) -> gym.Env:
        """Create one env: ``gymnasium.make`` followed by the configured wrappers, in order.

        Raises ``ValueError`` if the env doesn't support ``render_mode``.
        """
        import_modules(self.imports)
        kwargs = dict(self.config.kwargs)
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        env = gym.make(self.config.id, max_episode_steps=self.config.max_episode_steps, **kwargs)
        # gym.make only warns about an unsupported render mode, and render() then returns None.
        supported = env.metadata.get("render_modes", [])
        if render_mode is not None and render_mode not in supported:
            env.close()
            raise ValueError(
                f"{self.config.id} does not support render_mode={render_mode!r} "
                f"(supported: {supported})"
            )
        for spec in self.config.wrappers:
            wrapper_cls = import_object(spec.target)
            env = wrapper_cls(env, **spec.kwargs)
        return env

    def thunk(self, render_mode: str | None = None) -> Callable[[], gym.Env]:
        """Return a picklable zero-argument env constructor, as vector envs expect."""
        return functools.partial(self.make, render_mode)

    def spaces(self) -> tuple[gym.Space, gym.Space]:
        """Return ``(observation_space, action_space)`` by building and closing one env."""
        env = self.make()
        try:
            return env.observation_space, env.action_space
        finally:
            env.close()
