"""EnvFactory and the custom PointReach env."""

from __future__ import annotations

import pickle

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from prltf.config import EnvConfig, WrapperSpec
from prltf.envs.factory import EnvFactory


def test_point_reach_passes_gymnasium_env_checker(point_reach_factory: EnvFactory) -> None:
    env = point_reach_factory.make()
    try:
        check_env(env.unwrapped, skip_render_check=True)
    finally:
        env.close()


def test_point_reach_rewards_moving_toward_target(point_reach_factory: EnvFactory) -> None:
    env = point_reach_factory.make()
    try:
        obs, _ = env.reset(seed=0)
        for _ in range(200):
            obs, _, terminated, truncated, info = env.step(np.clip(5 * obs[4:6], -1, 1))
            assert not terminated
            if truncated:
                break
        assert truncated, "episode should hit the registered 200-step limit"
        assert info["success"]
    finally:
        env.close()


def test_factory_applies_wrappers_and_overrides() -> None:
    factory = EnvFactory(
        EnvConfig(
            id="prltf/PointReach-v0",
            max_episode_steps=7,
            kwargs={"target_range": 0.1},
            wrappers=[
                WrapperSpec(
                    target="gymnasium.wrappers.RescaleAction",
                    kwargs={"min_action": -2.0, "max_action": 2.0},
                )
            ],
        )
    )
    env = factory.make()
    try:
        assert isinstance(env, gym.wrappers.RescaleAction)
        assert np.all(env.action_space.high == 2.0)
        assert env.spec is not None and env.spec.max_episode_steps == 7
        assert env.unwrapped._target_range == 0.1
    finally:
        env.close()


def test_factory_and_thunk_are_picklable(point_reach_factory: EnvFactory) -> None:
    thunk = pickle.loads(pickle.dumps(point_reach_factory.thunk()))
    env = thunk()
    try:
        assert env.observation_space.shape == (6,)
    finally:
        env.close()


def test_spaces(point_reach_factory: EnvFactory) -> None:
    obs_space, action_space = point_reach_factory.spaces()
    assert obs_space.shape == (6,)
    assert action_space.shape == (2,)


@pytest.mark.filterwarnings("ignore:.*render_mode")
def test_factory_rejects_unsupported_render_mode() -> None:
    factory = EnvFactory(EnvConfig(id="CartPole-v1"))
    with pytest.raises(ValueError, match="depth_array"):
        factory.make(render_mode="depth_array")
