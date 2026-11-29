"""Every built-in agent trains for a few hundred steps and survives a save → load round trip."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

import prltf.agents  # noqa: F401  (registers built-ins)
from prltf.agents.registry import get_agent_class
from prltf.config import EvalConfig
from prltf.training.hooks import TrainingHooks

CPU = torch.device("cpu")

TINY_AGENTS: dict[str, tuple[str, dict[str, Any]]] = {
    "random": ("random", {}),
    "sb3_ppo": (
        "sb3",
        {
            "algo": "PPO",
            "n_envs": 2,
            "normalize": {"obs": True, "reward": True},
            "kwargs": {"n_steps": 64, "batch_size": 32, "n_epochs": 2},
        },
    ),
    "sb3_ppo_subproc": (
        "sb3",
        {
            "algo": "PPO",
            "n_envs": 2,
            "vec_env": "subproc",
            "kwargs": {"n_steps": 64, "batch_size": 32},
        },
    ),
    "sb3_sac": ("sb3", {"algo": "SAC", "kwargs": {"learning_starts": 50, "batch_size": 32}}),
    "sb3_td3": (
        "sb3",
        {
            "algo": "TD3",
            "action_noise": {"type": "normal", "sigma": 0.1},
            "kwargs": {"learning_starts": 50, "batch_size": 32},
        },
    ),
    "torch_sac": (
        "torch_sac",
        {"learning_starts": 50, "batch_size": 32, "buffer_size": 1000, "hidden_sizes": [32, 32]},
    ),
    "torch_sac_vector": (
        "torch_sac",
        {
            "n_envs": 3,
            "learning_starts": 60,
            "batch_size": 32,
            "buffer_size": 1000,
            "hidden_sizes": [32, 32],
        },
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(TINY_AGENTS))
def test_agent_learns_and_round_trips(case, point_reach_factory, recording_tracker, tmp_path):
    name, params = TINY_AGENTS[case]
    cls = get_agent_class(name)
    agent = cls(point_reach_factory, params, seed=0, device=CPU)
    try:
        hooks = TrainingHooks(
            agent=agent,
            eval_env=point_reach_factory.make(),
            eval_config=EvalConfig(every_steps=150, n_episodes=1),
            eval_seed=123,
            checkpoint_every=0,
            run_dir=tmp_path,
            tracker=recording_tracker,
        )
        agent.learn(300, hooks)
        assert hooks.last_step >= 300
        assert any("eval/mean_return" in m for _, m in recording_tracker.metrics)
        assert (tmp_path / "best").is_dir()

        agent.save(tmp_path / "final")
        loaded = cls.load(tmp_path / "final", point_reach_factory, seed=0, device=CPU)
        try:
            if name != "random":  # random actions can't be compared
                env = point_reach_factory.make()
                obs, _ = env.reset(seed=7)
                for _ in range(5):
                    expected = agent.predict(obs, deterministic=True)
                    np.testing.assert_allclose(
                        loaded.predict(obs, deterministic=True), expected, rtol=1e-5, atol=1e-6
                    )
                    obs, *_ = env.step(expected)
                env.close()
        finally:
            loaded.close()
    finally:
        agent.close()


def test_torch_sac_rejects_infinite_action_bounds(point_reach_factory) -> None:
    from prltf.config import EnvConfig, WrapperSpec
    from prltf.envs.factory import EnvFactory

    clipped = EnvFactory(
        EnvConfig(
            id="prltf/PointReach-v0", wrappers=[WrapperSpec(target="gymnasium.wrappers.ClipAction")]
        )
    )
    with pytest.raises(ValueError, match="finite action bounds"):
        get_agent_class("torch_sac")(clipped, {}, seed=0, device=CPU)
