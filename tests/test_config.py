"""Every shipped YAML composes and validates; typos are rejected at startup."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import pytest
from pydantic import BaseModel, ValidationError

import prltf.envs.custom  # noqa: F401  (registers custom envs)
from prltf.agents.native.sac import SACParams
from prltf.agents.random_agent import RandomParams
from prltf.agents.sb3 import SB3Params, resolve_algorithm
from prltf.cli import CONFIG_PATH
from prltf.config import EvalJobConfig, RunConfig, SearchSpace, TuneSettings, ViewConfig

AGENT_PARAM_MODELS: dict[str, type[BaseModel]] = {
    "random": RandomParams,
    "sb3": SB3Params,
    "torch_sac": SACParams,
}

AGENT_CHOICES = sorted(p.stem for p in (Path(CONFIG_PATH) / "agent").glob("*.yaml"))
ENV_CHOICES = sorted(p.stem for p in (Path(CONFIG_PATH) / "env").glob("*.yaml"))


@pytest.mark.parametrize("agent", AGENT_CHOICES)
def test_agent_configs_validate(compose_config, agent: str) -> None:
    cfg = RunConfig.model_validate(compose_config("train", [f"agent={agent}"]))
    params = AGENT_PARAM_MODELS[cfg.agent.name].model_validate(cfg.agent.params)
    if isinstance(params, SB3Params):
        resolve_algorithm(params.algo)


@pytest.mark.parametrize("env", ENV_CHOICES)
def test_env_configs_point_at_registered_envs(compose_config, env: str) -> None:
    cfg = RunConfig.model_validate(compose_config("train", [f"env={env}"]))
    assert cfg.env.id in gym.envs.registry


@pytest.mark.parametrize("agent", [a for a in AGENT_CHOICES if a != "random"])
def test_tune_config_selects_matching_search_space(compose_config, agent: str) -> None:
    raw = compose_config("tune", [f"agent={agent}"])
    TuneSettings.model_validate(raw.pop("tune"))
    space = SearchSpace.model_validate({"params": raw.pop("search_space")})
    RunConfig.model_validate(raw)
    assert all(path.startswith(("agent.", "eval.", "env.")) for path in space.params)


def test_unknown_top_level_key_is_rejected(compose_config) -> None:
    raw = compose_config("train")
    raw["totl_timesteps"] = 10
    with pytest.raises(ValidationError, match="totl_timesteps"):
        RunConfig.model_validate(raw)


def test_agent_param_typo_is_rejected() -> None:
    with pytest.raises(ValidationError, match="learnign_rate"):
        SACParams.model_validate({"learnign_rate": 1e-3})


def test_unknown_sb3_algorithm_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown SB3 algorithm"):
        resolve_algorithm("PPO2")


def test_search_space_rejects_bad_paths() -> None:
    with pytest.raises(ValidationError, match="Invalid search-space path"):
        SearchSpace.model_validate(
            {"params": {"agent..lr": {"type": "float", "low": 0, "high": 1}}}
        )


@pytest.mark.parametrize("env", ENV_CHOICES)
def test_view_config_validates(compose_config, env: str) -> None:
    ViewConfig.model_validate(compose_config("view", [f"env={env}"]))


def test_eval_config_validates(compose_config) -> None:
    job = EvalJobConfig.model_validate(compose_config("eval", ["run_dir=runs/x", "record=true"]))
    assert job.record and job.media.video
