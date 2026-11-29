"""Agent registry: registration, lookup, import-path fallback and error messages."""

from __future__ import annotations

import pytest

import prltf.agents  # noqa: F401  (registers built-ins)
from prltf.agents.random_agent import RandomAgent
from prltf.agents.registry import available_agents, get_agent_class, register_agent


def test_builtin_agents_are_registered() -> None:
    assert {"random", "sb3", "torch_sac"} <= set(available_agents())
    assert get_agent_class("random") is RandomAgent


def test_register_and_lookup_custom_agent() -> None:
    @register_agent("test_custom_agent")
    class CustomAgent(RandomAgent):
        pass

    assert get_agent_class("test_custom_agent") is CustomAgent


def test_duplicate_name_with_different_class_raises() -> None:
    @register_agent("test_duplicate_agent")
    class First(RandomAgent):
        pass

    with pytest.raises(ValueError, match="already registered"):

        @register_agent("test_duplicate_agent")
        class Second(RandomAgent):
            pass


def test_register_rejects_non_agents() -> None:
    with pytest.raises(TypeError, match="Agent subclass"):
        register_agent("test_not_an_agent")(dict)  # type: ignore[type-var]


def test_import_path_fallback() -> None:
    assert get_agent_class("prltf.agents.random_agent:RandomAgent") is RandomAgent


def test_import_path_to_non_agent_raises() -> None:
    with pytest.raises(TypeError, match="not an Agent subclass"):
        get_agent_class("prltf.config:RunConfig")


def test_unknown_name_lists_available_agents() -> None:
    with pytest.raises(KeyError, match="torch_sac"):
        get_agent_class("no_such_agent")
