"""Name → agent class registry.

Built-in agents register themselves with ``@register_agent``. Agents that live in your own
modules can either register too (list the module under ``imports:`` in the config so it gets
imported), or skip registration and be referenced by import path: ``name: my_pkg.algos:MyAgent``.
"""

from __future__ import annotations

from collections.abc import Callable

from prltf.agents.base import Agent
from prltf.utils import import_object

_AGENTS: dict[str, type[Agent]] = {}


def register_agent[A: type[Agent]](name: str) -> Callable[[A], A]:
    """Class decorator that registers an ``Agent`` subclass under ``name``."""

    def decorator(cls: A) -> A:
        if not (isinstance(cls, type) and issubclass(cls, Agent)):
            raise TypeError(
                f"@register_agent({name!r}) must decorate an Agent subclass, got {cls!r}"
            )
        if name in _AGENTS and _AGENTS[name] is not cls:
            raise ValueError(f"Agent name {name!r} is already registered to {_AGENTS[name]!r}")
        _AGENTS[name] = cls
        return cls

    return decorator


def get_agent_class(name: str) -> type[Agent]:
    """Look up a registered agent by name, or import one from ``"package.module:ClassName"``."""
    if name in _AGENTS:
        return _AGENTS[name]
    if ":" in name:
        obj = import_object(name)
        if not (isinstance(obj, type) and issubclass(obj, Agent)):
            raise TypeError(f"{name!r} resolved to {obj!r}, which is not an Agent subclass")
        return obj
    raise KeyError(
        f"Unknown agent {name!r}. Registered agents: {available_agents()}. "
        "Use 'package.module:ClassName' to load an unregistered agent."
    )


def available_agents() -> list[str]:
    """Return the sorted names of all registered agents."""
    return sorted(_AGENTS)
