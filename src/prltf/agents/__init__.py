"""Agents: the ``Agent`` interface, the registry, and the built-in implementations.

Importing this package registers the built-in agents: ``random``, ``sb3`` and ``torch_sac``.
"""

from prltf.agents import random_agent, sb3  # noqa: F401  (registration side effects)
from prltf.agents.base import Agent
from prltf.agents.native import sac  # noqa: F401  (registration side effect)
from prltf.agents.registry import available_agents, get_agent_class, register_agent

__all__ = ["Agent", "available_agents", "get_agent_class", "register_agent"]
