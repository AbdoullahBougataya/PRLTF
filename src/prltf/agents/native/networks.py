"""Neural network building blocks for native (plain-PyTorch) agents."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def mlp(
    in_dim: int,
    out_dim: int,
    hidden_sizes: Sequence[int],
    activation: type[nn.Module] = nn.ReLU,
) -> nn.Sequential:
    """Build a fully connected network ``in_dim → hidden... → out_dim``, linear output."""
    layers: list[nn.Module] = []
    last = in_dim
    for size in hidden_sizes:
        layers += [nn.Linear(last, size), activation()]
        last = size
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Diagonal Gaussian policy squashed by ``tanh``: actions lie in ``[-1, 1]``.

    Map them to the env's bounds outside the network.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()
        self.net = mlp(obs_dim, 2 * action_dim, hidden_sizes)

    def forward(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(action, log_prob)``. ``deterministic=True`` acts with the mean action."""
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        pre_tanh = mean if deterministic else mean + std * torch.randn_like(mean)
        action = torch.tanh(pre_tanh)

        # Gaussian log-density, then the tanh change-of-variables correction, written in a
        # numerically stable form: log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)).
        gaussian_log_prob = (
            -0.5 * ((pre_tanh - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
        ).sum(dim=-1)
        squash_correction = (2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))).sum(dim=-1)
        return action, gaussian_log_prob - squash_correction


class TwinQCritic(nn.Module):
    """Two independent Q-networks ``Q(s, a)``, used for clipped double-Q learning."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()
        self.q1 = mlp(obs_dim + action_dim, 1, hidden_sizes)
        self.q2 = mlp(obs_dim + action_dim, 1, hidden_sizes)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(q1, q2)``, each of shape ``(batch,)``."""
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
