# Tutorial 2: Write your own agent

In this tutorial you will write a small learning algorithm from scratch, plug it into PRLTF, and
train it with the same commands as the built-in agents. Along the way you'll learn the contract
every agent follows.

It takes about 20 minutes. You should have done [Tutorial 1](01-first-experiment.md) first.

## The algorithm: hill climbing

We'll implement one of the simplest policy-search methods there is:

1. The policy is linear: `action = W @ observation`, where `W` is a small weight matrix that
   starts at zero.
2. Each iteration, add random noise to `W` to get a candidate, and run a few episodes with it.
3. If the candidate scores at least as well as the current `W`, keep it.

It is far weaker than SAC, but it is short, it needs no neural network, and it clearly learns on
PointReach.

## Step 1: The agent contract

Every agent subclasses `prltf.agents.base.Agent` and implements four methods:

| Method | What it must do |
|---|---|
| `learn(total_timesteps, hooks)` | Run *your own* training loop. Call `hooks.on_step(steps)` regularly and stop when it returns `False`. Call `hooks.log(metrics, step)` whenever you have metrics. |
| `predict(obs, deterministic)` | Return the action for one observation. |
| `save(path)` | Write everything needed to restore the agent into the directory `path`. |
| `load(path, env_factory, *, seed, device)` | Rebuild the agent from those files. |

The framework handles the rest. Each call to `hooks.on_step` gives it the chance to run
evaluations, save the best model, write checkpoints and log metrics. Your agent never has to
think about any of that.

## Step 2: Write the agent

Create `src/prltf/agents/hill_climb.py`:

```python
"""Hill climbing on a linear policy: the custom agent built in the tutorial."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import gymnasium as gym
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from prltf.agents.base import Agent
from prltf.agents.registry import register_agent

if TYPE_CHECKING:
    from prltf.envs.factory import EnvFactory
    from prltf.training.hooks import TrainingHooks


class HillClimbParams(BaseModel):
    """Hyperparameters of the hill-climbing agent."""

    model_config = ConfigDict(extra="forbid")

    noise_scale: float = Field(default=0.5, gt=0)
    episodes_per_candidate: int = Field(default=3, ge=1)


@register_agent("hill_climb")
class HillClimbAgent(Agent):
    """Linear policy ``action = W @ obs``, improved by keeping random tweaks that score better."""

    def __init__(
        self,
        env_factory: EnvFactory,
        params: Mapping[str, Any],
        *,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__(env_factory, params, seed=seed, device=device)
        self.params = HillClimbParams.model_validate(params)
        obs_space, action_space = env_factory.spaces()
        self.low, self.high = action_space.low, action_space.high
        self.weights = np.zeros((action_space.shape[0], obs_space.shape[0]))
        self.rng = np.random.default_rng(seed)

    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None:
        """Try a noisy copy of the weights; keep it if it scores at least as well."""
        env = self.env_factory.make()
        try:
            best_return, steps = self._score(env, self.weights)
            while steps < total_timesteps:
                noise = self.params.noise_scale * self.rng.standard_normal(self.weights.shape)
                candidate = self.weights + noise
                candidate_return, used = self._score(env, candidate)
                steps += used
                if candidate_return >= best_return:
                    self.weights, best_return = candidate, candidate_return
                hooks.log({"train/best_return": best_return}, steps)
                if not hooks.on_step(steps):
                    break
        finally:
            env.close()

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Apply the linear policy and clip to the action bounds."""
        return np.clip(self.weights @ obs, self.low, self.high).astype(np.float32)

    def save(self, path: Path) -> None:
        """Write the weights and the params."""
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "weights.npy", self.weights)
        (path / "params.json").write_text(self.params.model_dump_json())

    @classmethod
    def load(cls, path: Path, env_factory: EnvFactory, *, seed: int, device: torch.device) -> Self:
        """Rebuild the agent from ``save``'s files."""
        params = json.loads((path / "params.json").read_text())
        agent = cls(env_factory, params, seed=seed, device=device)
        agent.weights = np.load(path / "weights.npy")
        return agent

    def _score(self, env: gym.Env, weights: np.ndarray) -> tuple[float, int]:
        """Mean return of ``weights`` on a fixed set of episodes, and the env steps used."""
        total_return, steps = 0.0, 0
        for episode in range(self.params.episodes_per_candidate):
            obs, _ = env.reset(seed=self.seed + episode)
            done = False
            while not done:
                action = np.clip(weights @ obs, self.low, self.high).astype(np.float32)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_return += float(reward)
                steps += 1
                done = terminated or truncated
        return total_return / self.params.episodes_per_candidate, steps
```

Things to notice:

- **`HillClimbParams`** validates the hyperparameters. Because of `extra="forbid"`, a typo such
  as `noise_scael` fails immediately instead of being silently ignored.
- **`env_factory`** builds environments. The agent decides how many it needs and how to batch
  them; here, one plain env is enough.
- **`learn`** counts environment steps itself and reports them through `hooks.on_step(steps)`.
  It calls it once per candidate, so `steps` jumps by 600 at a time. That is fine: the
  framework triggers an evaluation whenever a threshold is *crossed*.
- **`_score`** resets with fixed seeds (`self.seed + episode`), so the current weights and the
  candidate face the same targets. That makes the comparison fair.

## Step 3: Register it

The `@register_agent("hill_climb")` decorator registers the class when its module is imported.
Make sure that happens by adding it to `src/prltf/agents/__init__.py`:

```python
from prltf.agents import hill_climb, random_agent, sb3  # noqa: F401  (registration side effects)
```

## Step 4: Give it a config

Create `configs/agent/hill_climb.yaml`:

```yaml
# Hill climbing on a linear policy (src/prltf/agents/hill_climb.py).
name: hill_climb
params:
  noise_scale: 0.5
  episodes_per_candidate: 3
```

`name` selects the registered class. Everything under `params` is passed to `HillClimbParams`.

## Step 5: Train it

```bash
uv run prltf-train agent=hill_climb env=point_reach total_timesteps=60000
```

It runs in seconds, because there is no neural network to update:

```
step 10200 | eval/mean_return=-91.21 eval/std_return=23.43 eval/mean_length=200
step 20400 | eval/mean_return=-50.34 eval/std_return=11.97 eval/mean_length=200
step 30000 | eval/mean_return=-38.09 eval/std_return=8.987 eval/mean_length=200
step 40200 | eval/mean_return=-23.58 eval/std_return=6.94 eval/mean_length=200
step 50400 | eval/mean_return=-26.05 eval/std_return=12.35 eval/mean_length=200
step 60000 | eval/mean_return=-26.05 eval/std_return=12.35 eval/mean_length=200
Done in 5.1s: final mean return -26.05, best -23.58 (step 40200). Run dir: ...
```

Your agent learned: from about −100 to about −25. It isn't as good as SAC (about −8), but it is
far better than random. Two things the framework did for you:

- It ran evaluations at the first step past each 10,000-step threshold (10200, 20400, ...).
- It kept the **best** model (step 40200) separately from the **final** one. That's why "best"
  is −23.58 and "final" is −26.05.

## Step 6: Use it like any other agent

Everything else works with no extra code:

```bash
uv run prltf-eval run_dir=$(ls -dt runs/20*/* | head -1)                     # reload and score
uv run prltf-train agent=hill_climb env=point_reach agent.params.noise_scale=0.2   # tweak
uv run prltf-train -m agent=hill_climb,random env=point_reach seed=0,1,2 total_timesteps=30000
```

Try one more experiment: set `agent.params.noise_scale=5.0`. Do huge steps help or hurt?

## What you learned

- An agent is a class with `learn`, `predict`, `save` and `load`, plus a Pydantic params model.
- The agent owns its training loop and reports progress through `hooks.on_step` and `hooks.log`.
- `@register_agent` plus a YAML file under `configs/agent/` make it selectable with `agent=<name>`.
- Evaluation, best-model saving, sweeps and reloading come for free.

**Next:** for a real deep-RL template, read the reference SAC in
[`src/prltf/agents/native/sac.py`](../../src/prltf/agents/native/sac.py). The how-to guide
[Add an algorithm](../how-to/add-an-algorithm.md) is the condensed checklist. The
[Architecture](../explanation/architecture.md) page explains why agents own their loop.
