# How to add an algorithm

Pick the route that matches where the algorithm comes from.

## A Stable-Baselines3 algorithm

Built-in SB3 algorithms (`PPO`, `SAC`, `TD3`, `A2C`, `DQN`, `DDPG`) need only a config file:

```yaml
# configs/agent/sb3_a2c.yaml
name: sb3
params:
  algo: A2C
  policy: MlpPolicy
  n_envs: 8
  normalize: {obs: true, reward: true}
  kwargs:                 # passed to stable_baselines3.A2C(...)
    learning_rate: 7.0e-4
    n_steps: 5
    policy_kwargs: {net_arch: [64, 64], activation_fn: torch.nn.Tanh}
```

Run it with `uv run prltf-train agent=sb3_a2c`. All adapter options are in
[Built-in agents › sb3](../reference/agents.md#sb3).

## An sb3-contrib (or other SB3-compatible) algorithm

```bash
uv add sb3-contrib
```

```yaml
# configs/agent/sb3_tqc.yaml
name: sb3
params:
  algo: sb3_contrib:TQC     # any BaseAlgorithm subclass, as "module:Class"
  kwargs: {learning_starts: 5000, top_quantiles_to_drop_per_net: 2}
```

## Your own algorithm

1. **Write the class.** Subclass `prltf.agents.base.Agent` and implement `learn`, `predict`,
   `save` and `load`. Validate hyperparameters with a Pydantic model using `extra="forbid"`.
   Start from [`native/sac.py`](../../src/prltf/agents/native/sac.py) (deep RL) or the
   hill-climbing agent from [Tutorial 2](../tutorials/02-write-your-own-agent.md) (minimal).
2. **Respect the contract in `learn`.** Call `hooks.on_step(num_env_steps)` at least once per
   iteration and `break` when it returns `False`. Report metrics with `hooks.log(metrics, step)`.
   Close any envs you create (use `try`/`finally`), or override `close()` for envs you keep open.
3. **Register it.** Decorate the class with `@register_agent("my_algo")` and import its module in
   `src/prltf/agents/__init__.py`.
4. **Configure it.** Add `configs/agent/my_algo.yaml` with `name: my_algo` and `params: {...}`,
   and optionally `configs/search_space/my_algo.yaml` for tuning.
5. **Test it.** Add a case to `TINY_AGENTS` in `tests/test_agents.py`. It checks that the agent
   learns for a few hundred steps and that save → load reproduces its actions.

Reusable pieces for deep-RL agents live in `src/prltf/agents/native/`: `ReplayBuffer` (vector-env
aware), `mlp`, `SquashedGaussianActor` and `TwinQCritic`. See the
[Python API reference](../reference/python-api.md#native-building-blocks).

## An algorithm in a separate package

You don't have to edit this repo. Either reference the class by import path:

```yaml
name: my_package.algos:MyAgent
params: {...}
```

or register it in your package and import that module first:

```bash
uv run prltf-train 'imports=[my_package.algos]' agent=my_algo
```
