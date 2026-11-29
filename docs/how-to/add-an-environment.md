# How to add an environment

Environments are built with `gymnasium.make`, so anything Gymnasium can make works. You only
need a config file in `configs/env/`.

## Use an env that's already registered with Gymnasium

Create `configs/env/<name>.yaml`:

```yaml
id: Swimmer-v5            # any id in gymnasium.envs.registry
kwargs: {}                # passed to gymnasium.make
max_episode_steps: null   # null = the registered limit
wrappers: []
```

Then run `uv run prltf-train env=<name>`.

## Change env options or add wrappers

```yaml
id: HalfCheetah-v5
kwargs:
  forward_reward_weight: 2.0
max_episode_steps: 500
wrappers:                                  # applied in order, innermost first
  - target: gymnasium.wrappers.RescaleAction
    kwargs: {min_action: -1.0, max_action: 1.0}
  - target: gymnasium.wrappers.FlattenObservation
```

A one-off override from the command line works too. Use `+` to add a key that isn't in the YAML:

```bash
uv run prltf-train env=half_cheetah +env.kwargs.forward_reward_weight=2.0
```

Wrapper kwargs must be plain YAML values. For anything that needs a callable, write a small
wrapper class and reference it by import path. Avoid `gymnasium.wrappers.ClipAction` with
`torch_sac`: it makes the action bounds infinite, and the agent refuses to start.

## Create your own MuJoCo environment

1. Copy the template: `src/prltf/envs/custom/point_reach.py` and `assets/point_reach.xml`.
2. Edit the XML model (bodies, joints, actuators), then in the class: `_get_obs` and the
   observation-space shape, `step` (reward and termination) and `reset_model` (start states).
3. Register it in `src/prltf/envs/custom/__init__.py`:

   ```python
   gymnasium.register(
       id="prltf/MyRobot-v0",
       entry_point="prltf.envs.custom.my_robot:MyRobotEnv",
       max_episode_steps=1000,  # required: evaluation needs episodes to end
   )
   ```

4. Add `configs/env/my_robot.yaml` with `id: prltf/MyRobot-v0`.
5. Check it:

   ```bash
   uv run python -c "import gymnasium as gym, prltf.envs.custom; from gymnasium.utils.env_checker import check_env; check_env(gym.make('prltf/MyRobot-v0').unwrapped)"
   uv run prltf-train agent=random env=my_robot total_timesteps=5000   # smoke test + baseline
   ```

Add a test next to `tests/test_envs.py::test_point_reach_passes_gymnasium_env_checker`.

## Use an env from another package

Either use Gymnasium's `module:id` syntax, which imports the module before making the env:

```yaml
id: my_package.envs:MyEnv-v0
```

or list the module that registers it under the top-level `imports` key:

```bash
uv run prltf-train 'imports=[my_package.envs]' env=my_env
```
