# Command-line interface

PRLTF installs three commands, all [Hydra](https://hydra.cc/) applications reading `configs/`.
Run them with `uv run <command>` (or activate `.venv`).

| Command | Config file | Purpose |
|---|---|---|
| `prltf-train` | `configs/train.yaml` | Train one agent on one environment (or many with `-m`). |
| `prltf-eval` | `configs/eval.yaml` | Reload a saved model from a run and evaluate it. |
| `prltf-tune` | `configs/tune.yaml` | Run an Optuna hyperparameter study. |

## Override syntax (all commands)

| Syntax | Meaning | Example |
|---|---|---|
| `group=option` | Select a config file from a group | `agent=sb3_sac`, `env=hopper` |
| `key=value` | Override an existing value | `seed=3`, `agent.params.lr=1e-3` |
| `+key=value` | Add a key that doesn't exist yet | `+env.kwargs.forward_reward_weight=2.0` |
| `~key` | Delete a key | `~agent.params.kwargs.policy_kwargs` |
| `key=[a,b]` | A list value (quote it in the shell) | `'agent.params.hidden_sizes=[64,64]'` |
| `key=null` | Set a value to `None` | `tune.storage=null` |

Config groups: `agent` (`configs/agent/`), `env` (`configs/env/`) and `search_space`
(`configs/search_space/`, tuning only).

## Hydra flags (all commands)

| Flag | Effect |
|---|---|
| `--help` | List config groups and their options, then the default config. |
| `--cfg job` | Print the composed config without running. |
| `-m`, `--multirun` | Sweep: run every combination of comma-separated values. |
| `hydra.searchpath=[file:///abs/path]` | Add an extra config directory (e.g. your own `agent/*.yaml`). |
| `hydra.run.dir=<path>` | Override the run directory. |

Set `HYDRA_FULL_ERROR=1` to see full Python tracebacks on errors.

Sweep values support `a,b,c`, `range(start, stop[, step])` and `glob(include[, exclude])`.
Example: `-m 'seed=range(5)' 'agent=glob(sb3_*)'`.

## `prltf-train`

```bash
prltf-train [agent=<name>] [env=<name>] [key=value ...]
```

Trains `agent` on `env` for `total_timesteps`, evaluating every `eval.every_steps`. All keys are
described in [Configuration › Training](configuration.md#training-configstrainyaml). It writes a
[run directory](run-outputs.md). The function returns the final mean evaluation return, which
Hydra sweepers can use as an objective.

## `prltf-eval`

```bash
prltf-eval run_dir=<path> [checkpoint=best] [n_episodes=10] [render=false] ...
```

| Key | Default | Description |
|---|---|---|
| `run_dir` | *required* | A training run directory (it must contain `config.yaml`). |
| `checkpoint` | `best` | Sub-directory to load: `best`, `final` or `checkpoints/step_NNNNNNNNN`. |
| `n_episodes` | `10` | Number of evaluation episodes. |
| `deterministic` | `true` | Use the policy's deterministic action. |
| `render` | `false` | Open the MuJoCo viewer (`render_mode="human"`); needs a display. |
| `seed` | `null` | Episode seeds start here. `null` = the run's evaluation seed (`seed + 10000`). |
| `device` | `null` | Device for the model. `null` = the run's `device`. |

It rebuilds the env and the agent from `<run_dir>/config.yaml` and logs one summary line. Logs
go to `<run_dir>/eval/<timestamp>/eval.log`. If `config.yaml` or the checkpoint directory is
missing, it raises `FileNotFoundError`.

## `prltf-tune`

```bash
prltf-tune [agent=<name>] [env=<name>] [search_space=<name>] [tune.<key>=value] [key=value ...]
```

Accepts every training key, which applies to each trial, plus `tune.*` and the `search_space`
group (default: same name as the `agent` choice). See
[Configuration › Tuning](configuration.md#tuning-configstuneyaml). It raises `RuntimeError` if
the study ends with no completed trial.

## Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `HYDRA_FULL_ERROR=1` | Hydra | Full tracebacks. |
| `MUJOCO_GL` | MuJoCo | Rendering backend: `glfw` (default with a display), `egl`, `osmesa`. |
| `WANDB_API_KEY` | W&B | Authenticates without `wandb login`. |
| `MLFLOW_TRACKING_URI` | MLflow | Default tracking URI when `tracking.mlflow.tracking_uri` is `null`. |
| `MLFLOW_DISABLE_AGENT_HINT` | MLflow | PRLTF sets it to `1` to silence an MLflow import hint. |
