# Configuration

Configs are YAML files under `configs/`, composed by Hydra and then validated by the Pydantic
models in `src/prltf/config.py`. **Unknown keys are rejected everywhere**, including inside
agent `params` (each agent validates those itself).

## Training (`configs/train.yaml`)

Defaults list: `agent: sb3_ppo`, `env: inverted_pendulum`.

| Key | Type | Default | Description |
|---|---|---|---|
| `seed` | int | `0` | Seeds Python, NumPy, PyTorch, the agent and the training envs. |
| `total_timesteps` | int > 0 | `100000` | Training budget in environment steps (summed over parallel envs). |
| `device` | str | `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda`, `cuda:1`, ... |
| `imports` | list[str] | `[]` | Modules imported before anything else, e.g. ones that register your own agents or envs. |
| `agent` | mapping | from `agent/` group | See [Agent](#agent-configsagent). |
| `env` | mapping | from `env/` group | See [Environment](#environment-configsenv). |
| `eval.every_steps` | int ≥ 0 | `10000` | Evaluate each time this many steps have passed. `0` = only at the end. |
| `eval.n_episodes` | int ≥ 1 | `5` | Episodes per evaluation. |
| `eval.deterministic` | bool | `true` | Deterministic actions during evaluation. |
| `checkpoint.every_steps` | int ≥ 0 | `0` | Save `checkpoints/step_*` this often. `0` = only `best/` and `final/`. |
| `media.every_steps` | int ≥ 0 | `0` | Record a rendered evaluation episode this often, and once more at the end. `0` = no recordings. |
| `media.video`, `media.snapshots`, `media.trajectory`, `media.fps` | | | What each recording produces; see [Media](#media). |
| `tracking.experiment` | str \| null | `null` | MLflow experiment / W&B group. `null` = the env id. |
| `tracking.run_name` | str \| null | `null` | Run name. `null` = `<agent>_<env>_s<seed>`. |
| `tracking.log_model` | bool | `true` | Upload `best/` and `final/` as artifacts. |
| `tracking.mlflow.enabled` | bool | `false` | Log to MLflow. |
| `tracking.mlflow.tracking_uri` | str \| null | `null` | `null` = MLflow's default (`sqlite:///mlflow.db` in the working directory). |
| `tracking.wandb.enabled` | bool | `false` | Log to Weights & Biases. |
| `tracking.wandb.project` | str | `prltf` | W&B project. |
| `tracking.wandb.entity` | str \| null | `null` | W&B user or team. `null` = your default entity. |
| `tracking.wandb.mode` | str | `online` | `online`, `offline` or `disabled`. |
| `tracking.wandb.tags` | list[str] | `[]` | W&B run tags. |

Hydra settings in the same file: the run directory
`runs/<date>/<time>_<agent>_<env>_s<seed>`, the sweep directory
`runs/multirun/<timestamp>/<n>_<agent>_<env>_s<seed>`, and `hydra.job.chdir: false` (the working
directory is not changed).

### Media

Recording settings shared by `media` in `train.yaml`, `eval.yaml` and `view.yaml`.

| Key | Type | Default | Description |
|---|---|---|---|
| `video` | bool | `true` | Save the episode as an MP4. |
| `snapshots` | int ≥ 0 | `5` | Evenly spaced frames shown side by side in one PNG. `0` = none. |
| `trajectory` | bool | `true` | Plot rewards, actions and observations against the env step. |
| `fps` | int > 0 \| null | `null` | Video frame rate. `null` = the env's `render_fps` (real time). |
| `every_steps` | int ≥ 0 | `0` | `train.yaml` only: see the table above. |

Frame size and camera are env options, not media options: MuJoCo envs take `width`, `height`,
`camera_name` and `camera_id` under `env.kwargs`.

## Agent (`configs/agent/`)

| Key | Type | Description |
|---|---|---|
| `name` | str | A registered agent name (`random`, `sb3`, `torch_sac`, ...) or an import path `"package.module:Class"`. |
| `params` | mapping | Agent-specific hyperparameters, validated by the agent. See [Built-in agents](agents.md). |

Shipped files: `random`, `sb3_ppo`, `sb3_sac`, `sb3_td3`, `torch_sac`.

## Environment (`configs/env/`)

| Key | Type | Default | Description |
|---|---|---|---|
| `id` | str | *required* | Gymnasium id, including the `"module:EnvId"` form. |
| `kwargs` | mapping | `{}` | Keyword arguments for `gymnasium.make`. |
| `max_episode_steps` | int > 0 \| null | `null` | Time limit. `null` = the registered default. |
| `wrappers` | list | `[]` | Wrappers applied in order, each `{target: "import.path.Wrapper", kwargs: {...}}`. |

Shipped files are listed in [Environments](environments.md).

## Evaluation (`configs/eval.yaml`)

See [CLI › prltf-eval](cli.md#prltf-eval) for `run_dir`, `checkpoint`, `n_episodes`,
`deterministic`, `render`, `record`, `media`, `seed` and `device`.

## Viewing (`configs/view.yaml`)

Defaults list: `env: point_reach`. See [CLI › prltf-view](cli.md#prltf-view) for `seed`,
`n_episodes`, `imports`, `record` and `media`.

## Tuning (`configs/tune.yaml`)

Extends `train.yaml`, so every training key applies to each trial. Defaults list: `train`,
`search_space: ${agent}`.

| Key | Type | Default | Description |
|---|---|---|---|
| `tune.study_name` | str \| null | `null` | `null` = `<agent>_<env>`. Reusing a name resumes the study. |
| `tune.storage` | str \| null | `sqlite:///runs/optuna.db` | Optuna storage URL. `null` = in memory (not saved). |
| `tune.n_trials` | int ≥ 1 | `20` | Trials to run in this invocation. |
| `tune.timeout_s` | float \| null | `null` | Stop starting new trials after this many seconds. |
| `tune.direction` | str | `maximize` | `maximize` or `minimize` the final mean eval return. |
| `tune.sampler.type` | str | `tpe` | `tpe` or `random`. |
| `tune.sampler.seed` | int \| null | `0` | Sampler seed. |
| `tune.pruner.type` | str | `median` | `median` or `none`. |
| `tune.pruner.n_startup_trials` | int ≥ 0 | `5` | Complete trials before pruning starts. |
| `tune.pruner.n_warmup_steps` | int ≥ 0 | `0` | Steps within a trial before it can be pruned. |

Trial run directories: `runs/tune/<timestamp>_<agent>_<env>/trial_NNN/`.

### Search space

A file in `configs/search_space/` maps **dotted config paths** to sampling specs:

```yaml
agent.params.kwargs.learning_rate: {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
```

| `type` | Fields | Optuna call |
|---|---|---|
| `float` | `low`, `high`, `log` (default `false`), `step` (default `null`) | `suggest_float` |
| `int` | `low`, `high`, `log` (default `false`), `step` (default `1`) | `suggest_int` |
| `categorical` | `choices` (non-empty list) | `suggest_categorical` |

Paths may point to keys that don't exist in the base config yet. They are created, but the
resulting trial config must still pass validation, so a misspelled agent param fails the trial.
Shipped files: `sb3_ppo`, `sb3_sac`, `sb3_td3`, `torch_sac`.
