# Run outputs

## Where runs go

| Command | Directory |
|---|---|
| `prltf-train` | `runs/<YYYY-MM-DD>/<HH-MM-SS>_<agent>_<env>_s<seed>/` |
| `prltf-train -m` | `runs/multirun/<YYYY-MM-DD_HH-MM-SS>/<n>_<agent>_<env>_s<seed>/` (plus `multirun.yaml`) |
| `prltf-tune` | `runs/tune/<YYYY-MM-DD_HH-MM-SS>_<agent>_<env>/trial_NNN/` (plus `tune.log`) |
| `prltf-eval` | `<run_dir>/eval/<YYYY-MM-DD_HH-MM-SS>/eval.log` |

`<agent>` and `<env>` are the config file names chosen (e.g. `sb3_ppo`, `hopper`). Paths are
relative to the directory you run the command from.

## Inside a run directory

| Path | Written by | Content |
|---|---|---|
| `config.yaml` | runner | The validated configuration. `prltf-eval` rebuilds the run from it. |
| `best/` | hooks | The model with the highest mean eval return so far. |
| `final/` | runner | The model at the end of training. |
| `checkpoints/step_NNNNNNNNN/` | hooks | Periodic models, if `checkpoint.every_steps > 0`. |
| `train.log` | Hydra | Log output of the run. |
| `.hydra/` | Hydra | `config.yaml` (raw composed config), `hydra.yaml`, `overrides.yaml`. |
| `wandb/` | W&B | Local W&B files, if W&B tracking is enabled. |
| `eval/` | `prltf-eval` | Logs of later evaluations. |

Model directory contents depend on the agent:

| Agent | Files |
|---|---|
| `random` | `params.json` |
| `sb3` | `model.zip`, `params.json`, `vecnormalize.pkl` (with normalization) |
| `torch_sac` | `model.pt`, `params.json` |

MLflow (when enabled with the default URI) writes `mlflow.db` and `mlruns/` in the working
directory. Optuna writes `runs/optuna.db`. All of these are listed in `.gitignore`.

## Metrics

Metric keys are logged against the agent's environment-step count.

| Key | Source | When |
|---|---|---|
| `eval/mean_return`, `eval/std_return`, `eval/mean_length` | framework | Every evaluation (periodic and final). |
| `time/wall_time_s` | framework | Once, at the end: duration of `learn`. |
| `rollout/ep_return`, `rollout/ep_length` | `random`, `torch_sac` | Every finished training episode. |
| `train/critic_loss`, `train/actor_loss`, `train/alpha`, `train/entropy`, `train/q_mean` | `torch_sac` | Every `log_every` steps once learning has started. |
| `rollout/ep_rew_mean`, `rollout/ep_len_mean`, `train/*`, `time/*` | `sb3` | Whenever SB3's logger dumps (each rollout for on-policy algorithms, every `log_interval` episodes for off-policy ones). |

The console shows `eval/*` lines at INFO level; other metrics appear at DEBUG level only.
