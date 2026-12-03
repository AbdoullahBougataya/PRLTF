# How to track experiments with MLflow or Weights & Biases

The console always shows evaluation results. MLflow and W&B are off by default; enable either
or both per run, or permanently in `configs/train.yaml`.

## MLflow (local, no account needed)

```bash
uv run prltf-train agent=sb3_ppo env=hopper tracking.mlflow.enabled=true
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>. Runs are grouped into one MLflow experiment per environment id
(e.g. `Hopper-v5`). Locally, MLflow stores runs in `./mlflow.db` and artifacts in `./mlruns/`,
relative to where you launched the command.

To log to a shared MLflow server instead:

```bash
uv run prltf-train tracking.mlflow.enabled=true tracking.mlflow.tracking_uri=http://mlflow.example:5000
```

## Weights & Biases

Log in once, then enable it:

```bash
uv run wandb login
uv run prltf-train agent=sb3_sac env=walker2d tracking.wandb.enabled=true \
    tracking.wandb.project=my-project tracking.wandb.entity=my-team
```

No network, or not logged in? Log offline and upload later:

```bash
uv run prltf-train tracking.wandb.enabled=true tracking.wandb.mode=offline
uv run wandb sync runs/<date>/<run>/wandb/offline-run-*
```

## Name and group runs

```bash
uv run prltf-train tracking.mlflow.enabled=true tracking.experiment=ablation-lr \
    tracking.run_name=ppo-lr3e-4 'tracking.wandb.tags=[ablation,ppo]'
```

- `tracking.experiment` is the MLflow experiment / W&B group. It defaults to the env id.
- `tracking.run_name` defaults to `<agent>_<env>_s<seed>`.

## Enable tracking by default

Set `enabled: true` under `tracking.mlflow` or `tracking.wandb` in `configs/train.yaml`.

## What gets logged

The flattened config, every metric the agent reports (`eval/*`, `rollout/*`, `train/*`, `time/*`),
and `config.yaml`, `best/` and `final/` as artifacts. Set `tracking.log_model=false` to skip the
model uploads. The full list is in [Run outputs › Metrics](../reference/run-outputs.md#metrics).

Images and videos are logged too: the learning curve, any figure an agent logs with
`hooks.log_figure`, and the recorded episodes when `media.every_steps` is set. See
[See environments and record episodes](see-and-record.md#see-recordings-in-mlflow-or-wb).
