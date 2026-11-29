# How to tune hyperparameters with Optuna

`prltf-tune` runs an Optuna study. Each trial is a normal training run with sampled
hyperparameters, and periodic evaluation returns let Optuna's pruner stop bad trials early.

## Run a study

```bash
uv run prltf-tune agent=sb3_ppo env=hopper tune.n_trials=50 total_timesteps=300000
```

The search space is picked automatically from `configs/search_space/<agent>.yaml`. Each trial
logs a line, and pruned trials say why. At the end, the best value and parameters are logged:

```
Trial 2 pruned. Pruned at step 2048 (mean return 27.00)
Study sb3_ppo_hopper: best value <value> with {'agent.params.kwargs.learning_rate': ..., ...}
```

## Define the search space

Edit or add a file in `configs/search_space/`. Keys are dotted paths into the training config.
For example:

```yaml
# configs/search_space/my_ppo.yaml   (select with search_space=my_ppo)
agent.params.kwargs.learning_rate: {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
agent.params.kwargs.n_steps: {type: categorical, choices: [256, 512, 1024]}
agent.params.kwargs.gae_lambda: {type: float, low: 0.9, high: 0.99}
agent.params.n_envs: {type: int, low: 1, high: 8}
```

Use a different file with `search_space=<name>`. All parameter types are listed in
[Configuration reference › Search space](../reference/configuration.md#search-space).

## Make pruning useful

Pruning decisions are made at each evaluation, so evaluate several times per trial:

```bash
uv run prltf-tune agent=sb3_sac env=hopper total_timesteps=200000 eval.every_steps=20000 \
    tune.pruner.n_startup_trials=5
```

The median pruner only starts pruning after `n_startup_trials` complete trials. Set
`tune.pruner.type=none` to disable pruning.

## Resume or extend a study

Studies are saved in `sqlite:///runs/optuna.db`. Running again with the same study name adds trials:

```bash
uv run prltf-tune agent=sb3_ppo env=hopper tune.study_name=ppo-hopper-v1 tune.n_trials=20
uv run prltf-tune agent=sb3_ppo env=hopper tune.study_name=ppo-hopper-v1 tune.n_trials=20  # 40 total
```

Without `tune.study_name`, the name defaults to `<agent>_<env>`. Use `tune.storage=null` for an
in-memory study that isn't saved.

## Run trials in parallel

Start several `prltf-tune` processes with the same study name and storage. Each one takes the
next trial:

```bash
uv run prltf-tune agent=sb3_ppo env=hopper tune.study_name=ppo-hopper-v1 &
uv run prltf-tune agent=sb3_ppo env=hopper tune.study_name=ppo-hopper-v1 &
```

SQLite is fine on one machine. Across machines, point `tune.storage` at a PostgreSQL or MySQL URL.

## Inspect results

```bash
uvx optuna-dashboard sqlite:///runs/optuna.db
```

Each trial's run directory is in `runs/tune/<timestamp>_<agent>_<env>/trial_NNN/`. To keep the
best values, copy them into `configs/agent/<agent>.yaml`.
