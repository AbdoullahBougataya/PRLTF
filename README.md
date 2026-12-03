# PRLTF — a boilerplate framework for RL experiments

[![CI](https://github.com/AbdoullahBougataya/PRLTF/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdoullahBougataya/PRLTF/actions/workflows/ci.yml)

Swap **algorithms** and **environments** from the command line, sweep seeds and envs, tune
hyperparameters with Optuna, and track runs in MLflow or Weights & Biases. Watch environments in
the MuJoCo viewer, or record videos, snapshots and plots of episodes during training. New
algorithms plug in without touching framework code: off-the-shelf ones through
Stable-Baselines3, or hand-written ones in plain PyTorch.

```bash
uv sync                                                        # install (CPU PyTorch)
uv run prltf-train agent=torch_sac env=point_reach total_timesteps=20000
uv run prltf-train -m agent=sb3_ppo,sb3_sac env=hopper,walker2d seed=0,1,2
uv run prltf-eval run_dir=runs/<date>/<time>_torch_sac_point_reach_s0 render=true
uv run prltf-tune agent=sb3_sac env=hopper tune.n_trials=30
uv run prltf-view env=hopper                                   # look at an env (random actions)
uv run prltf-train agent=sb3_sac env=hopper media.every_steps=50000   # record videos + plots
```

Stack: Gymnasium + MuJoCo envs, Stable-Baselines3 + PyTorch agents, Hydra configs validated by
Pydantic, Optuna tuning, MLflow / W&B tracking, Matplotlib and imageio for figures and videos.
Python 3.12, managed with `uv`.

**Documentation:** [docs/](docs/index.md) has tutorials, how-to guides, reference and explanation.

---

## Quick start

**You need** Linux or macOS, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv fetches Python 3.12 by itself, and no GPU is required.

**1. Install**

```bash
git clone https://github.com/AbdoullahBougataya/PRLTF.git
cd PRLTF
uv sync
```

**2. Check that everything works** (about 30 s)

```bash
uv run pytest -q
```

**3. Train your first agent.** This runs the built-in PyTorch SAC on the custom PointReach env,
which takes about 4 minutes on a laptop CPU:

```bash
uv run prltf-train agent=torch_sac env=point_reach total_timesteps=20000
```

An evaluation line is printed every 10k steps. The mean return should climb from about −100
(random play) to about −10. The models, config and log are saved in
`runs/<date>/<time>_torch_sac_point_reach_s0/`.

**4. Watch the trained agent** (opens the MuJoCo viewer, so it needs a desktop session):

```bash
uv run prltf-eval run_dir=$(ls -dt runs/20*/* | head -1) render=true
```

`$(ls -dt runs/20*/* | head -1)` picks your most recent run. Drop `render=true` to only print
the scores, or replace it with `record=true` to save a video, snapshots and a trajectory plot
instead (no display needed).

**5. Try other combinations.** Any agent in `configs/agent/` works with any env in
`configs/env/`, and `uv run prltf-train --help` lists them all:

```bash
uv run prltf-train agent=sb3_ppo env=hopper                         # SB3 PPO on Hopper
uv run prltf-train agent=random env=point_reach total_timesteps=5000 # random baseline
uv run prltf-train agent=sb3_sac env=walker2d tracking.mlflow.enabled=true
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db           # browse tracked runs
```

The rest of this README covers how it all fits together, then sweeps, tuning, tracking and
adding your own algorithms and environments.

---

## Architecture

**The agent owns its training loop; the framework owns everything around it.** PPO, SAC,
model-based and evolutionary methods loop too differently to share one loop, so the framework
never steps the env for the agent. Instead, an agent receives:

- an **`EnvFactory`**: a picklable recipe for envs. The agent builds whatever batching it needs from
  it: an SB3 `VecEnv`, `gymnasium.vector.Sync/AsyncVectorEnv`, one env, or a population of envs.
- a **`TrainingHooks`** object. The agent calls `hooks.log(metrics, step)` whenever it has metrics,
  and `hooks.on_step(num_timesteps)` regularly, stopping when that returns `False`. Behind those two
  calls the framework runs periodic **evaluation**, **checkpointing**, **best-model saving**,
  **tracking** and **Optuna pruning**, so every algorithm gets them for free.

```
             configs/*.yaml ──Hydra──► dict ──Pydantic──► RunConfig
                                                            │
  prltf-train / prltf-tune ──► run_training(cfg, run_dir) ◄─┘
                                 │  seeds, EnvFactory, trackers, eval env
                                 ▼
      Agent(env_factory, params, seed, device).learn(total_timesteps, hooks)
                │                                  ▲
                │ hooks.log / hooks.on_step        │ agent.predict / agent.save
                ▼                                  │
      TrainingHooks ── eval schedule ── evaluate() ┘ ──► best/  checkpoints/
                    └─ metrics ──► Console + MLflow + W&B
```

The `Agent` interface (`src/prltf/agents/base.py`):

```python
class Agent(ABC):
    def __init__(self, env_factory, params, *, seed, device): ...
    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None: ...
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray: ...  # one obs
    def save(self, path: Path) -> None: ...  # a directory
    @classmethod
    def load(cls, path, env_factory, *, seed, device) -> Self: ...
    def close(self) -> None: ...  # optional: release envs/processes
```

Each agent validates its own `params` with a Pydantic model (`extra="forbid"`), so a typo such as
`learnign_rate` fails at startup, not after an hour of training.

### Layout

```
configs/
  train.yaml  eval.yaml  tune.yaml  view.yaml
  agent/         random  sb3_ppo  sb3_sac  sb3_td3  torch_sac
  env/           inverted_pendulum  hopper  half_cheetah  walker2d  ant  humanoid  point_reach
  search_space/  sb3_ppo  sb3_sac  sb3_td3  torch_sac
src/prltf/
  cli.py              prltf-train / prltf-eval / prltf-tune / prltf-view (Hydra apps)
  config.py           Pydantic schemas for all configs
  media.py            episode recording (video, snapshots), trajectory / learning-curve figures
  agents/
    base.py           Agent interface
    registry.py       @register_agent, get_agent_class (name or "pkg.mod:Class")
    random_agent.py   baseline + env smoke test
    sb3.py            Stable-Baselines3 adapter (any SB3 / sb3-contrib algorithm)
    native/           plain-PyTorch building blocks: buffers.py, networks.py, sac.py
  envs/
    factory.py        EnvFactory (gym.make + config-listed wrappers)
    custom/           your own envs; point_reach.py + assets/point_reach.xml is the template
  tracking/           Console, MLflow, W&B trackers behind one Tracker protocol
  training/           hooks.py, evaluation.py, runner.py
  tuning.py           Optuna study runner
tests/
```

### Run directory

Each run writes to `runs/<date>/<time>_<agent>_<env>_s<seed>/`:

| Path | Content |
|---|---|
| `config.yaml` | the validated config. `prltf-eval` rebuilds the run from it |
| `best/`, `final/` | saved models (best eval return, end of training) |
| `checkpoints/step_*/` | periodic checkpoints, if `checkpoint.every_steps > 0` |
| `media/eval/` | learning curve; videos, snapshots and trajectory plots if `media.every_steps > 0` |
| `train.log`, `.hydra/` | log file and Hydra's raw/override configs |

Multirun sweeps go to `runs/multirun/<timestamp>/<n>_<agent>_<env>_s<seed>/`, and tuning trials to
`runs/tune/<timestamp>_<agent>_<env>/trial_NNN/`.

---

## Usage

### Configuration

Everything is set in `configs/` and overridable from the command line:

```bash
uv run prltf-train agent=sb3_ppo env=hopper                       # pick components
uv run prltf-train agent=sb3_ppo agent.params.kwargs.learning_rate=1e-4 agent.params.n_envs=8
uv run prltf-train total_timesteps=1000000 eval.every_steps=25000 checkpoint.every_steps=100000
uv run prltf-train agent=torch_sac env=hopper --cfg job           # print the composed config
uv run prltf-train +env.kwargs.forward_reward_weight=2.0 env=half_cheetah   # `+` adds a key
```

Top-level keys: `seed`, `total_timesteps`, `device` (`auto` | `cpu` | `cuda`), `imports`, `eval`,
`checkpoint`, `media`, `tracking`. See `configs/train.yaml` for comments on each.

### Sweeps

Hydra's multirun runs the cartesian product, one job after another:

```bash
uv run prltf-train -m agent=sb3_ppo,sb3_sac,torch_sac env=hopper,walker2d seed=0,1,2
```

### Evaluation

```bash
uv run prltf-eval run_dir=runs/... checkpoint=best n_episodes=20
uv run prltf-eval run_dir=runs/... checkpoint=checkpoints/step_000100000 render=true
uv run prltf-eval run_dir=runs/... record=true      # video + snapshots + plot in eval/<ts>/media/
```

### Seeing and recording environments

```bash
uv run prltf-view env=hopper                        # MuJoCo viewer, random actions
uv run prltf-view env=hopper record=true            # headless: runs/view/<ts>_hopper/media/
uv run prltf-train agent=torch_sac env=point_reach media.every_steps=5000
```

With `media.every_steps` set, one evaluation episode is rendered every N steps and at the end,
and saved under `media/eval/` as an MP4, a strip of snapshots and a plot of rewards, actions and
observations. They're also logged to MLflow and W&B. Agents can log their own figures with
`hooks.log_figure(key, fig, step)`. Headless machines render with `MUJOCO_GL=egl` or
`MUJOCO_GL=osmesa`. Details:
[docs/how-to/see-and-record.md](docs/how-to/see-and-record.md).

### Tuning (Optuna)

```bash
uv run prltf-tune agent=sb3_ppo env=hopper tune.n_trials=50 total_timesteps=300000
uv run prltf-tune agent=torch_sac env=point_reach search_space=torch_sac tune.study_name=reach-v1
```

- The search space is `configs/search_space/<agent>.yaml` by default. Keys are dotted paths into
  the training config, and values are `float {low, high, log?, step?}`, `int {...}` or
  `categorical {choices}`.
- Each trial is a normal training run. Periodic eval returns feed the median pruner, and the
  objective is the final mean eval return.
- Studies are stored in `sqlite:///runs/optuna.db` and resume when you reuse the same
  `tune.study_name`. For parallel trials, start several `prltf-tune` processes with the same name.
  To browse the study, run `uvx optuna-dashboard sqlite:///runs/optuna.db`.

### Tracking

The console always prints eval results. Enable the other backends per run or in `configs/train.yaml`:

```bash
uv run prltf-train tracking.mlflow.enabled=true                    # local store: ./mlflow.db
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db           # http://127.0.0.1:5000
uv run prltf-train tracking.mlflow.enabled=true tracking.mlflow.tracking_uri=http://server:5000

uv run wandb login                                                 # once
uv run prltf-train tracking.wandb.enabled=true tracking.wandb.project=my-project
uv run prltf-train tracking.wandb.enabled=true tracking.wandb.mode=offline   # sync later
```

Runs are grouped by env id: the MLflow experiment, or the W&B group. Change it with
`tracking.experiment=...`. Logged data: the flattened config, `eval/*`, `rollout/*`, `train/*` and
SB3's `time/*` metrics, plus the `best/` and `final/` models and `config.yaml` as artifacts.

---

## Extending

### Add your own algorithm (plain PyTorch)

1. Copy `src/prltf/agents/native/sac.py` to `src/prltf/agents/native/my_algo.py`. Reuse
   `ReplayBuffer`, `mlp`, `SquashedGaussianActor` and `TwinQCritic` where they fit.
2. Change the params model, `learn`, and the update step. Keep the contract: call
   `hooks.on_step(num_timesteps)` regularly and stop when it returns `False`.
3. Register it: `@register_agent("my_algo")`, and import the module in `src/prltf/agents/__init__.py`.
4. Add `configs/agent/my_algo.yaml` (`name: my_algo`, `params: {...}`), and optionally
   `configs/search_space/my_algo.yaml`.
5. Run `uv run prltf-train agent=my_algo env=point_reach`. `tests/test_agents.py` shows the smoke test to add.

Algorithms living **outside this repo** don't need registration. Use `name: my_pkg.algos:MyAgent`,
or register them in a module and list it under `imports: [my_pkg.algos]`.

### Use another SB3 / sb3-contrib algorithm

Any `BaseAlgorithm` subclass works through the `sb3` adapter. Write a YAML file with
`algo: PPO` / `SAC` / `TD3` / `A2C` / `DQN` / `DDPG`, or an import path, e.g. after `uv add sb3-contrib`:

```yaml
# configs/agent/sb3_tqc.yaml
name: sb3
params:
  algo: sb3_contrib:TQC
  kwargs: {learning_starts: 5000, top_quantiles_to_drop_per_net: 2}
```

Everything in `kwargs` goes to the algorithm constructor. `policy_kwargs.activation_fn` and
similar may be given as import strings (`torch.nn.Tanh`).

### Add an environment

- **Any registered Gymnasium env**: add `configs/env/<name>.yaml` with `id`, `kwargs`,
  `max_episode_steps` and `wrappers`. Wrappers are `{target: import.path, kwargs: {}}`, applied in order.
- **Your own MuJoCo env**: copy `src/prltf/envs/custom/point_reach.py` and
  `assets/point_reach.xml`, then edit the model, `_get_obs`, `step` (reward/termination) and
  `reset_model`. Register it in `src/prltf/envs/custom/__init__.py` with a `max_episode_steps`
  (evaluation needs episodes to end) and add a `configs/env/...yaml`. Then smoke-test it with
  `prltf-train agent=random env=<name> total_timesteps=5000`.
- **An env in another package**: use Gymnasium's `id: "my_pkg.envs:MyEnv-v0"` syntax, or list
  the registering module under `imports:`.

### Add a tracker

Implement the methods of `prltf.tracking.base.Tracker` (`log_params`, `log_metrics`, `log_image`,
`log_video`, `log_artifact`, `close`), then add a config section and a branch in
`prltf.tracking.build_tracker`.

---

## Scaling notes

- **Parallel envs**: `agent.params.n_envs=8` plus `agent.params.vec_env=subproc` (SB3) or
  `agent.params.vectorization=async` (native) runs one process per env.
- **Parallel trials**: several `prltf-tune` processes on the same Optuna storage. Use a
  PostgreSQL/MySQL URL instead of SQLite when running across machines.
- **GPU**: this project installs CPU-only PyTorch. On a CUDA machine, change the index URL in
  `pyproject.toml` (`[[tool.uv.index]]`, e.g. `https://download.pytorch.org/whl/cu128`), then
  `uv lock --upgrade-package torch && uv sync`. `device: auto` will pick the GPU up. Small MLP
  policies (PPO on MuJoCo) are often faster on CPU anyway.
- **Containers / remote boxes**: see below.

## Docker / devcontainer

```bash
docker build -t prltf .
docker run --rm prltf pytest -q
docker run --rm -v "$PWD/runs:/app/runs" prltf prltf-train agent=sb3_sac env=hopper
```

The image uses CPU PyTorch and renders MuJoCo headlessly with OSMesa (`MUJOCO_GL=osmesa`; on GPU
hosts use `egl`). The venv lives at `/opt/venv`. `.devcontainer/devcontainer.json` builds the same
image for VS Code / Codespaces, mounts the project at `/app`, forwards port 5000 for the MLflow UI
(`mlflow ui --host 0.0.0.0`) and passes `WANDB_API_KEY` through from the host.

## Development

```bash
uv run pytest                 # full suite (~30 s on a laptop CPU)
uv run pytest -m "not slow"   # skip the per-agent training smoke tests
uv run ruff check . && uv run ruff format .
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs Ruff, the test suite and a
Docker build with a short training smoke test on every push to `main` and every pull request.

## Not included (yet)

TensorBoard, a TorchRL adapter, multi-agent envs (PettingZoo),
parallel Hydra launchers (e.g. `hydra-joblib-launcher`) and replay-buffer checkpointing. Each fits
behind the existing interfaces without changing them.

## License

[MIT](LICENSE) © 2026 AbdoullahBougataya
