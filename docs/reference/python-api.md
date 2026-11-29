# Python API

The public pieces of `prltf` you'll touch when extending the framework. Every public function
and class also has a docstring in the source.

## Agents — `prltf.agents`

### `Agent` (`prltf.agents.base`)

Abstract base class of every algorithm.

```python
class Agent(ABC):
    def __init__(self, env_factory: EnvFactory, params: Mapping[str, Any], *,
                 seed: int, device: torch.device) -> None
    def learn(self, total_timesteps: int, hooks: TrainingHooks) -> None          # abstract
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray  # abstract
    def save(self, path: Path) -> None                                           # abstract
    @classmethod
    def load(cls, path: Path, env_factory: EnvFactory, *,
             seed: int, device: torch.device) -> Self                            # abstract
    def close(self) -> None                                                      # optional, no-op
```

The base `__init__` stores `self.env_factory`, `self.seed` and `self.device`.

| Method | Contract |
|---|---|
| `__init__` | Validate `params` (ideally a Pydantic model with `extra="forbid"`) and build networks. Don't train. |
| `learn` | Run the training loop for about `total_timesteps` env steps. Call `hooks.on_step(num_timesteps)` regularly and stop when it returns `False`. May call `hooks.log` anytime. |
| `predict` | One **unbatched** observation in, one action out. Must not change training state. |
| `save` | Write everything `load` needs into directory `path` (create it). |
| `load` | Rebuild the agent from `save`'s files. |
| `close` | Release long-lived resources (vector envs, worker processes). Always called by the runner, even after a failure. |

### Registry (`prltf.agents.registry`, re-exported from `prltf.agents`)

| Function | Description |
|---|---|
| `register_agent(name: str)` | Class decorator. Raises `TypeError` for non-`Agent` classes, `ValueError` if `name` is taken by another class. |
| `get_agent_class(name: str) -> type[Agent]` | Registered name, or `"package.module:Class"`. Raises `KeyError` (listing the registered names) or `TypeError`. |
| `available_agents() -> list[str]` | Sorted registered names. |

Importing `prltf.agents` registers the built-ins: `random`, `sb3`, `torch_sac`.

### Native building blocks

Plain-PyTorch components in `prltf.agents.native` for writing your own algorithms.

| Object | Module | Description |
|---|---|---|
| `ReplayBuffer(capacity, obs_shape, action_shape, n_envs, *, seed=None)` | `buffers` | FIFO ring buffer. `add(obs, actions, rewards, next_obs, terminated, truncated)` takes one vector-env step (leading `n_envs` dim) and drops the NEXT_STEP autoreset transition. `sample(batch_size, device) -> Batch`. `len(buffer)` is the number of stored transitions. |
| `Batch` | `buffers` | Frozen dataclass of tensors: `obs`, `actions`, `rewards`, `next_obs`, `terminated`. |
| `mlp(in_dim, out_dim, hidden_sizes, activation=nn.ReLU)` | `networks` | `nn.Sequential` MLP with a linear output. |
| `SquashedGaussianActor(obs_dim, action_dim, hidden_sizes)` | `networks` | `forward(obs, deterministic=False) -> (action in [-1, 1], log_prob)`. |
| `TwinQCritic(obs_dim, action_dim, hidden_sizes)` | `networks` | `forward(obs, action) -> (q1, q2)`, each of shape `(batch,)`. |
| `TorchSACAgent`, `SACParams` | `sac` | The reference SAC agent and its params. |

## Environments — `prltf.envs.factory`

### `EnvFactory`

```python
@dataclass(frozen=True)
class EnvFactory:
    config: EnvConfig
    imports: tuple[str, ...] = ()
    def make(self, render_mode: str | None = None) -> gym.Env
    def thunk(self, render_mode: str | None = None) -> Callable[[], gym.Env]
    def spaces(self) -> tuple[gym.Space, gym.Space]        # (observation_space, action_space)
```

`make` imports `imports`, calls `gymnasium.make(id, max_episode_steps=..., **kwargs)` and applies
the wrappers in order. `thunk` returns a picklable constructor for vector envs, including
subprocess ones. Importing the module registers the custom envs in `prltf.envs.custom`.

## Training — `prltf.training`

### `TrainingHooks` (`prltf.training.hooks`)

Created by the runner and passed to `Agent.learn`.

| Member | Description |
|---|---|
| `log(metrics, step)` | Send metrics to the trackers. |
| `on_step(step) -> bool` | Runs the evaluation and checkpoint due at `step`. Returns `False` when the agent must stop. |
| `evaluate(step) -> EvalResult` | Evaluate now, log `eval/*`, save `best/` on improvement, call the eval listeners. |
| `final_evaluation() -> EvalResult` | Evaluate at `last_step`, reusing an evaluation already done at that step. |
| `request_stop()` | Make the next `on_step` return `False`. |
| `last_step` | Highest step passed to `on_step`. |
| `last_eval`, `best` | `(step, EvalResult)` or `None`. |

`EvalListener = Callable[[int, EvalResult], None]` is called after every evaluation. It may raise
(e.g. `optuna.TrialPruned`) or call `request_stop()`.

`next_threshold(step, every) -> int` returns the first multiple of `every` greater than `step`.

### Evaluation (`prltf.training.evaluation`)

```python
def evaluate(agent: Agent, env: gym.Env, n_episodes: int, *, seed: int,
             deterministic: bool = True) -> EvalResult
```

Runs complete episodes, resetting episode `i` with `seed + i`.

`EvalResult` is a frozen dataclass with fields `returns` and `lengths` (tuples), properties
`mean_return`, `std_return` and `mean_length`, and `to_metrics(prefix="eval/") -> dict[str, float]`.

### Runner (`prltf.training.runner`)

```python
def run_training(cfg: RunConfig, run_dir: Path, *,
                 eval_listeners: Sequence[EvalListener] = ()) -> TrainResult
```

Runs one job: saves `config.yaml`, seeds, builds the env factory, trackers, agent and hooks,
calls `learn`, then saves `final/` and runs the final evaluation. Exceptions propagate, and
trackers are closed with `failed=True`.

`TrainResult` fields: `run_dir`, `final_step`, `final_eval`, `best_step`, `best_eval`,
`wall_time_s`. Other names: `EVAL_SEED_OFFSET = 10_000`, and `default_run_name(cfg)`.

## Tracking — `prltf.tracking`

```python
class Tracker(Protocol):
    def log_params(self, params: Mapping[str, Any]) -> None
    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None
    def log_artifact(self, path: Path) -> None          # file or directory
    def close(self, failed: bool = False) -> None
```

| Object | Description |
|---|---|
| `build_tracker(cfg, *, run_dir, run_name, experiment) -> CompositeTracker` | Console tracker plus every enabled backend. |
| `ConsoleTracker` | Logs `eval/*` at INFO, other metrics at DEBUG. |
| `CompositeTracker(trackers)` | Fans every call out; closes in reverse order. |
| `MLflowTracker` (`prltf.tracking.mlflow_tracker`) | One MLflow run; params flattened to dotted keys. |
| `WandbTracker` (`prltf.tracking.wandb_tracker`) | One W&B run; metrics plotted against `global_step`. |

## Tuning — `prltf.tuning`

| Function | Description |
|---|---|
| `run_study(base_config, space, settings, *, study_name, out_dir) -> optuna.Study` | Create or resume the study and run `settings.n_trials` trials. |
| `sample_params(trial, space) -> dict[str, Any]` | One sampled value per dotted path. |
| `build_trial_config(base_config, sampled, *, run_name) -> RunConfig` | Apply the samples to a deep copy and validate. |
| `make_pruning_listener(trial) -> EvalListener` | Reports eval returns; raises `optuna.TrialPruned` when the pruner says so. |

## Configuration models — `prltf.config`

Pydantic models, all with `extra="forbid"`: `RunConfig`, `AgentConfig`, `EnvConfig`,
`WrapperSpec`, `EvalConfig`, `CheckpointConfig`, `TrackingConfig`, `MLflowConfig`,
`WandbConfig`, `EvalJobConfig`, `TuneSettings`, `SamplerConfig`, `PrunerConfig`, `SearchSpace`,
`FloatParam`, `IntParam`, `CategoricalParam`. Their fields are documented in
[Configuration](configuration.md).

## Utilities — `prltf.utils`

| Function | Description |
|---|---|
| `seed_everything(seed)` | Seed `random`, NumPy and PyTorch. |
| `resolve_device(spec) -> torch.device` | `"auto"` → CUDA if available, else CPU. |
| `import_modules(names)` | Import modules for their side effects. |
| `import_object(path)` | Import `"package.module:attr"` (or `"package.module.attr"`). |
| `set_by_path(tree, dotted_path, value)` | Set a nested dict value, creating levels. Raises `TypeError` if a level isn't a mapping. |
