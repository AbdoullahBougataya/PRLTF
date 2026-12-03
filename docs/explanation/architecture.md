# Architecture

PRLTF exists to make one thing cheap: trying *any* algorithm on *any* environment, and comparing
the results fairly. This page explains the design choices behind that goal.

## The central idea: the agent owns the loop

Most RL frameworks own the training loop and ask algorithms to fill in hooks such as
`collect_rollout` or `update`. That works until an algorithm doesn't fit the loop's shape:

- **On-policy** methods (PPO) collect a batch of rollouts, then run several epochs over it.
- **Off-policy** methods (SAC) interleave single env steps with gradient updates from a buffer.
- **Evolutionary** methods evaluate whole populations of policies, often in parallel.
- **Model-based** methods split time between real steps, model fitting and imagined rollouts.

Forcing these into one loop produces either a loop full of special cases or algorithms bent
out of shape. PRLTF turns the relationship around: **the agent runs its own loop, and the
framework provides everything around it.**

```mermaid
flowchart LR
    CLI["prltf-train / prltf-tune"] --> CFG["Hydra compose<br/>+ Pydantic validate"]
    CFG --> RUN["run_training"]
    RUN -->|EnvFactory| AGENT["Agent.learn()<br/>(agent's own loop)"]
    AGENT -->|"hooks.on_step(steps)<br/>hooks.log(metrics)"| HOOKS["TrainingHooks"]
    HOOKS -->|"predict / save"| AGENT
    HOOKS --> EVAL["evaluation<br/>best / checkpoints"]
    HOOKS --> TRK["Console · MLflow · W&B"]
    HOOKS --> LST["eval listeners<br/>(Optuna pruning)"]
```

The contract between them is deliberately tiny. The agent calls `hooks.on_step(steps)` now and
then, and stops when it returns `False`. In exchange it gets periodic evaluation, best-model
saving, checkpoints, metric tracking and Optuna pruning, without writing any of it. A new
algorithm is a class with four methods (see [Tutorial 2](../tutorials/02-write-your-own-agent.md)).

## Why agents receive an `EnvFactory`, not an env

Batching environments is an algorithmic decision. SB3 wants its own `VecEnv` with
`VecNormalize`. The native SAC uses `gymnasium.vector`. An evolution strategy might want 64
independent envs, and a hill climber wants exactly one. If the framework built "the env", it
would have to guess.

So agents receive an `EnvFactory`: a small, picklable recipe (`id`, `kwargs`, time limit,
wrappers) that can make as many envs as needed, in this process or in subprocess workers. The
framework uses the same recipe to build a separate evaluation env, so every agent is evaluated
under identical conditions, whatever batching it uses for training.

## Why evaluation goes through `predict`

Evaluation calls `agent.predict(obs)` on a plain single env, one observation at a time. It's
slower than a vectorized evaluation, but it treats every agent identically: SB3, native PyTorch,
NumPy hill-climbing, or anything else. It's also exactly the interface you'd use to deploy a
policy, so an evaluation score measures what you'd actually ship. Agents that transform
observations, like SB3 with `VecNormalize`, do so inside `predict`.

## Registries: one for agents, none for environments

Agents are found by name through a small registry (`@register_agent`), with an import-path
fallback (`package.module:Class`) so external code can plug in without touching this repo.

Environments get **no** extra registry. Gymnasium already has one (`gymnasium.register`, plus
`module:EnvId` ids), and a second one would only add a place to forget to register things.

## Trackers behind one protocol

MLflow, W&B and the console all implement a six-method `Tracker` protocol (params, metrics,
images, videos, artifacts, close), and a `CompositeTracker` fans calls out to whichever are
enabled. Agents never talk to a tracker directly; they call `hooks.log` (and `hooks.log_figure`
for plots). Adding TensorBoard or another backend means adding one class, and no agent changes.

## Failing fast

Configs are validated before anything starts, including each agent's own hyperparameters, so a
typo costs seconds rather than a wasted night of training. During a run, exceptions propagate:
the runner closes trackers with a *failed* status and releases envs and worker processes, but it
never hides an error. That's also how Optuna pruning works: a pruned trial is simply an exception
(`TrialPruned`) raised from an eval listener.

## Trade-offs and limits

- **CPU-first.** PyTorch is installed CPU-only, because small MLP policies on MuJoCo are usually
  simulator-bound. Switching to CUDA is a one-line index change
  (see [Train on a GPU](../how-to/use-a-gpu.md)).
- **Sequential sweeps.** Hydra multiruns run one job at a time. Parallelism comes from vector envs
  inside a job, or from several `prltf-tune` processes sharing an Optuna study.
- **Standalone Optuna runner.** Hydra's Optuna sweeper plugin only supports Optuna < 3, so
  tuning is a small runner of its own (`prltf.tuning`) rather than a Hydra sweeper.
- **Final return as the tuning objective.** It's simple and robust to lucky early evaluations,
  but noisy. Increase `eval.n_episodes` when tuning.
- **Single-agent only.** Multi-agent envs (PettingZoo) would need a different `Agent` contract.
- **Editable install.** `configs/` is found relative to the source tree, so the package must be
  installed in editable mode, as `uv sync` does. Add other config directories with
  `hydra.searchpath`.
