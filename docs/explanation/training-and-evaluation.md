# Training, evaluation and reproducibility

This page explains what happens during a run: how progress is counted, when and how agents are
evaluated, what "best" means, and how far results are reproducible.

## Counting progress in environment steps

All budgets and schedules (`total_timesteps`, `eval.every_steps`, `checkpoint.every_steps`) are
in **environment steps, summed over parallel envs**. Env steps are the one unit every algorithm
shares, unlike updates, epochs or generations, so they make runs of different algorithms
comparable on the same axis.

Agents report their count through `hooks.on_step(steps)`, and they rarely advance one step at a
time: PPO with 4 envs advances by 4 per call, and the tutorial's hill climber by 600. So the
schedules don't wait for an exact step number. They fire when a **threshold is crossed**. With
`every_steps=10000`, the evaluations happen at the first reported steps at or past 10000, 20000,
and so on (e.g. 10200 and 20400). After each one, the next threshold is the next multiple of
`every_steps` above the current step. A big jump therefore triggers one evaluation, not a burst
of catch-up evaluations.

## How evaluation works

Evaluation uses a **separate environment** built from the same `EnvFactory`, never the
training envs. That matters because:

- training envs may be mid-episode, normalized, or running in other processes;
- every agent, whatever its batching, is measured in exactly the same setting.

Each evaluation runs `eval.n_episodes` complete episodes through `agent.predict`, with
deterministic actions by default (the policy's mean or best action, not exploration noise).

Episode *i* of every evaluation is reset with the same seed, `seed + 10000 + i`. Successive
evaluations therefore see the **same start states and targets**, so a change in score reflects a
change in the policy, not luckier episodes. The offset keeps evaluation episodes distinct from the
training episodes.

## Recordings

Recordings (`media.every_steps`) follow the same threshold rule, plus one at the end of training.
Each one renders a single extra episode on the evaluation env, reset with the first evaluation
seed and using the evaluation `deterministic` setting. The recorded episode is therefore the first
evaluation episode replayed with rendering on. It is a separate rollout, so its return isn't part
of `eval/*`, and with deterministic actions on a deterministic env it matches that episode
exactly. Recordings run after the evaluation and the checkpoint due at the same step.

Rendering only happens in these episodes. Training envs never render, so recording doesn't slow
down data collection, and vector envs in subprocesses need no OpenGL context.

## Best vs. final model

After each evaluation the framework compares the mean return with the best so far and, if it
improved, saves the agent to `best/`. At the end, the agent is saved to `final/` and evaluated
one last time. That final evaluation also competes for `best/`, and it is skipped if a periodic
evaluation already happened at the same step.

The two often differ, because RL training curves are noisy and can degrade. `prltf-eval` loads
`best/` by default. `final/` is what training actually ended with, and it's the one used as the
tuning objective (the final mean eval return).

## Stopping early

There are two ways a run stops before its budget:

- **Graceful.** Anything can call `hooks.request_stop()` (an eval listener, for example). The
  next `on_step` returns `False` and the agent leaves its loop. The run then finishes normally,
  with a final save and evaluation.
- **By exception.** Optuna pruning raises `TrialPruned` from an eval listener. It propagates
  through the agent's loop, and the runner marks trackers as failed and closes envs and worker
  processes. Optuna records the trial as pruned.

## Observation normalization (SB3)

With `normalize` set, SB3's `VecNormalize` keeps running statistics of observations (and
returns) during training. The policy only works on normalized inputs, so the statistics are part
of the model: they are saved as `vecnormalize.pkl` next to `model.zip`, and `predict` applies
them. During training-time evaluations the current statistics are used *without being updated*.
A loaded agent has them frozen.

## Vector envs and episode boundaries

Gymnasium vector envs reset finished sub-environments automatically. Since Gymnasium 1.0 the
default mode is *next-step* autoreset: after an episode ends, the **next** `step()` call only
resets that sub-env. It returns the new episode's first observation and ignores the action.
That step is not a real transition. Storing it would teach the critic that the final state leads
to a random start state, so the native `ReplayBuffer` drops it.

The buffer also stores `terminated` but not `truncated` for bootstrapping. Hitting a time limit
(truncation) doesn't mean the future is worth zero, so the target still bootstraps from the next
state. Only a true terminal state cuts it off. Both rules are covered by tests in
`tests/test_buffers.py`.

## Reproducibility

`seed` drives everything the framework controls: Python, NumPy and PyTorch RNGs, the agent's own
RNGs, the training envs' reset seeds, and the evaluation episode seeds. On the same machine with
the same software, a run is typically repeatable.

Exact repeatability is **not** guaranteed across machines, library versions, thread counts or
GPUs: floating-point reductions in PyTorch and MuJoCo can differ in their last bits, and RL
amplifies small differences over time. Asynchronous/subprocess vector envs can also change
timing-dependent behaviour. The robust practice is the one the framework makes cheap: **run
several seeds** (`-m 'seed=range(5)'`) and compare distributions, not single runs.
