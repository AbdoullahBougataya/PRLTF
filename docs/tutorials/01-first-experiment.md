# Tutorial 1: Your first experiment

In this tutorial you will train a reinforcement-learning agent, compare it with a random
baseline, look at what a run leaves on disk, and watch the trained agent move.

It takes about 10 minutes, most of it waiting for training. You need the project installed
(`git clone`, then `uv sync`, see the [README](../../README.md#quick-start)). No GPU is needed.

## The task: PointReach

We will use **PointReach**, a small MuJoCo environment that ships with the project. A blue ball on
a plane is pushed by two motors and has to reach a red target, which moves to a new random spot
every episode. Each episode lasts 200 steps. Every step, the reward is minus the distance to the
target, so a perfect agent scores close to 0 and a poor one scores around −100.

## Step 1: Measure a baseline

Before training anything, find out how well *random* actions do:

```bash
uv run prltf-train agent=random env=point_reach total_timesteps=5000 eval.every_steps=2500
```

The command picks the `random` agent from `configs/agent/random.yaml` and the env from
`configs/env/point_reach.yaml`. The other two arguments override single values. When it finishes,
you'll see lines like:

```
step 2500 | eval/mean_return=-136.4 eval/std_return=32.34 eval/mean_length=200
step 5000 | eval/mean_return=-158.3 eval/std_return=34.57 eval/mean_length=200
Done in 0.8s: final mean return -158.30, best -136.38 (step 2500). Run dir: .../runs/...
```

**Remember this range: about −100 to −160.** Random actions vary from run to run, but this is
what "no skill" looks like.

## Step 2: Train a real agent

Now train the built-in Soft Actor-Critic (SAC) implementation:

```bash
uv run prltf-train agent=torch_sac env=point_reach total_timesteps=20000 eval.every_steps=4000
```

This takes about 4 minutes on a laptop CPU. The first 5,000 steps use random actions to fill the
replay buffer, then learning starts. With `eval.every_steps=4000` you get an evaluation every
4,000 steps:

```
step 4000 | eval/mean_return=-191.3 eval/std_return=58.9 eval/mean_length=200
step 8000 | eval/mean_return=-15.62 eval/std_return=8.143 eval/mean_length=200
step 12000 | eval/mean_return=-9.981 eval/std_return=3.536 eval/mean_length=200
step 16000 | eval/mean_return=-9.122 eval/std_return=3.053 eval/mean_length=200
step 20000 | eval/mean_return=-8.272 eval/std_return=3.23 eval/mean_length=200
Done in 207.9s: final mean return -8.27, best -8.27 (step 20000). Run dir: .../runs/..._torch_sac_point_reach_s0
```

Your numbers will differ a little, but the return should end up **around −10**, roughly ten times
better than random. The agent has learned to drive the ball to the target. The step-4000 score
is worse than random because learning only starts at step 5,000: the untrained network's
deterministic actions push the ball in a roughly fixed direction, away from most targets.

## Step 3: Look at what the run saved

Every run gets its own directory under `runs/<date>/<time>_<agent>_<env>_s<seed>/`. List the newest one:

```bash
ls -A $(ls -dt runs/20*/* | head -1)
```

```
best  config.yaml  final  .hydra  media  train.log
```

- `config.yaml` is the complete, validated configuration of this run.
- `best/` holds the model with the highest evaluation return; `final/` holds the model at the end.
- `media/eval/learning_curve/` holds a plot of the evaluation return against training steps.
- `train.log` has the same log lines you saw in the terminal.

## Step 4: Watch the agent

Load the best model and evaluate it on 10 fresh episodes:

```bash
uv run prltf-eval run_dir=$(ls -dt runs/20*/* | head -1) n_episodes=10
```

```
.../best | 10 episodes | mean return -7.54 ± 3.21 | mean length 200.0
```

If you're on a desktop, add `render=true` to open the MuJoCo viewer and watch the ball chase
the target:

```bash
uv run prltf-eval run_dir=$(ls -dt runs/20*/* | head -1) render=true n_episodes=3
```

No display, or want to keep a copy? Record an episode instead:

```bash
uv run prltf-eval run_dir=$(ls -dt runs/20*/* | head -1) record=true
```

```
Recorded episode: return -11.39 over 200 steps, saved to .../eval/2026-12-03_14-31-41/media
.../best | 10 episodes | mean return -7.54 ± 3.21 | mean length 200.0
```

That folder holds `video.mp4`, `snapshots.png` (five frames from the episode, side by side) and
`trajectory.png` (reward, actions and observations against time). In the snapshots, the blue
ball covers the red target by step 48 and stays there. The trajectory plot shows the same thing
as numbers: the reward climbs to about 0 within roughly 35 steps, and the actions settle at 0
soon after.

## Step 5: Change one thing

Experiments are mostly "change one thing and compare". Try a different seed and a smaller network:

```bash
uv run prltf-train agent=torch_sac env=point_reach total_timesteps=20000 seed=1 \
    'agent.params.hidden_sizes=[64,64]'
```

(The quotes stop your shell from treating `[...]` as a file pattern.)

Any value in the config can be overridden this way. To see the complete config a command would
use, without running it, add `--cfg job`:

```bash
uv run prltf-train agent=torch_sac env=point_reach --cfg job
```

## What you learned

- `prltf-train agent=<name> env=<name>` trains any agent on any environment.
- A random baseline tells you what "no skill" scores.
- Each run directory holds the config, the best and final models, and a log.
- `prltf-eval` reloads a saved model to score, watch (`render=true`) or record (`record=true`) it.

**Next:** [Tutorial 2: Write your own agent](02-write-your-own-agent.md), or browse the
[how-to guides](../index.md#how-to-guides) for sweeps, tuning and tracking.
