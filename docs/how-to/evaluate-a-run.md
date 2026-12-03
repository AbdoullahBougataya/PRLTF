# How to evaluate and watch a trained agent

`prltf-eval` reloads a model saved by a training run and runs fresh evaluation episodes.

## Score a run's best model

```bash
uv run prltf-eval run_dir=runs/2026-11-29/15-42-39_torch_sac_point_reach_s0 n_episodes=10
```

```
.../best | 10 episodes | mean return -7.54 ± 3.21 | mean length 200.0
```

To evaluate the most recent single run, use `run_dir=$(ls -dt runs/20*/* | head -1)`.

## Pick a different model

```bash
uv run prltf-eval run_dir=... checkpoint=final
uv run prltf-eval run_dir=... checkpoint=checkpoints/step_000100000
```

`checkpoint` is a sub-directory of the run. Periodic checkpoints only exist if the run was
trained with `checkpoint.every_steps` > 0.

## Watch it

```bash
uv run prltf-eval run_dir=... render=true n_episodes=3
```

This opens the MuJoCo viewer, so it needs a desktop session (not SSH or Docker without a display).

## Record it

```bash
uv run prltf-eval run_dir=... record=true
```

```
Recorded episode: return -11.39 over 200 steps, saved to .../eval/2026-12-03_14-31-41/media
```

This saves a video, a strip of snapshots and a trajectory plot of one extra episode (with the
first evaluation seed) to `<run_dir>/eval/<timestamp>/media/`. It renders off-screen, so it
works without a display. See [See environments and record episodes](see-and-record.md).

## Other options

| Override | Effect |
|---|---|
| `deterministic=false` | Sample actions from the policy instead of using its mean/best action. |
| `seed=123` | Evaluate on different episodes (the default reuses the run's evaluation seeds). |
| `device=cpu` | Load a GPU-trained model on CPU. |

Evaluate a run inside a multirun or tuning folder the same way, e.g.
`run_dir=runs/multirun/2026-11-29_15-46-58/2_sb3_sac_inverted_pendulum_s0`.

Each evaluation's log is saved to `<run_dir>/eval/<timestamp>/eval.log`, next to its `media/`
folder if you recorded.
