# How to see environments and record episodes

PRLTF can show an environment live in the MuJoCo viewer, or render episodes off-screen and save
each one as a video, a strip of snapshots and a trajectory plot. Recordings made during training
are also sent to MLflow and W&B when those are enabled.

## Look at an environment

Watch an environment with random actions, without training anything. This is handy while you
build your own env:

```bash
uv run prltf-view env=hopper
uv run prltf-view env=point_reach n_episodes=3 seed=4
```

This opens the viewer window, so it needs a desktop session. In the window, **Space** pauses,
**→** advances one step while paused, **Tab** switches cameras, **S** / **F** slow down / speed up,
**C** shows contact forces and **H** hides the menu. The log prints each episode's return.

Without a display (SSH, Docker, CI), record one episode instead:

```bash
uv run prltf-view env=hopper record=true
```

```
Recorded episode: return 18.44 over 26 steps, saved to .../runs/view/2026-12-03_14-22-52_hopper/media
```

That folder holds `video.mp4`, `snapshots.png` and `trajectory.png`, described in
[What a recording contains](#what-a-recording-contains).

## Watch or record a trained agent

```bash
uv run prltf-eval run_dir=runs/... render=true n_episodes=3   # viewer window
uv run prltf-eval run_dir=runs/... record=true                # files, no display needed
```

`record=true` records one extra episode with the same seed as the first evaluation episode, and
saves it to `<run_dir>/eval/<timestamp>/media/`. It works with or without `render=true`. See
[Evaluate and watch a trained agent](evaluate-a-run.md) for the other `prltf-eval` options.

## Record during training

```bash
uv run prltf-train agent=torch_sac env=point_reach total_timesteps=20000 media.every_steps=5000
```

Every 5,000 steps, and once more at the end, the framework renders one episode on the evaluation
env and saves it under `media/eval/` in the run directory:

| File | Content |
|---|---|
| `media/eval/video/step_NNNNNNNNN.mp4` | The episode as an MP4 video. |
| `media/eval/snapshots/step_NNNNNNNNN.png` | Five evenly spaced frames side by side. |
| `media/eval/trajectory/step_NNNNNNNNN.png` | Reward, actions and observations against the env step. |

The episode always starts from the same state (the first evaluation seed) and uses the evaluation
`deterministic` setting. Comparing the files of successive steps therefore shows how the behaviour
changes, not luckier episodes.

Every run that evaluated at least twice also gets `media/eval/learning_curve/step_NNNNNNNNN.png`,
the evaluation return against env steps. It's a plain plot, so it needs no rendering and no
`media` setting.

### Choose what to record

| Override | Effect |
|---|---|
| `media.video=false` | No video. |
| `media.snapshots=8` | Eight frames in the strip; `0` = no strip. |
| `media.trajectory=false` | No trajectory plot. |
| `media.fps=30` | Video frame rate. The default, the env's `render_fps`, plays in real time. |

The same keys work with `prltf-eval` and `prltf-view` (e.g. `media.video=false`).

### What it costs

Rendering is the slow part. On a laptop with an integrated GPU, recording a 200-step PointReach
episode at 480×480 takes about 4 seconds, and the time grows with episode length and frame size.
Choose `media.every_steps` so that recordings stay a small share of the run.

## What a recording contains

- **Video:** H.264 MP4, one frame per env step, including the reset frame.
- **Snapshots:** frames picked at evenly spaced steps from the first to the last, each labelled
  with its step. Only these few frames stay in memory; the video is written frame by frame, so
  long episodes don't fill the RAM.
- **Trajectory plot:** the reward per step on top, then actions, then observations. With more
  than 8 dimensions, actions or observations are drawn as a heatmap of per-dimension z-scores
  instead of lines. Discrete actions show up one-hot encoded.

## See recordings in MLflow or W&B

With [tracking](track-experiments.md) enabled, recordings are logged at their training step:

- **MLflow:** images (snapshots, trajectory, learning curve) appear on the run's
  **Model metrics** tab next to the `eval/*` charts. Expand one to step through the recordings
  with a slider. The files are under `images/` in the artifacts, with `/` in the key written as
  `~`. Videos are artifacts under `media/eval/video/`, which the artifact viewer plays.
- **W&B:** the panels `eval/video`, `eval/snapshots`, `eval/trajectory` and
  `eval/learning_curve` appear in the run's workspace, with a step slider.

## Change the frame size or camera

MuJoCo envs take the frame size and the camera as `gymnasium.make` arguments, so set them under
`env.kwargs` (with `+`, since the keys aren't in the env config yet):

```bash
uv run prltf-view env=hopper record=true +env.kwargs.width=640 +env.kwargs.height=368
uv run prltf-view env=hopper record=true +env.kwargs.camera_name=track
```

Prefer sizes that are multiples of 16: the video encoder resizes other sizes, with a warning.
Camera names are defined in the env's XML file.

## Log your own figures from an agent

Inside `learn`, `hooks.log_figure` saves a Matplotlib figure under `media/<key>/` and sends it
to the trackers, at the step you give:

```python
from matplotlib.figure import Figure

if step % 10_000 == 0:
    fig = Figure(figsize=(5, 3))
    ax = fig.subplots()
    ax.hist(q_values, bins=50)
    ax.set_xlabel("Q value")
    hooks.log_figure("train/q_values", fig, step)  # media/train/q_values/step_NNNNNNNNN.png
```

Build figures with `matplotlib.figure.Figure` as above, not `pyplot`: they need no GUI backend
and are freed like any other object. With `pyplot`, close them with `plt.close(fig)` after
logging. For a raw `HxWx3` `uint8` array (a rendered frame, say), use
`hooks.log_image(key, image, step)`.

## Render without a display

Off-screen rendering needs an OpenGL backend, chosen by the `MUJOCO_GL` environment variable:

| `MUJOCO_GL` | Needs | Notes |
|---|---|---|
| unset | — | Gymnasium tries `glfw`, then `egl`, then `osmesa`. |
| `glfw` | A display | The default on a desktop. |
| `egl` | A GPU driver or Mesa | Headless and fast. Use it on GPU servers. |
| `osmesa` | `libosmesa6` (`apt install libosmesa6`) | Headless, on the CPU, slower. The Docker image and CI use it. |

```bash
MUJOCO_GL=egl uv run prltf-train ... media.every_steps=20000
```

The viewer window (`render=true`, or `prltf-view` without `record=true`) always needs a display.

## Troubleshooting

| Error | Cause |
|---|---|
| `... does not support render_mode='rgb_array'` | The env can't render frames. Turn recording off for it. |
| `No OpenGL backend could be imported` | No backend works: set `MUJOCO_GL` as described above. |
| `The env metadata has no render_fps` | The env doesn't declare a frame rate: set `media.fps`. |
