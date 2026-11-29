# Environments

## Shipped env configs

| Config file | Gymnasium id | Notes |
|---|---|---|
| `inverted_pendulum` | `InvertedPendulum-v5` | Default env. Fast; max return 1000. |
| `hopper` | `Hopper-v5` | |
| `half_cheetah` | `HalfCheetah-v5` | |
| `walker2d` | `Walker2d-v5` | |
| `ant` | `Ant-v5` | |
| `humanoid` | `Humanoid-v5` | Hardest; needs millions of steps. |
| `point_reach` | `prltf/PointReach-v0` | Custom template env (below). Trains in minutes on a CPU. |

All Gymnasium MuJoCo envs accept extra `kwargs` (e.g. `forward_reward_weight`, `xml_file`); see
the [Gymnasium MuJoCo docs](https://gymnasium.farama.org/environments/mujoco/).

## PointReach (`prltf/PointReach-v0`)

Source: `src/prltf/envs/custom/point_reach.py`, model `assets/point_reach.xml`. Registered in
`src/prltf/envs/custom/__init__.py`.

A point mass (blue sphere) on a plane moves along two slide joints driven by two motors. A
target (red, a mocap body) is placed at random on every reset.

| Property | Value |
|---|---|
| Observation | `Box(-inf, inf, (6,), float64)`: `[x, y, vx, vy, target_x − x, target_y − y]` |
| Action | `Box(-1, 1, (2,), float32)`: motor commands along x and y (gear 2) |
| Reward | `−distance_to_target − ctrl_cost_weight · ‖action‖²` |
| Termination | Never (no terminal states) |
| Truncation | After 200 steps (`max_episode_steps`) |
| Time step | `dt = 0.05 s` (physics step 0.01 s × `frame_skip` 5), so `render_fps = 20` |
| Start state | Point near the origin (uniform noise `±reset_noise_scale` on position and velocity) |
| `info` | `distance`, `success` (distance < `success_radius`), `reward_dist`, `reward_ctrl` |

Constructor kwargs (set them in `configs/env/point_reach.yaml` under `kwargs`):

| Kwarg | Default | Description |
|---|---|---|
| `ctrl_cost_weight` | `0.01` | Weight of the action-magnitude penalty. |
| `target_range` | `0.8` | Target x and y are drawn uniformly from `[-target_range, target_range]`. |
| `success_radius` | `0.05` | Distance that counts as success in `info["success"]`. |
| `reset_noise_scale` | `0.1` | Scale of the initial position/velocity noise. |
| `frame_skip` | `5` | Physics steps per env step. |
| `xml_file` | bundled XML | Path to a different MuJoCo model. |
| `render_mode` | `None` | `human`, `rgb_array`, `depth_array` or `rgbd_tuple`. |

Reference scores (seed 0): random about −100 to −160, `torch_sac` after 20k steps about −8.
