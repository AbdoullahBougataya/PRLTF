"""PointReach: a minimal custom MuJoCo environment, meant as a template for your own envs.

A point mass on a plane is driven by two motors (x and y) and must reach a target whose position
is re-sampled on every reset. It trains in a few minutes on a CPU, so it is also handy as a quick
end-to-end check of an agent.

To build your own env from this template:
1. Copy ``assets/point_reach.xml`` and edit the model (bodies, joints, actuators, sensors).
2. Copy this class and change ``_get_obs`` (and the observation space shape), ``step`` (reward,
   termination) and ``reset_model`` (initial-state distribution).
3. Register it in ``prltf/envs/custom/__init__.py`` (or in any module listed under ``imports:``),
   then add a ``configs/env/<name>.yaml`` pointing at the new id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

XML_PATH = Path(__file__).parent / "assets" / "point_reach.xml"

DEFAULT_CAMERA_CONFIG = {"distance": 3.0, "elevation": -60.0, "lookat": np.array([0.0, 0.0, 0.0])}


class PointReachEnv(MujocoEnv, utils.EzPickle):
    """Drive a point mass to a randomly placed target.

    Observation (6, float64): ``[x, y, vx, vy, target_x - x, target_y - y]``.
    Action (2, float32 in [-1, 1]): motor commands along x and y.
    Reward: ``-distance_to_target - ctrl_cost_weight * ||action||^2``.
    The episode never terminates on its own; the time limit is set at registration.
    ``info["success"]`` is True while the point is within ``success_radius`` of the target.
    """

    # gym.make reads render_modes from the class; render_fps is added per instance in __init__.
    metadata = {"render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"]}

    def __init__(
        self,
        xml_file: str = str(XML_PATH),
        frame_skip: int = 5,
        default_camera_config: dict[str, Any] = DEFAULT_CAMERA_CONFIG,
        ctrl_cost_weight: float = 0.01,
        target_range: float = 0.8,
        success_radius: float = 0.05,
        reset_noise_scale: float = 0.1,
        **kwargs: Any,
    ) -> None:
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            default_camera_config,
            ctrl_cost_weight,
            target_range,
            success_radius,
            reset_noise_scale,
            **kwargs,
        )
        self._ctrl_cost_weight = ctrl_cost_weight
        self._target_range = target_range
        self._success_radius = success_radius
        self._reset_noise_scale = reset_noise_scale

        observation_space = Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float64)
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=observation_space,
            default_camera_config=default_camera_config,
            **kwargs,
        )
        # MujocoEnv checks render_fps against dt, so set it once dt is known (as Gymnasium v5 does).
        self.metadata = {**type(self).metadata, "render_fps": int(np.round(1.0 / self.dt))}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply the motor command for ``frame_skip`` physics steps and score the new state."""
        self.do_simulation(action, self.frame_skip)
        observation = self._get_obs()

        distance = float(np.linalg.norm(observation[4:6]))
        ctrl_cost = self._ctrl_cost_weight * float(np.sum(np.square(action)))
        reward = -distance - ctrl_cost
        info = {
            "distance": distance,
            "success": distance < self._success_radius,
            "reward_dist": -distance,
            "reward_ctrl": -ctrl_cost,
        }

        if self.render_mode == "human":
            self.render()
        # truncated=False: the time limit is handled by the TimeLimit wrapper added by gym.make.
        return observation, reward, False, False, info

    def reset_model(self) -> np.ndarray:
        """Place the point near the origin and the target uniformly inside ``target_range``."""
        noise = self._reset_noise_scale
        qpos = self.init_qpos + self.np_random.uniform(-noise, noise, size=self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(-noise, noise, size=self.model.nv)
        # Move the mocap target first: set_state runs mj_forward, which then sees the new target.
        target_xy = self.np_random.uniform(-self._target_range, self._target_range, size=2)
        self.data.mocap_pos[0, :2] = target_xy
        self.set_state(qpos, qvel)
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        position = self.data.qpos[:2].copy()
        velocity = self.data.qvel[:2].copy()
        to_target = self.data.mocap_pos[0, :2] - position
        return np.concatenate([position, velocity, to_target])
