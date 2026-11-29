"""Custom Gymnasium environments shipped with PRLTF.

Importing this package registers the envs with Gymnasium. ``prltf.envs.factory`` imports it, so
the registration also happens inside subprocess vector-env workers.
"""

import gymnasium

gymnasium.register(
    id="prltf/PointReach-v0",
    entry_point="prltf.envs.custom.point_reach:PointReachEnv",
    max_episode_steps=200,
)
