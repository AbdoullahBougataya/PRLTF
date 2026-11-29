# Built-in agents

Select one with `agent=<config file>`. The config's `name` picks the class and `params` holds
its hyperparameters. All params models reject unknown keys.

| Config file | `name` | Class |
|---|---|---|
| `random` | `random` | `prltf.agents.random_agent.RandomAgent` |
| `sb3_ppo`, `sb3_sac`, `sb3_td3` | `sb3` | `prltf.agents.sb3.SB3Agent` |
| `torch_sac` | `torch_sac` | `prltf.agents.native.sac.TorchSACAgent` |

## random

Samples actions uniformly from the action space. During `learn` it steps one env with random
actions and logs `rollout/ep_return` and `rollout/ep_length` per episode, which makes it a
baseline and a smoke test for new environments. It takes no params.

Saved files: `params.json`.

## sb3

Runs any Stable-Baselines3 algorithm. Env pipeline: `DummyVecEnv` or `SubprocVecEnv` →
`VecMonitor` → optional `VecNormalize`.

| Param | Type | Default | Description |
|---|---|---|---|
| `algo` | str | *required* | `PPO`, `SAC`, `TD3`, `A2C`, `DQN`, `DDPG`, or an import path like `sb3_contrib:TQC`. |
| `policy` | str | `MlpPolicy` | SB3 policy name (`MlpPolicy`, `CnnPolicy`, `MultiInputPolicy`). |
| `n_envs` | int ≥ 1 | `1` | Number of parallel envs. |
| `vec_env` | str | `dummy` | `dummy` (one process) or `subproc` (one process per env). |
| `normalize` | mapping \| null | `null` | `VecNormalize` settings: `obs` (`true`), `reward` (`true`), `clip_obs` (`10.0`). |
| `action_noise` | mapping \| null | `null` | Exploration noise for TD3/DDPG: `type` (`normal` or `ornstein_uhlenbeck`), `sigma` (`0.1`). |
| `verbose` | int | `0` | `1` also prints SB3's progress table. |
| `log_interval` | int \| null | `null` | SB3's `learn(log_interval=...)`. `null` = SB3's default. |
| `kwargs` | mapping | `{}` | Passed to the algorithm constructor (`learning_rate`, `batch_size`, `policy_kwargs`, ...). |

In `kwargs.policy_kwargs`, the keys `activation_fn`, `optimizer_class` and
`features_extractor_class` may be given as import strings (e.g. `torch.nn.Tanh`).
`VecNormalize` uses `kwargs.gamma` (default `0.99`) for reward normalization.

Saved files: `model.zip`, `params.json`, and `vecnormalize.pkl` when `normalize` is set. A
loaded agent has its normalization statistics frozen, as suits evaluation.

Logged metrics: everything SB3's logger records (`rollout/*`, `train/*`, `time/*`).

## torch_sac

Soft Actor-Critic in plain PyTorch, with twin Q-networks, Polyak-averaged targets and automatic
entropy tuning. It needs a flat `Box` observation space and a 1-D `Box` action space with finite
bounds.

| Param | Type | Default | Description |
|---|---|---|---|
| `n_envs` | int ≥ 1 | `1` | Number of parallel envs. |
| `vectorization` | str | `sync` | `sync` (`SyncVectorEnv`) or `async` (`AsyncVectorEnv`, one process per env). |
| `buffer_size` | int > 0 | `1000000` | Replay buffer capacity in transitions. |
| `batch_size` | int > 0 | `256` | Minibatch size. |
| `learning_starts` | int ≥ 0 | `5000` | Env steps of random actions before learning starts. |
| `lr` | float > 0 | `3e-4` | Learning rate (actor, critics and temperature). |
| `gamma` | float in (0, 1] | `0.99` | Discount factor. |
| `tau` | float in (0, 1] | `0.005` | Target-network Polyak coefficient. |
| `alpha` | float > 0 | `0.2` | Initial (or fixed) entropy temperature. |
| `autotune_alpha` | bool | `true` | Learn the temperature. |
| `target_entropy` | float \| null | `null` | `null` = `-action_dim`. |
| `hidden_sizes` | list[int] | `[256, 256]` | Hidden layers of the actor and both critics. |
| `train_freq` | int ≥ 1 | `1` | Vector-env steps between updates. |
| `gradient_steps` | int ≥ 1 | `1` | Gradient steps per update. |
| `log_every` | int ≥ 1 | `1000` | Env steps between `train/*` logs. |

The shipped `configs/agent/torch_sac.yaml` uses these same values.

Saved files: `model.pt` (network and optimizer state, temperature) and `params.json`. The replay
buffer is not saved.

Logged metrics: `rollout/ep_return`, `rollout/ep_length` and `train/critic_loss`,
`train/actor_loss`, `train/alpha`, `train/entropy`, `train/q_mean`.

## Shipped configs at a glance

| File | Key settings |
|---|---|
| `sb3_ppo` | PPO, 4 envs, obs+reward normalization, lr 3e-4, n_steps 512, batch 64, 10 epochs, net `[64, 64]` tanh |
| `sb3_sac` | SAC, 1 env, lr 3e-4, buffer 1M, learning_starts 5000, batch 256, ent_coef auto, net `[256, 256]` |
| `sb3_td3` | TD3, normal noise σ=0.1, lr 1e-3, buffer 1M, learning_starts 5000, batch 256, net `[400, 300]` |
| `torch_sac` | defaults from the table above |
| `random` | — |
