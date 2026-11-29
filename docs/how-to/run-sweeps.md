# How to run sweeps over seeds, agents and environments

Use Hydra's multirun mode (`-m`). It runs every combination of the comma-separated values, one
job after another.

## Sweep seeds

```bash
uv run prltf-train -m agent=sb3_sac env=hopper seed=0,1,2,3,4
uv run prltf-train -m agent=sb3_sac env=hopper 'seed=range(5)'      # same thing
```

## Compare agents across environments

```bash
uv run prltf-train -m agent=sb3_ppo,sb3_sac,torch_sac env=hopper,walker2d seed=0,1,2
```

This launches 3 × 2 × 3 = 18 jobs. Fixed overrides such as `total_timesteps=200000` apply to all of them.

## Select config groups by pattern

```bash
uv run prltf-train -m 'agent=glob(sb3_*)' env=hopper                     # all SB3 agents
uv run prltf-train -m agent=random 'env=glob(*,exclude=[ant,humanoid])'  # all envs but two
```

`glob(include, exclude)` takes one or two patterns (or lists of them). The second argument
**excludes**: `glob(a*,b*)` means "`a*` but not `b*`", not "`a*` or `b*`".

## Find the results

Each multirun gets one folder, with one sub-folder per job:

```
runs/multirun/2026-11-29_15-46-58/
├── multirun.yaml
├── 0_sb3_ppo_hopper_s0/
├── 1_sb3_ppo_hopper_s1/
└── ...
```

Each job folder is a normal run directory (see [Run outputs](../reference/run-outputs.md)). To
compare jobs side by side, enable tracking for the whole sweep, e.g. add
`tracking.mlflow.enabled=true` (see [Track experiments](track-experiments.md)).

## Tips

- Quote any argument containing `(`, `[` or `*` so your shell doesn't interpret it.
- Check what a sweep will run before launching it by doing a tiny version first, e.g.
  `total_timesteps=1000 eval.every_steps=0`.
- Jobs run sequentially. For parallelism inside a job, raise `agent.params.n_envs` (see
  [Run in Docker](run-in-docker.md) for running on other machines).
