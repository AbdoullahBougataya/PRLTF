# The configuration system

Configuration in PRLTF happens in two stages: **Hydra composes** the YAML files, then
**Pydantic validates** the result. This page explains why both are used and how they fit together.

## Stage 1: composition with Hydra

Experiments are combinations: this agent, on that env, with these tweaks. Hydra models that
directly. A config **group** is a folder of interchangeable files (`configs/agent/`,
`configs/env/`), and the command line picks one file per group and overrides individual values:

```bash
prltf-train agent=sb3_sac env=hopper seed=3 agent.params.kwargs.learning_rate=1e-4
```

Hydra also provides multirun sweeps (`-m`), timestamped run directories, and a saved copy of the
exact config and overrides (`.hydra/`) for every run. Writing these ourselves would mean
re-implementing a small Hydra.

Hydra configs are *structured*: you can override a key that exists, but adding a new one requires
an explicit `+` (`+env.kwargs.forward_reward_weight=2.0`). This catches a common typo class at
the command line.

## Stage 2: validation with Pydantic

Hydra checks structure, not meaning: it happily accepts `total_timesteps=-5` or
`eval.n_episods=10` in a YAML file. So the composed config is converted to a plain dict and
validated by Pydantic models (`prltf.config.RunConfig` and friends) at the boundary, before
anything runs. Every model uses `extra="forbid"`, so an unknown key is an error, not silently
ignored.

The split gives a clear rule: **YAML is input; `RunConfig` is the truth.** Everything after the
CLI entry point works with typed, validated objects, and `run_training` can be called from Python
(tests, tuning, notebooks) with a `RunConfig` built any way you like.

## Why agent `params` are free-form, then validated again

Every algorithm has different hyperparameters, so `RunConfig` can't know them all. It types
`agent.params` as a plain mapping. Each agent then validates its own params with its own
Pydantic model (`SB3Params`, `SACParams`, ...), again with `extra="forbid"`.

This keeps the framework generic and the validation strict: adding an agent never requires
touching `config.py`, and a misspelled agent parameter still fails at startup.

For SB3, `params.kwargs` is passed straight to the algorithm's constructor, so SB3 itself
validates it (an unknown keyword raises a `TypeError` immediately).

## The saved `config.yaml`

Each run directory gets `config.yaml`: the *validated* config, with defaults filled in.
`prltf-eval` rebuilds the env and agent from this file alone, so evaluation can't drift from
training even if `configs/` has changed since. (Hydra's own `.hydra/config.yaml` is the raw
composed config, kept for reference.)

## Search spaces as dotted paths

A tuning search space is written in the same vocabulary as command-line overrides:
`agent.params.kwargs.learning_rate`. Each trial deep-copies the base config, writes the sampled
values at those paths, and validates the result like any other run. That means:

- anything in the config can be tuned, including env kwargs and eval settings, with no
  per-agent code;
- an invalid sample (a misspelled path into agent params, a value out of range) fails loudly
  instead of training with defaults.

Search spaces live in their own config group, so `prltf-tune agent=X` picks
`search_space/X.yaml` automatically through Hydra's defaults-list interpolation
(`search_space: ${agent}`).
