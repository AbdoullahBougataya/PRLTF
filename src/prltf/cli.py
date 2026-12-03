"""Command-line entry points, all Hydra apps reading ``configs/``.

- ``prltf-train``: train one agent on one env, e.g. ``prltf-train agent=torch_sac env=hopper``.
  Sweep with ``-m``: ``prltf-train -m seed=0,1,2 env=hopper,walker2d``.
- ``prltf-eval``: reload a run and evaluate a saved model, e.g. ``prltf-eval run_dir=runs/...``.
  Add ``render=true`` to watch it, ``record=true`` to save a video, snapshots and plots.
- ``prltf-tune``: Optuna hyperparameter search, e.g. ``prltf-tune agent=sb3_sac env=hopper``.
- ``prltf-view``: look at an env with random actions, e.g. ``prltf-view env=hopper``.

The configs are located relative to this file, so the package must be installed in editable
mode, as ``uv sync`` does. Add your own config directories with
``hydra.searchpath=[file:///abs/path/to/configs]``.

Heavy imports (torch, SB3, MLflow...) happen inside the commands, so Hydra-only invocations such
as ``prltf-train --cfg job`` (print the composed config) return instantly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

# Absolute on purpose: from a console script Hydra would resolve a relative path as a package.
CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")

log = logging.getLogger("prltf")


def _to_dict(cfg: DictConfig) -> dict[str, Any]:
    container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(container, dict)
    return container


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="train")
def train(cfg: DictConfig) -> float:
    """Train one agent on one env. Returns the final mean eval return (for Hydra sweepers)."""
    from prltf.config import RunConfig
    from prltf.training.runner import run_training

    run_cfg = RunConfig.model_validate(_to_dict(cfg))
    hydra_cfg = HydraConfig.get()
    if run_cfg.tracking.run_name is None:
        choices = hydra_cfg.runtime.choices
        run_name = f"{choices['agent']}_{choices['env']}_s{run_cfg.seed}"
        run_cfg = run_cfg.model_copy(
            update={"tracking": run_cfg.tracking.model_copy(update={"run_name": run_name})}
        )
    result = run_training(run_cfg, Path(hydra_cfg.runtime.output_dir))
    return result.final_eval.mean_return


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="eval")
def evaluate(cfg: DictConfig) -> float:
    """Evaluate a saved model of a finished run (``best``, ``final`` or ``checkpoints/step_*``)."""
    import prltf.agents  # noqa: F401  (registers the built-in agents)
    from prltf.agents.registry import get_agent_class
    from prltf.config import EvalJobConfig, RunConfig
    from prltf.envs.factory import EnvFactory
    from prltf.media import MediaWriter
    from prltf.training.evaluation import evaluate as evaluate_agent
    from prltf.training.runner import EVAL_SEED_OFFSET
    from prltf.utils import import_modules, resolve_device

    job = EvalJobConfig.model_validate(_to_dict(cfg))
    run_config_path = job.run_dir / "config.yaml"
    if not run_config_path.is_file():
        raise FileNotFoundError(
            f"{run_config_path} not found: is {job.run_dir} a training run dir?"
        )
    run_cfg = RunConfig.model_validate(_to_dict(OmegaConf.load(run_config_path)))
    model_dir = job.run_dir / job.checkpoint
    if not model_dir.is_dir():
        raise FileNotFoundError(f"No saved model at {model_dir}")

    import_modules(run_cfg.imports)
    env_factory = EnvFactory(run_cfg.env, tuple(run_cfg.imports))
    seed = job.seed if job.seed is not None else run_cfg.seed + EVAL_SEED_OFFSET
    agent = get_agent_class(run_cfg.agent.name).load(
        model_dir, env_factory, seed=seed, device=resolve_device(job.device or run_cfg.device)
    )
    env = env_factory.make(render_mode="human" if job.render else None)
    # Recording uses its own off-screen env: a viewer window ("human" mode) returns no frames.
    record_env = env_factory.make(render_mode="rgb_array") if job.record else None
    try:
        result = evaluate_agent(
            agent, env, job.n_episodes, seed=seed, deterministic=job.deterministic
        )
        if record_env is not None:
            out_dir = Path(HydraConfig.get().runtime.output_dir)
            recording = MediaWriter(out_dir).episode(
                "media",
                lambda obs: agent.predict(obs, job.deterministic),
                record_env,
                seed=seed,
                config=job.media,
            )
            log.info(
                "Recorded episode: return %.2f over %d steps, saved to %s",
                recording.episode_return,
                recording.length,
                out_dir / "media",
            )
    finally:
        env.close()
        if record_env is not None:
            record_env.close()
        agent.close()

    log.info(
        "%s | %d episodes | mean return %.2f ± %.2f | mean length %.1f",
        model_dir,
        job.n_episodes,
        result.mean_return,
        result.std_return,
        result.mean_length,
    )
    return result.mean_return


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="tune")
def tune(cfg: DictConfig) -> float:
    """Run an Optuna study over the selected ``search_space``. Returns the best value."""
    import optuna

    from prltf.config import SearchSpace, TuneSettings
    from prltf.tuning import run_study

    raw = _to_dict(cfg)
    settings = TuneSettings.model_validate(raw.pop("tune"))
    space = SearchSpace.model_validate({"params": raw.pop("search_space")})
    hydra_cfg = HydraConfig.get()
    choices = hydra_cfg.runtime.choices
    study_name = settings.study_name or f"{choices['agent']}_{choices['env']}"

    study = run_study(
        raw, space, settings, study_name=study_name, out_dir=Path(hydra_cfg.runtime.output_dir)
    )
    if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        raise RuntimeError(f"Study {study_name!r} has no completed trials (all pruned or failed)")
    log.info("Study %s: best value %.2f with %s", study_name, study.best_value, study.best_params)
    return study.best_value


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="view")
def view(cfg: DictConfig) -> None:
    """Run an env with random actions in the viewer, or record one episode with ``record=true``."""
    from prltf.config import ViewConfig
    from prltf.envs.factory import EnvFactory
    from prltf.media import MediaWriter
    from prltf.utils import import_modules

    job = ViewConfig.model_validate(_to_dict(cfg))
    import_modules(job.imports)
    env = EnvFactory(job.env, tuple(job.imports)).make(
        render_mode="rgb_array" if job.record else "human"
    )
    env.action_space.seed(job.seed)
    try:
        if job.record:
            out_dir = Path(HydraConfig.get().runtime.output_dir)
            recording = MediaWriter(out_dir).episode(
                "media", lambda obs: env.action_space.sample(), env, seed=job.seed, config=job.media
            )
            log.info(
                "Recorded episode: return %.2f over %d steps, saved to %s",
                recording.episode_return,
                recording.length,
                out_dir / "media",
            )
            return
        for episode in range(job.n_episodes):
            env.reset(seed=job.seed + episode)
            episode_return, episode_length, done = 0.0, 0, False
            while not done:  # MuJoCo envs draw the viewer window on every step in "human" mode
                _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                episode_return += float(reward)
                episode_length += 1
                done = terminated or truncated
            log.info(
                "Episode %d: return %.2f over %d steps", episode, episode_return, episode_length
            )
    finally:
        env.close()
