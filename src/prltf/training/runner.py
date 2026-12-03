"""Run one training job from a validated ``RunConfig``."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

import prltf.agents  # noqa: F401  (registers the built-in agents)
from prltf.agents.base import Agent
from prltf.agents.registry import get_agent_class
from prltf.config import RunConfig
from prltf.envs.factory import EnvFactory
from prltf.tracking import build_tracker
from prltf.training.evaluation import EvalResult
from prltf.training.hooks import EvalListener, TrainingHooks
from prltf.utils import import_modules, resolve_device, seed_everything

log = logging.getLogger(__name__)

# Evaluation episodes use seeds far from the training env seeds.
EVAL_SEED_OFFSET = 10_000


@dataclass(frozen=True)
class TrainResult:
    """Outcome of a training run."""

    run_dir: Path
    final_step: int
    final_eval: EvalResult
    best_step: int
    best_eval: EvalResult
    wall_time_s: float


def default_run_name(cfg: RunConfig) -> str:
    """``<agent>_<env>_s<seed>``, with ``/`` in namespaced env ids replaced by ``-``."""
    return f"{cfg.agent.name}_{cfg.env.id}_s{cfg.seed}".replace("/", "-").replace(":", "-")


def run_training(
    cfg: RunConfig,
    run_dir: Path,
    *,
    eval_listeners: Sequence[EvalListener] = (),
) -> TrainResult:
    """Train ``cfg.agent`` on ``cfg.env`` and save ``best/`` and ``final/`` models in ``run_dir``.

    Run directory layout: ``config.yaml`` (validated config), ``best/``, ``final/``,
    ``media/`` (learning curve, and recordings if enabled) and, if enabled,
    ``checkpoints/step_*/``. Exceptions propagate, and the trackers are then closed with a
    failed status.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    OmegaConf.save(OmegaConf.create(cfg.model_dump(mode="json")), config_path)

    seed_everything(cfg.seed)
    import_modules(cfg.imports)
    device = resolve_device(cfg.device)
    env_factory = EnvFactory(cfg.env, tuple(cfg.imports))

    tracker = build_tracker(
        cfg.tracking,
        run_dir=run_dir,
        run_name=cfg.tracking.run_name or default_run_name(cfg),
        experiment=cfg.tracking.experiment or cfg.env.id,
    )
    agent: Agent | None = None
    eval_env = None
    try:
        tracker.log_params(cfg.model_dump(mode="json"))
        agent = get_agent_class(cfg.agent.name)(
            env_factory, cfg.agent.params, seed=cfg.seed, device=device
        )
        # Recordings render the evaluation episodes, so only then does the eval env need frames.
        eval_env = env_factory.make(render_mode="rgb_array" if cfg.media.every_steps else None)
        hooks = TrainingHooks(
            agent=agent,
            eval_env=eval_env,
            eval_config=cfg.eval,
            eval_seed=cfg.seed + EVAL_SEED_OFFSET,
            checkpoint_every=cfg.checkpoint.every_steps,
            run_dir=run_dir,
            tracker=tracker,
            eval_listeners=eval_listeners,
            media_config=cfg.media,
        )
        log.info(
            "Training %s on %s for %d steps (device=%s)",
            cfg.agent.name,
            cfg.env.id,
            cfg.total_timesteps,
            device,
        )

        start = time.perf_counter()
        agent.learn(cfg.total_timesteps, hooks)
        wall_time_s = time.perf_counter() - start
        agent.save(run_dir / "final")
        final_eval = hooks.final_evaluation()
        hooks.final_recording()
        hooks.log_learning_curve()
        assert hooks.best is not None  # final_evaluation always sets it
        best_step, best_eval = hooks.best

        tracker.log_metrics({"time/wall_time_s": wall_time_s}, hooks.last_step)
        tracker.log_artifact(config_path)
        if cfg.tracking.log_model:
            tracker.log_artifact(run_dir / "final")
            tracker.log_artifact(run_dir / "best")
    except BaseException:
        tracker.close(failed=True)
        raise
    else:
        tracker.close()
    finally:
        if eval_env is not None:
            eval_env.close()
        if agent is not None:
            agent.close()

    log.info(
        "Done in %.1fs: final mean return %.2f, best %.2f (step %d). Run dir: %s",
        wall_time_s,
        final_eval.mean_return,
        best_eval.mean_return,
        best_step,
        run_dir,
    )
    return TrainResult(
        run_dir=run_dir,
        final_step=hooks.last_step,
        final_eval=final_eval,
        best_step=best_step,
        best_eval=best_eval,
        wall_time_s=wall_time_s,
    )
