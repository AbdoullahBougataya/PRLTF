"""Pydantic schemas for validated experiment configuration.

Hydra composes the YAML files under ``configs/`` into a raw config. The models here validate that
raw config at the boundary, so typos and bad values fail at startup instead of halfway through a
long training run. Every model forbids unknown keys.

Agent hyperparameters (``AgentConfig.params``) are deliberately free-form here: each agent class
validates its own params with its own Pydantic model, because every algorithm has different knobs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    """Base model that rejects unknown keys."""

    model_config = ConfigDict(extra="forbid")


class WrapperSpec(_Strict):
    """A Gymnasium wrapper applied on top of the env, e.g. ``gymnasium.wrappers.ClipAction``."""

    target: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class EnvConfig(_Strict):
    """How to build one environment instance via ``gymnasium.make``."""

    id: str
    kwargs: dict[str, Any] = Field(default_factory=dict)
    max_episode_steps: int | None = Field(default=None, gt=0)
    wrappers: list[WrapperSpec] = Field(default_factory=list)


class AgentConfig(_Strict):
    """Which agent to build and its (agent-validated) hyperparameters.

    ``name`` is a registered agent name (see ``prltf.agents.available_agents()``) or an import
    path ``"package.module:AgentClass"`` for agents living outside this package.
    """

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class EvalConfig(_Strict):
    """Periodic evaluation during training. ``every_steps=0`` evaluates only at the end."""

    every_steps: int = Field(default=10_000, ge=0)
    n_episodes: int = Field(default=5, ge=1)
    deterministic: bool = True


class CheckpointConfig(_Strict):
    """Periodic checkpointing. ``every_steps=0`` saves only the ``best`` and ``final`` models."""

    every_steps: int = Field(default=0, ge=0)


class RecordConfig(_Strict):
    """What recording one rendered episode produces.

    Frame size and camera are env options: MuJoCo envs take ``width``, ``height`` and
    ``camera_name`` (or ``camera_id``) under ``env.kwargs``.
    """

    video: bool = True
    snapshots: int = Field(default=5, ge=0)  # evenly spaced frames in one strip; 0 = none
    trajectory: bool = True  # plot of rewards, actions and observations over the episode
    fps: int | None = Field(default=None, gt=0)  # None = the env's render_fps


class MediaConfig(RecordConfig):
    """Recording during training. ``every_steps=0`` turns it off.

    Otherwise one deterministic episode on the evaluation env is rendered and recorded every
    ``every_steps`` steps and once more at the end of training.
    """

    every_steps: int = Field(default=0, ge=0)


class MLflowConfig(_Strict):
    """MLflow tracking. ``tracking_uri=None`` uses MLflow's default (``sqlite:///mlflow.db``)."""

    enabled: bool = False
    tracking_uri: str | None = None


class WandbConfig(_Strict):
    """Weights & Biases tracking."""

    enabled: bool = False
    project: str = "prltf"
    entity: str | None = None
    mode: Literal["online", "offline", "disabled"] = "online"
    tags: list[str] = Field(default_factory=list)


class TrackingConfig(_Strict):
    """Experiment tracking backends. The console logger is always on."""

    experiment: str | None = None
    run_name: str | None = None
    log_model: bool = True
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class RunConfig(_Strict):
    """Everything needed to run one training job."""

    seed: int = 0
    total_timesteps: int = Field(gt=0)
    device: str = "auto"
    imports: list[str] = Field(default_factory=list)
    agent: AgentConfig
    env: EnvConfig
    eval: EvalConfig = Field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)


class EvalJobConfig(_Strict):
    """Config for ``prltf-eval``: reload a finished run and evaluate one of its saved models."""

    run_dir: Path
    checkpoint: str = "best"
    n_episodes: int = Field(default=10, ge=1)
    deterministic: bool = True
    render: bool = False
    record: bool = False
    media: RecordConfig = Field(default_factory=RecordConfig)
    seed: int | None = None
    device: str | None = None


class ViewConfig(_Strict):
    """Config for ``prltf-view``: run an env with random actions, in a viewer or recorded."""

    env: EnvConfig
    imports: list[str] = Field(default_factory=list)
    seed: int = 0
    n_episodes: int = Field(default=1, ge=1)
    record: bool = False
    media: RecordConfig = Field(default_factory=RecordConfig)


# --- Hyperparameter tuning -------------------------------------------------------------------


class FloatParam(_Strict):
    """A float hyperparameter sampled with ``trial.suggest_float``."""

    type: Literal["float"]
    low: float
    high: float
    log: bool = False
    step: float | None = None


class IntParam(_Strict):
    """An integer hyperparameter sampled with ``trial.suggest_int``."""

    type: Literal["int"]
    low: int
    high: int
    log: bool = False
    step: int = 1


class CategoricalParam(_Strict):
    """A categorical hyperparameter sampled with ``trial.suggest_categorical``."""

    type: Literal["categorical"]
    choices: list[Any] = Field(min_length=1)


ParamSpec = Annotated[FloatParam | IntParam | CategoricalParam, Field(discriminator="type")]


class SamplerConfig(_Strict):
    """Optuna sampler selection."""

    type: Literal["tpe", "random"] = "tpe"
    seed: int | None = None


class PrunerConfig(_Strict):
    """Optuna pruner selection. Pruning decisions use the periodic eval returns."""

    type: Literal["median", "none"] = "median"
    n_startup_trials: int = Field(default=5, ge=0)
    n_warmup_steps: int = Field(default=0, ge=0)


class TuneSettings(_Strict):
    """Optuna study settings for ``prltf-tune``."""

    study_name: str | None = None
    storage: str | None = "sqlite:///runs/optuna.db"
    n_trials: int = Field(default=20, ge=1)
    timeout_s: float | None = Field(default=None, gt=0)
    direction: Literal["maximize", "minimize"] = "maximize"
    sampler: SamplerConfig = Field(default_factory=SamplerConfig)
    pruner: PrunerConfig = Field(default_factory=PrunerConfig)


class SearchSpace(_Strict):
    """Maps dotted config paths (e.g. ``agent.params.kwargs.learning_rate``) to sampling specs."""

    params: dict[str, ParamSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _paths_are_dotted(self) -> SearchSpace:
        for path in self.params:
            if not path or path.startswith(".") or path.endswith(".") or ".." in path:
                raise ValueError(f"Invalid search-space path {path!r}")
        return self
