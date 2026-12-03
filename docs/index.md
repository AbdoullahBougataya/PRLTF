# PRLTF documentation

PRLTF is a boilerplate framework for reinforcement-learning experiments. You pick an agent and an
environment on the command line, then train, sweep, tune and track the runs. New algorithms plug
in behind one small interface.

These docs follow the [Diátaxis](https://diataxis.fr/) structure. Each section answers a
different kind of question:

| | **Tutorials** — *learning* | **How-to guides** — *doing* |
|---|---|---|
| | Step-by-step lessons for newcomers. | Recipes for a specific task. |
| | **Explanation** — *understanding* | **Reference** — *looking up* |
| | Why it is designed the way it is. | Exact commands, keys, defaults and APIs. |

## Tutorials

Start here if you're new to the project.

1. [Your first experiment](tutorials/01-first-experiment.md): train an agent, beat a baseline,
   and look at the results.
2. [Write your own agent](tutorials/02-write-your-own-agent.md): build a small learning
   algorithm and plug it into the framework.

## How-to guides

- [Run sweeps over seeds, agents and environments](how-to/run-sweeps.md)
- [Tune hyperparameters with Optuna](how-to/tune-hyperparameters.md)
- [Track experiments with MLflow or Weights & Biases](how-to/track-experiments.md)
- [Evaluate and watch a trained agent](how-to/evaluate-a-run.md)
- [See environments and record episodes](how-to/see-and-record.md): viewer, videos, snapshots,
  plots
- [Add an environment](how-to/add-an-environment.md)
- [Add an algorithm](how-to/add-an-algorithm.md)
- [Run in Docker or a devcontainer](how-to/run-in-docker.md)
- [Train on a GPU](how-to/use-a-gpu.md)

## Reference

- [Command-line interface](reference/cli.md): `prltf-train`, `prltf-eval`, `prltf-tune`,
  `prltf-view`
- [Configuration](reference/configuration.md): every config key and its default
- [Built-in agents](reference/agents.md): `random`, `sb3`, `torch_sac` and their parameters
- [Environments](reference/environments.md): shipped env configs and the PointReach env
- [Run outputs](reference/run-outputs.md): run directories, saved files and logged metrics
- [Python API](reference/python-api.md): `Agent`, `TrainingHooks`, `EnvFactory`, `prltf.media`
  and friends

## Explanation

- [Architecture](explanation/architecture.md): why agents own their training loop
- [The configuration system](explanation/configuration-system.md): Hydra composition plus
  Pydantic validation
- [Training, evaluation and reproducibility](explanation/training-and-evaluation.md): how steps,
  evaluation, best models, seeds and vector-env resets work
