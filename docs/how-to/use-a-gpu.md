# How to train on a GPU

The project installs **CPU-only PyTorch** by default (smaller download, works everywhere). To use
an NVIDIA GPU, switch the PyTorch index and reinstall.

## 1. Point PyTorch at a CUDA index

In `pyproject.toml`, change the index URL to the CUDA version your driver supports:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"     # the name can stay; only the URL matters
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

## 2. Reinstall

```bash
uv lock --upgrade-package torch
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should print a `+cu128` version and `True`.

## 3. Train

Nothing else changes. `device: auto` (the default) picks `cuda` when it's available:

```bash
uv run prltf-train agent=torch_sac env=humanoid
uv run prltf-train agent=torch_sac env=humanoid device=cuda:1    # a specific GPU
uv run prltf-train agent=sb3_ppo env=hopper device=cpu           # force the CPU
```

## When the GPU doesn't help

Small MLP policies, such as SB3's PPO with `[64, 64]` networks, often train *faster* on the CPU.
The bottleneck is stepping the simulator, not the network. GPUs pay off with large networks,
large batches, image observations, or many gradient steps per env step. Raising
`agent.params.n_envs` (with `vec_env=subproc` or `vectorization=async`) is usually the cheaper
speed-up.

The Docker image is CPU-only. A GPU image needs a CUDA base image and
`docker run --gpus all`, which isn't set up in this project.
