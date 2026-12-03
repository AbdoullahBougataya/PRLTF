# How to run in Docker or a devcontainer

The `Dockerfile` builds a CPU image with all dependencies and headless MuJoCo rendering (OSMesa).

## Build and test the image

```bash
docker build -t prltf .
docker run --rm prltf pytest -q
```

Podman works the same way (`podman build -t prltf .`, `podman run --rm prltf pytest -q`). If
`docker` says it can't connect to the daemon, start Docker Desktop or the `docker` service first.

## Train in a container

Mount `runs/` so the results end up on your machine:

```bash
docker run --rm -v "$PWD/runs:/app/runs" prltf \
    prltf-train agent=sb3_sac env=hopper total_timesteps=1000000
```

To log to W&B from the container, pass your key in:

```bash
docker run --rm -e WANDB_API_KEY -v "$PWD/runs:/app/runs" prltf \
    prltf-train agent=sb3_sac env=hopper tracking.wandb.enabled=true
```

With Docker (not rootless Podman), files written to `runs/` are owned by root on your machine.
Fix that afterwards with `sudo chown -R "$USER" runs`.

## Rebuild after changes

Dependencies are installed in their own layer, so changes under `src/` or `configs/` rebuild in
seconds. After changing dependencies (`uv add ...`), commit the updated `uv.lock`; the image
installs exactly what it pins.

## Develop inside the container (VS Code / Codespaces)

Open the project and choose **Reopen in Container**. The devcontainer:

- builds the same image and mounts the project at `/app` (edits apply immediately);
- uses the venv at `/opt/venv`;
- forwards port 5000: run `mlflow ui --host 0.0.0.0` inside, then open <http://localhost:5000>;
- passes `WANDB_API_KEY` through from your host environment.

## Rendering

The image sets `MUJOCO_GL=osmesa`, which renders on the CPU without a display, so recordings
work in the container (`media.every_steps`, `prltf-eval record=true`, `prltf-view record=true`;
see [See environments and record episodes](see-and-record.md)). The MuJoCo viewer
(`prltf-eval render=true`, `prltf-view` without `record=true`) needs a real display and won't
work in a plain container. On a host with NVIDIA drivers and the container toolkit,
`MUJOCO_GL=egl` renders on the GPU.
