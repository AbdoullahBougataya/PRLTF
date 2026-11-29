# Reproducible CPU image for PRLTF, with headless MuJoCo rendering support.
#   docker build -t prltf .
#   docker run --rm -v "$PWD/runs:/app/runs" prltf prltf-train agent=sb3_sac env=hopper
#   docker run --rm prltf pytest -q
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# OpenGL / EGL / OSMesa / GLFW: MuJoCo rendering (offscreen in containers, a viewer with a display).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libegl1 libosmesa6 libglfw3 git \
    && rm -rf /var/lib/apt/lists/*

# The venv lives outside /app so that bind-mounting the project (devcontainer) doesn't hide it.
# MUJOCO_GL=osmesa renders on the CPU; on a GPU host with NVIDIA drivers use MUJOCO_GL=egl.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# Dependencies first: this layer is reused as long as pyproject.toml / uv.lock don't change.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen

CMD ["prltf-train", "--help"]
