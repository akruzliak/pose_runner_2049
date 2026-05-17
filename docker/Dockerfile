# syntax=docker/dockerfile:1.4

# ── Stage 1: base ─────────────────────────────────────────────────────────────
# OS packages + Python 3.10 only.
# Build with --target base for a quick interactive shell (make build-base / make shell-base).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TORCH_HOME=/workspace/.cache/torch \
    MPLCONFIGDIR=/workspace/.cache/matplotlib

    RUN apt-get update && apt-get install -y --no-install-recommends \
        vim git curl wget ca-certificates ffmpeg \
        libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
        nano htop tmux unzip zip \
        && rm -rf /var/lib/apt/lists/*

# mmcv pre-built wheels only exist for Python 3.10, not 3.11
RUN conda install -y python=3.10 && conda clean -afy

WORKDIR /workspace

# ── Stage 2: torch-install ────────────────────────────────────────────────────
# Reinstall torch for the Python 3.10 env (base image ships 3.11 torch).
# Kept as its own stage so changing dev deps never re-downloads ~3 GB.
FROM base AS torch-install

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip wheel && \
    pip install \
        --index-url https://download.pytorch.org/whl/cu121 \
        torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121

# ── Stage 3: mmlab ────────────────────────────────────────────────────────────
# OpenMMLab stack installed in strict dependency order so the resolver never
# pulls an incompatible mmcv version from PyPI.
#
# --only-binary=mmcv: if the pre-built wheel isn't found, fail immediately
# instead of silently falling back to a source build. Source builds fail here
# because pip's build isolation environment is missing pkg_resources.
FROM torch-install AS mmlab

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install mmengine==0.10.5

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
        --only-binary=mmcv \
        --find-links https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html \
        mmcv==2.1.0

# chumpy (mmpose dep) uses numpy.bool removed in numpy 2.x; pin first
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "numpy<2"

# chumpy's setup.py does `import pip` (pre-pip-21 anti-pattern); --no-build-isolation
# lets it use the env's pip instead of the isolated build env where pip isn't importable
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-build-isolation chumpy

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install mmdet==3.2.0 mmpose==1.3.2

# ── Stage 4: dev ──────────────────────────────────────────────────────────────
# Final image. requirements.txt is last so adding/changing dev deps only
# invalidates this one fast layer, not the slow torch/mmlab layers above.
FROM mmlab AS dev

COPY docker/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
