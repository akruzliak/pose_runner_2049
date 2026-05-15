# Docker Preparation Document for a GPU-Accelerated Running-Analysis Workspace

## Goal

Set up a reusable Docker-based development environment for pose-estimation and treadmill-running analysis.

The container should give you:
- NVIDIA GPU access
- CUDA-enabled PyTorch
- Python 3
- a fully mounted workspace
- basic developer tools (`vim`, `git`, `ffmpeg`, `wget`, `curl`, etc.)
- a clean place to install and run MMPose / RTMPose
- a structure that can later be extended with VideoPose3D, smoothing, gait-cycle detection, and visualization tooling

This document is written as a **preparation spec** you can hand to Codex.

---

## 1. Scope

The purpose of this setup is **not** to ship a production image yet.

It is a **developer workstation container** for:
- running pose estimation experiments
- iterating on Python scripts
- mounting local code and data directly into the container
- testing GPU access and package compatibility early
- avoiding local Conda setup on the host

The first milestone is:
- run a container
- confirm CUDA + PyTorch GPU availability
- install and import MMPose
- run inference on a mounted treadmill video

---

## 2. Host-side prerequisites

The host machine must provide:
- Docker Engine
- Docker Compose v2 (`docker compose`, not old `docker-compose`)
- NVIDIA GPU drivers installed on the host
- NVIDIA Container Toolkit installed and configured

Docker Compose supports GPU device reservations for services, provided the Docker host is configured for NVIDIA GPU containers. NVIDIA’s Container Toolkit install guide lists the GPU driver as a prerequisite and documents the runtime setup. citeturn744289search2turn744289search5

### Expected host checks

Before touching the app image, the host should pass these checks:

```bash
nvidia-smi
docker --version
docker compose version
```

Optional sanity check with a CUDA container:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-runtime-ubuntu22.04 nvidia-smi
```

If that fails, the app container is not the first problem.

---

## 3. Base image strategy

Use a **CUDA-enabled PyTorch base image** instead of manually building CUDA + PyTorch from scratch.

Recommended starting point:
- `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel`

Rationale:
- CUDA-enabled PyTorch is already included
- `devel` image gives you a more flexible environment than a minimal runtime image
- better suited for package compilation if something in the OpenMMLab stack needs it

PyTorch publishes official Docker images, and the CUDA 12.1 devel tags are available on Docker Hub. citeturn744289search4turn744289search7

### Why not build from plain Ubuntu?

Because that wastes time on:
- CUDA install details
- PyTorch wheel compatibility
- system package drift
- avoidable breakage

Start from a base image that already solves the hard part.

---

## 4. Recommended directory layout

Inside your local project repo, use something like this:

```text
project_root/
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── entrypoint.sh
│   └── requirements.txt
├── data/
│   ├── raw_videos/
│   ├── processed/
│   └── outputs/
├── src/
│   ├── pose/
│   ├── kinematics/
│   ├── gait/
│   ├── com/
│   ├── visualization/
│   └── scripts/
├── notebooks/
├── models/
├── logs/
└── README.md
```

### Mounting strategy

Mount the repo into the container, for example at:

```text
/workspace
```

Then all source code, videos, and outputs stay on the host filesystem.

That keeps iteration fast and avoids rebuilding the image every time you edit Python files.

---

## 5. What should be preinstalled in the image

### System packages

Install these in the image:
- `vim`
- `git`
- `curl`
- `wget`
- `ca-certificates`
- `ffmpeg`
- `libglib2.0-0`
- `libsm6`
- `libxext6`
- `libxrender1`
- `libgomp1`
- `nano`
- `htop`
- `tmux`
- `unzip`
- `zip`

Reasoning:
- `ffmpeg` for video processing
- OpenCV / plotting stacks often want the X and GLib-related libs
- `vim`, `tmux`, `htop`, `git` are basic dev quality-of-life tools

### Python packages to have early

At minimum:
- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `opencv-python`
- `ipython`
- `jupyterlab`
- `tqdm`
- `rich`
- `pyyaml`

For the pose stack:
- `openmim`
- `mmengine`
- `mmcv>=2.0.1`
- `mmpose>=1.1.0`
- `mmdet>=3.1.0`

MMPose’s official docs require Python 3.7+, CUDA 9.2+, and PyTorch 1.8+, and its compatibility guidance states that **mmdet 3.x ↔ mmpose 1.x ↔ mmcv 2.x**. citeturn744289search0turn744289search3

### Important compatibility note

Do **not** mix old and new OpenMMLab package lines.

Use:
- `mmpose 1.x`
- `mmdet 3.x`
- `mmcv 2.x`

Do **not** accidentally install:
- `mmpose 0.x`
- `mmdet 2.x`
- `mmcv 1.x`
- old `mmcv-full` line intended for legacy environments

That mismatch is one of the easiest ways to waste hours.

---

## 6. Container behavior requirements

The container should:
- start in `/workspace`
- see the mounted project files immediately
- run as a development shell by default
- preserve pip caches where practical
- expose GPU access automatically

Good default command:

```bash
bash
```

or an entrypoint that just prepares environment variables and drops into a shell.

### Environment variables worth setting

Likely useful:

```bash
PYTHONUNBUFFERED=1
PIP_NO_CACHE_DIR=0
FORCE_CUDA=1
TORCH_HOME=/workspace/.cache/torch
MPLCONFIGDIR=/workspace/.cache/matplotlib
```

NVIDIA also documents runtime environment variables such as `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES` for controlling GPU exposure and capabilities in containers. citeturn744289search8

A common safe default is:

```bash
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

---

## 7. Compose requirements

Use Docker Compose v2 and configure explicit GPU access.

Docker documents GPU reservations in Compose under `deploy.resources.reservations.devices` with `driver: nvidia` and `capabilities: [gpu]`. citeturn744289search2

### Compose expectations

The service should include:
- build from `docker/Dockerfile`
- mount project root to `/workspace`
- set working directory to `/workspace`
- reserve one GPU or all GPUs depending on need
- optionally run in host networking only if needed later
- allocate an interactive TTY

For development use:
- `stdin_open: true`
- `tty: true`

---

## 8. Suggested Dockerfile spec

Below is the target behavior Codex should implement.

```dockerfile
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=0 \
    TORCH_HOME=/workspace/.cache/torch \
    MPLCONFIGDIR=/workspace/.cache/matplotlib \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    vim git curl wget ca-certificates ffmpeg \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
    nano htop tmux unzip zip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r /tmp/requirements.txt

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
```

### Example `requirements.txt`

```text
numpy
scipy
pandas
matplotlib
opencv-python
ipython
jupyterlab
tqdm
rich
pyyaml
openmim
```

Then install the OpenMMLab packages either:
- directly in the Dockerfile after `openmim`, or
- in `entrypoint.sh`, or
- manually after entering the container

For repeatability, Dockerfile installation is better.

Example:

```dockerfile
RUN pip install -U openmim && \
    mim install mmengine && \
    mim install "mmcv>=2.0.1" && \
    mim install "mmdet>=3.1.0" && \
    mim install "mmpose>=1.1.0"
```

---

## 9. Suggested docker-compose.yml spec

```yaml
services:
  runpose-dev:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    image: runpose-dev:latest
    container_name: runpose-dev
    working_dir: /workspace
    stdin_open: true
    tty: true
    environment:
      NVIDIA_VISIBLE_DEVICES: all
      NVIDIA_DRIVER_CAPABILITIES: compute,utility
      PYTHONUNBUFFERED: "1"
      TORCH_HOME: /workspace/.cache/torch
      MPLCONFIGDIR: /workspace/.cache/matplotlib
    volumes:
      - ../:/workspace
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    command: bash
```

### Note on Compose GPU config

If the host/runtime setup is wrong, this Compose file will not save you.
The host GPU plumbing must already work.

---

## 10. Suggested entrypoint behavior

`entrypoint.sh` should be minimal.

Example behavior:
- create cache folders if missing
- print Python and Torch versions
- print CUDA availability
- then exec the requested command

Example:

```bash
#!/usr/bin/env bash
set -e

mkdir -p /workspace/.cache/torch
mkdir -p /workspace/.cache/matplotlib

python - <<'PY'
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device count:', torch.cuda.device_count())
    print('CUDA device 0:', torch.cuda.get_device_name(0))
PY

exec "$@"
```

This gives instant feedback every time the container starts.

---

## 11. First-run validation checklist

After the image builds, verify these in order.

### A. Container starts

```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm runpose-dev
```

### B. GPU visible from PyTorch

Inside container:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

### C. MMPose imports

```bash
python -c "from mmpose.apis import MMPoseInferencer; print('ok')"
```

### D. Basic video libs work

```bash
python -c "import cv2; print(cv2.__version__)"
ffmpeg -version
```

### E. Workspace mount works

```bash
pwd
ls -la
```

---

## 12. First MMPose smoke test inside container

Once the environment is up, run a minimal test script like this:

```python
from mmpose.apis import MMPoseInferencer

inferencer = MMPoseInferencer('human')
result = inferencer('data/raw_videos/run.mp4', show=False)
first = next(result)
print(first.keys())
```

MMPose’s official inference guide uses `MMPoseInferencer` and the built-in `'human'` alias for quick inference. citeturn744289search6

If that fails, fix the environment before adding any biomechanics logic.

---

## 13. Design decisions for this project

### Decision 1: development image first, optimization later
Do not optimize image size yet.
A slightly fat image is fine if it boots reliably and saves setup time.

### Decision 2: mounted workspace over COPY-based source image
For active development, source code should be mounted, not baked into the image on every change.

### Decision 3: use container for environment consistency, not for magic
Docker will standardize Python + CUDA + package versions.
It will not fix:
- broken host GPU drivers
- bad package compatibility choices
- poor project structure

### Decision 4: start with single-container setup
Do not split into multiple services yet.
You do not need separate services for notebook, training, inference, or visualization at this stage.

---

## 14. Risks and likely failure points

### 1. Host GPU runtime not configured
Most common failure.
Symptom: container starts, but `torch.cuda.is_available()` is `False`.

### 2. OpenMMLab version mismatch
Symptom: import errors, registry errors, `mmcv` compatibility assertions.

### 3. CUDA version confusion
Inside Docker, you generally care about:
- host NVIDIA driver
- container CUDA runtime/toolkit compatibility
- torch binary compatibility

You do **not** want to freestyle this from random pip packages.

### 4. Using a minimal runtime image too early
That often turns into missing compiler tools or missing shared libraries.

### 5. GUI assumptions
If you later want live OpenCV windows or GUI display from the container, that is extra plumbing.
For now, avoid GUI dependencies and just save files.

---

## 15. Recommended immediate next milestone after Docker is working

After the container is stable, do this next:

1. run MMPose on one treadmill clip
2. save keypoints to JSON
3. plot pelvis midpoint over time
4. plot trunk angle over time
5. inspect jitter and missing detections

That is the earliest point where this becomes a real biomechanics pipeline instead of environment setup theater.

---

## 16. What Codex should produce

Ask Codex to create:
- `docker/Dockerfile`
- `docker/docker-compose.yml`
- `docker/entrypoint.sh`
- `docker/requirements.txt`
- optional `Makefile` with shortcuts
- optional `scripts/smoke_test_mmpose.py`

### Nice-to-have Makefile targets

```makefile
build:
	docker compose -f docker/docker-compose.yml build

shell:
	docker compose -f docker/docker-compose.yml run --rm runpose-dev

test-gpu:
	docker compose -f docker/docker-compose.yml run --rm runpose-dev \
		python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

---

## 17. Final recommendation

Do not overengineer this first image.

What you need right now is:
- reliable GPU container startup
- mounted workspace
- MMPose importable
- one successful inference pass on one video

Everything else can wait.

If you get these four things done, you are out of environment hell and into actual work.

