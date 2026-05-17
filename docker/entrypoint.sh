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
