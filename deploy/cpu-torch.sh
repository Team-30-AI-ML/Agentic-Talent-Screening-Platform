#!/usr/bin/env bash
# Swap the locked torch for the CPU build of the same version, and drop the CUDA wheels.
# Linux installs from uv.lock pull ~3 GB of nvidia-* libraries that a CPU host never uses. The torch version
# stays exactly the one in uv.lock; only the build variant changes. Run after `uv sync`, inside the venv's project.
set -euo pipefail

version="$(uv run --no-sync python -c 'import importlib.metadata as m; print(m.version("torch").split("+")[0])')"
uv pip install --no-deps --reinstall "torch==${version}" --index-url https://download.pytorch.org/whl/cpu
mapfile -t gpu < <(uv pip list --format freeze | sed -n -E 's/^((nvidia-[A-Za-z0-9_.-]+)|triton)==.*/\1/p')
if (( ${#gpu[@]} )); then
  uv pip uninstall "${gpu[@]}"
fi
uv run --no-sync python -c 'import torch; print("torch", torch.__version__, "cuda" if torch.cuda.is_available() else "cpu")'
