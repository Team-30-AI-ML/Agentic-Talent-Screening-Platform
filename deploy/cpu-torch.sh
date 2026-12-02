#!/usr/bin/env bash
# Swap the locked torch family for the CPU builds of the same versions, and drop the CUDA packages.
# Linux installs from uv.lock pull ~3 GB of nvidia-* libraries that a CPU host never uses. Versions stay exactly
# the ones in uv.lock; only the build variant changes. torchvision/torchaudio must be swapped together with
# torch: their compiled ops are built against one torch build (else "operator torchvision::nms does not exist").
# Run after `uv sync`, inside the project.
set -euo pipefail

pins=()
for pkg in torch torchvision torchaudio; do
  v="$(uv run --no-sync python - "$pkg" <<'PY'
import importlib.metadata as m, sys
try:
    print(m.version(sys.argv[1]).split("+")[0])
except m.PackageNotFoundError:
    pass
PY
)"
  [[ -n "$v" ]] && pins+=("${pkg}==${v}")
done

uv pip install --no-deps --reinstall "${pins[@]}" --index-url https://download.pytorch.org/whl/cpu
installed="$(uv pip list --format freeze)"
mapfile -t gpu < <(sed -n -E 's/^((nvidia|cuda)-[A-Za-z0-9_.-]+|triton)==.*/\1/p' <<< "$installed")
if (( ${#gpu[@]} )); then
  uv pip uninstall "${gpu[@]}"
fi
uv run --no-sync python -c '
import torch
assert torch.version.cuda is None, f"Expected CPU Torch, found CUDA {torch.version.cuda}"
print("torch", torch.__version__, "cpu")
try:
    import torchvision.ops
    torchvision.ops.nms(torch.zeros((1, 4)), torch.zeros(1), 0.5)  # compiled op loads against this torch
    print("torchvision", torchvision.__version__, "ops ok")
except ModuleNotFoundError:
    pass
'
