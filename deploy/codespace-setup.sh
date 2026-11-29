#!/usr/bin/env bash
# One-time Codespaces setup: locked Python env (CPU torch), and the built React workspace.
set -euo pipefail
cd "$(dirname "$0")/.."

UV_VERSION="0.9.17"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen
bash deploy/cpu-torch.sh

(cd frontend && npm ci && npm run build)
echo "Setup done. The platform starts on port 8000 (see the Ports tab); logs: .ats/logs/platform.log"
