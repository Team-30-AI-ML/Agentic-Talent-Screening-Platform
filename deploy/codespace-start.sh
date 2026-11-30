#!/usr/bin/env bash
# Start the platform in the background each time the codespace starts. Logs: .ats/logs/platform.log
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p .ats/logs
if pgrep -f "deploy.serve:build_app" >/dev/null 2>&1; then
  echo "Talent Screener is already running."
  exit 0
fi
nohup uv run --no-sync bash deploy/start.sh > .ats/logs/platform.log 2>&1 &
echo "Talent Screener starting on port 8000. Sign-in token: .ats/session-token (unless ATS_WORKFLOW_TOKENS is set)."
