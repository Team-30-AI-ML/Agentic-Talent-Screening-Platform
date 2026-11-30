#!/usr/bin/env bash
# Start the whole platform in one process group: the durable worker and the API + React workspace.
# Used by the Docker image and by GitHub Codespaces. Exits (non-zero) as soon as either process stops,
# so the container restarts cleanly instead of running half a platform.
set -euo pipefail

PORT="${PORT:-8000}"
export ATS_WORKFLOW_DB="${ATS_WORKFLOW_DB:-.ats/workflow.sqlite3}"
export ATS_LOG_DIR="${ATS_LOG_DIR:-.ats/logs}"
mkdir -p "$(dirname "$ATS_WORKFLOW_DB")" "$ATS_LOG_DIR"

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "warning: OPENROUTER_API_KEY is not set; the UI loads, but job analysis, intake and scoring will fail." >&2
fi

if [[ -z "${ATS_WORKFLOW_TOKENS:-}" ]]; then
  if [[ "${ATS_ENVIRONMENT:-dev}" == "production" ]]; then
    echo "error: set ATS_WORKFLOW_TOKENS (e.g. '{\"recruiter\": \"<long random token>\"}') in production." >&2
    exit 1
  fi
  token="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
  export ATS_WORKFLOW_TOKENS="{\"recruiter\": \"${token}\"}"
  token_file="$(dirname "$ATS_WORKFLOW_DB")/session-token"
  (umask 077 && printf '%s\n' "$token" > "$token_file")
  echo "No ATS_WORKFLOW_TOKENS set: generated a sign-in token for this run (actor 'recruiter')."
  echo "  Paste it into the workspace sign-in. It is saved in ${token_file}."
fi

python -m agentic_talent_screener.workflow.worker &
worker=$!
uvicorn --factory deploy.serve:build_app --host 0.0.0.0 --port "$PORT" --proxy-headers --forwarded-allow-ips='*' &
api=$!

trap 'kill "$worker" "$api" 2>/dev/null || true' EXIT INT TERM
echo "Talent Screener: http://localhost:${PORT}  (worker pid ${worker}, api pid ${api})"
wait -n "$worker" "$api"
echo "a platform process stopped; shutting down" >&2
exit 1
