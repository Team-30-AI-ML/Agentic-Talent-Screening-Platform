#!/usr/bin/env bash
# Start the whole platform in one process group: the demand-scaled worker supervisor and the API + React workspace.
# Used by the Docker image and by GitHub Codespaces. Exits (non-zero) as soon as either process stops,
# so the container restarts cleanly instead of running half a platform.
set -euo pipefail

PORT="${PORT:-8000}"
WORKER_CONCURRENCY="${ATS_WORKER_CONCURRENCY:-10}"
export ATS_WORKFLOW_DB="${ATS_WORKFLOW_DB:-.ats/workflow.sqlite3}"
export ATS_LOG_DIR="${ATS_LOG_DIR:-.ats/logs}"
mkdir -p "$(dirname "$ATS_WORKFLOW_DB")" "$ATS_LOG_DIR"

# SQLite serialises short writes, while model calls dominate intake time. The
# supervisor starts only as many one-task worker processes as there are tasks,
# up to this conservative cap. Keep it bounded until a database server/queue
# replaces SQLite.
if ! [[ "$WORKER_CONCURRENCY" =~ ^([1-9]|10)$ ]]; then
  echo "error: ATS_WORKER_CONCURRENCY must be an integer from 1 to 10." >&2
  exit 1
fi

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

worker_supervisor() {
  local worker_pids=() queued desired pid

  cleanup_workers() {
    ((${#worker_pids[@]})) && kill "${worker_pids[@]}" 2>/dev/null || true
  }
  shutdown_workers() {
    cleanup_workers
    exit 0
  }
  trap cleanup_workers EXIT
  trap shutdown_workers INT TERM

  while true; do
    local active=()
    for pid in "${worker_pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        active+=("$pid")
      else
        wait "$pid" 2>/dev/null || true
      fi
    done
    worker_pids=("${active[@]}")

    if ! queued="$(python -m agentic_talent_screener.workflow.worker --queue-depth)" \
      || ! [[ "$queued" =~ ^[0-9]+$ ]]; then
      echo "warning: could not read workflow queue depth; retrying." >&2
      sleep 1
      continue
    fi
    desired=$((queued < WORKER_CONCURRENCY ? queued : WORKER_CONCURRENCY))
    while ((${#worker_pids[@]} < desired)); do
      python -m agentic_talent_screener.workflow.worker --once &
      worker_pids+=("$!")
    done
    sleep 0.25
  done
}

worker_supervisor &
worker_supervisor_pid=$!
uvicorn --factory deploy.serve:build_app --host 0.0.0.0 --port "$PORT" --proxy-headers --forwarded-allow-ips='*' &
api=$!

trap 'kill "$worker_supervisor_pid" "$api" 2>/dev/null || true' EXIT INT TERM
echo "Talent Screener: http://localhost:${PORT}  (demand-scaled to ${WORKER_CONCURRENCY} workers, api pid ${api})"
wait -n "$worker_supervisor_pid" "$api"
echo "a platform process stopped; shutting down" >&2
exit 1
