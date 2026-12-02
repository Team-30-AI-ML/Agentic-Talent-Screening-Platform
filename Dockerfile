# syntax=docker/dockerfile:1.7
# The whole platform in one image: FastAPI API + durable worker + the built React workspace.
# Build: docker build -t ats .        Run: docker compose up   (see docs/DEPLOY.md)

# --- 1. React workspace -------------------------------------------------------------------------------
FROM node:22-bookworm-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- 2. Python app ------------------------------------------------------------------------------------
# Trixie has a SQLite runtime that accepts NULL in legacy JSON CHECK constraints.
FROM python:3.12-slim-trixie AS python-base
COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.ats/hf \
    ATS_WORKFLOW_DB=/app/.ats/workflow.sqlite3 \
    ATS_LOG_DIR=/app/.ats/logs \
    ATS_FRONTEND_DIST=/app/frontend/dist \
    PORT=8000

# Runtime libraries Docling's PDF/image stack loads.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- 3. Prepare the locked dependencies for CPU deployment --------------------------------------------
FROM python-base AS cpu-deps
COPY pyproject.toml uv.lock README.md ./
COPY deploy/cpu-torch.sh deploy/cpu-torch.sh
# Use one RUN so BuildKit does not cache a separate layer with the CUDA wheels installed.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
 && bash deploy/cpu-torch.sh

# --- 4. Runtime image --------------------------------------------------------------------------------
FROM python-base AS app
# Copy only the finished environment, never the dependency stage's install layers.
COPY --from=cpu-deps /app/.venv /app/.venv
COPY pyproject.toml README.md ./

# The application itself (non-editable, so importlib.metadata reports the released version).
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps .

COPY deploy ./deploy
COPY --from=frontend /src/frontend/dist ./frontend/dist

RUN useradd --create-home --uid 10001 ats \
 && mkdir -p /app/.ats \
 && chown -R ats:ats /app/.ats
USER ats
VOLUME ["/app/.ats"]
EXPOSE 8000

ARG VERSION=0+local
LABEL org.opencontainers.image.title="Agentic Talent Screener" \
      org.opencontainers.image.description="Evidence-grounded, attack-resistant applicant ranking: API, worker and HR workspace." \
      org.opencontainers.image.source="https://github.com/asinzuar/Agentic-Talent-Screening-Platform" \
      org.opencontainers.image.version="${VERSION}"

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)" || exit 1

CMD ["bash", "deploy/start.sh"]
