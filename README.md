# Agentic Talent Screener

Agentic Talent Screener is Team 30's capstone for **AI-ML in Practice** at IIT Bombay. It helps HR reviewers compare an applicant pool with a job description using evidence that can be traced to visible resume spans.

The system supports—not replaces—human hiring decisions. A human must approve the requirement profile before scoring begins, review security holds, and approve or override a shortlist. Raw resume text is isolated from the matching and scoring agents; only schema-validated, span-verified facts can cross that boundary.

> **Project status:** The React HR workspace, FastAPI job-workflow API, SQLite-backed worker, requirement drafting, resume intake (L0–L3), matching, deterministic scoring, audit trail, and evaluation harness are implemented. The standalone Explanation Agent, attacker agent, LangGraph orchestration, and Langfuse tracing are not yet implemented.

## Contents

- [What the application does](#what-the-application-does)
- [Repository structure](#repository-structure)
- [Prerequisites and setup](#prerequisites-and-setup)
- [Run the application](#run-the-application)
- [Use the application](#use-the-application)
- [Test the application](#test-the-application)
- [Run individual agents](#run-individual-agents)
- [Deploy the platform](#deploy-the-platform)
- [Configuration reference](#configuration-reference)
- [Further documentation](#further-documentation)

## What the application does

The workflow is deliberately staged so that unsafe or unsupported input cannot affect ranking:

1. HR creates a job and uploads a job description.
2. The Job Analysis Agent drafts an unapproved requirement profile. HR reviews, edits, and approves it.
3. HR uploads PDF, DOCX, or TXT resumes. Intake runs document forensics (L0), prompt-injection checks (L1), isolated structured extraction (L2), and evidence verification (L3).
4. Only eligible, verified candidate facts are matched to the approved requirements. The matcher sees fact statements, not raw resume quotes, span IDs, or other candidates' data.
5. The deterministic scorer ranks successful candidates. HR reviews the evidence and explicitly approves or overrides the proposed shortlist.

Security findings, holds, quarantines, matching failures, and unranked candidates are surfaced as review states; none is treated as an automatic hiring decision.

## Repository structure

```text
.
├── src/agentic_talent_screener/
│   ├── api/                  # FastAPI application and versioned job-workflow routes
│   ├── workflow/             # SQLite persistence, durable tasks, intake, scoring, shortlists
│   ├── ranking/              # Match schemas, matchers, scoring, audit ledger, evaluation harness
│   ├── resume_intake/        # L0–L3 intake, grounding, risk, PII, and ranking adapter
│   ├── evaluation/           # L3 NLI data preparation, replay, and training utilities
│   ├── job_analysis.py       # Job-description to unapproved requirements-profile agent/CLI
│   └── llm.py                # Centralised OpenRouter client and optional local L3 backend
├── frontend/                 # React 19 + TypeScript + Vite HR workspace
│   └── src/                  # Requirements, resumes, rankings, and shortlist screens
├── tests/                    # Unit, API/workflow, ranking, intake, and evaluation tests
├── docs/                     # API, UI-flow, data-model, scoring, and integration documentation
├── synthetic_test_data/      # Safe fixtures for local live smoke tests
├── data/                     # Synthetic/public evaluation datasets (where present)
├── runs/                     # Generated evaluation outputs; not required to run the app
├── deploy/                   # Container start scripts, Codespaces, and Oracle VM deployment assets
├── Dockerfile                 # Single-image build: frontend, API, and durable worker
├── docker-compose.yml         # Local/released container deployment with persistent storage
├── .github/workflows/         # CI, release, and multi-architecture image publishing
├── SPEC.md                   # Primary project specification and open design questions
├── RESUME_INTAKE_SPEC.md     # Intake-lane companion specification
├── pyproject.toml            # Python package metadata, dependencies, and FastAPI entry point
└── uv.lock                   # Locked Python dependency graph
```

Important generated local paths are excluded from Git: `.venv/`, `.ats/`, `frontend/node_modules/`, and `frontend/dist/`. The API and worker create `.ats/workflow.sqlite3` and safe operational logs under `.ats/logs/` by default.

## Prerequisites and setup

### Required tools

- [Python](https://www.python.org/) **3.12 or newer**
- [uv](https://docs.astral.sh/uv/) for Python environments and dependencies
- [Node.js](https://nodejs.org/) **20.19+** in the 20.x line, or **22.12+**, for the React workspace
- npm (included with Node.js)

### Install dependencies

Run these commands from the repository root:

```powershell
uv sync

cd frontend
npm ci
cd ..
```

`uv sync` creates or updates the local virtual environment using `uv.lock`. It installs the application dependencies and the development test dependencies. `npm ci` installs exactly the frontend packages in `frontend/package-lock.json`.

### Configure local runtime settings

Most offline tests do not require secrets. A running job workflow requires at least one local bearer token. Live model-backed work also requires an OpenRouter key.

Create a git-ignored `.env` file or set environment variables in the terminal that starts the relevant process. Do not commit `.env`, print its contents, or use real applicant data for local smoke tests.

Example local settings (replace placeholder values locally):

```text
# Required for the browser/API job workflow
ATS_WORKFLOW_TOKENS={"hr-local":"replace-with-a-long-local-token"}

# Required only for live Job Analysis, L1/L2, L3 OpenRouter, or LLM matching calls
OPENROUTER_API_KEY=replace-with-your-key

# Optional model override
ATS_LLM_MODEL=google/gemma-4-31b-it:free
```

In PowerShell, a one-terminal workflow-token configuration is:

```powershell
$env:ATS_WORKFLOW_TOKENS = '{"hr-local":"replace-with-a-long-local-token"}'
```

If using per-terminal environment variables rather than `.env`, set `OPENROUTER_API_KEY` in the worker terminal as well, because the worker makes model calls. Keep the API and worker pointed at the same database path.

## Run the application

Start the backend, worker, and frontend in separate terminals. Run all commands from the stated directories.

### 1. Start the FastAPI server

From the repository root, configure `ATS_WORKFLOW_TOKENS` if it is not in `.env`, then run:

```powershell
uv run fastapi dev
```

The API listens at <http://127.0.0.1:8000>. Useful checks:

- Interactive API documentation: <http://127.0.0.1:8000/docs>
- OpenAPI document: <http://127.0.0.1:8000/openapi.json>
- Health check: <http://127.0.0.1:8000/health>

For example, in PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

The expected response contains `status: "ok"`, the package version, and the configured environment.

### 2. Start the durable worker

In a second terminal at the repository root:

```powershell
uv run python -m agentic_talent_screener.workflow.worker
```

The worker processes requirement drafting, resume intake, and scoring tasks persisted by the API. Leave it running while using the app. For one queued task only, use:

```powershell
uv run python -m agentic_talent_screener.workflow.worker --once
```

The API and worker share `.ats/workflow.sqlite3` by default. Set the same `ATS_WORKFLOW_DB` value in both processes to use another SQLite file. Logs are written to the console and, by default, `.ats/logs/server.log` and `.ats/logs/worker.log`; override that location with `ATS_LOG_DIR`.

Container deployments use demand-scaled durable workers. `ATS_WORKER_CONCURRENCY` is the maximum number of independent one-task workers (default `10`, permitted `1`–`10`): two queued resumes start two workers; three start three; ten start ten workers. Each worker claims one leased task and sends one candidate at a time to L0–L3, so no model prompt combines candidates. SQLite still serializes brief writes, and the model provider may impose its own rate limit, so keep this cap conservative. Local development can equivalently start the worker command in separate terminals against the same database.

### 3. Start the React HR workspace

In a third terminal:

```powershell
cd frontend
npm run dev
```

Open <http://localhost:5173>. Enter the token value configured for `hr-local` when prompted. Vite proxies `/api` to `http://127.0.0.1:8000`, so no browser CORS configuration is needed for the local default.

To point the frontend to another API address, set `ATS_API_TARGET` before running Vite:

```powershell
$env:ATS_API_TARGET = "http://127.0.0.1:8000"
npm run dev
```

## What’s implemented

| Module | What it does |
|---|---|
| [Job Analysis Agent](src/agentic_talent_screener/job_analysis.py) | Turns a full UTF-8 job description into an **unapproved** `RequirementProfile`. Explicit qualifications start active in the draft; inferred requirements and model suggestions start inactive. It preserves source quotes, non-scoring excerpts, and flags for human review. |
| [Resume intake (L0–L3)](src/agentic_talent_screener/resume_intake/) | Processes PDF, DOCX, and TXT files. L0 checks document structure and text visibility; L1 screens for prompt injection; L2 extracts cited claims from sanitised text in isolation; L3 verifies claims against visible source spans and assigns evidence levels. The ranking adapter hands off verified facts and risk metadata. |
| [Matching Agent](src/agentic_talent_screener/ranking/matching.py) | `LLMMatcher` uses OpenRouter to link active options and substitutes from an approved profile to one candidate’s verified facts. It receives fact statements, not resume quotes or span IDs, and returns equivalent or adjacent links with similarity and rationale. `StaticMatcher` supplies preset links for offline tests. |
| [Scoring and ranking](src/agentic_talent_screener/ranking/scorer.py) | Validates match links and scores against approved requirements. Produces a ranked pool, tiers, an optional top-N shortlist, and requirement-by-requirement explanations using the original evidence and citations. Can compare scores with and without flagged spans when those spans are present in the input. Matching failures are isolated to the affected candidate. |
| [Audit ledger](src/agentic_talent_screener/ranking/audit.py) | Defines the hash-chained audit event model and Genesis-hash chaining (with JSONL export) reused by the workflow's SQLite audit timeline and by offline ranking tests. |
| [Evaluation harness](src/agentic_talent_screener/ranking/eval_harness.py) | Compares the ranking engine with keyword and TF-IDF baselines and a run with evidence and security checks removed. The bundled benchmark is synthetic; it does not establish real-world accuracy or robustness. |
| [Evaluation framework v2](docs/EVALUATION_V2.md) | Shared runner, dataset and metric contracts, and optional LLM judge for the nine evaluation areas in the spec. Includes an offline ranking example and a guide for building the remaining suites. |
| [FastAPI](src/agentic_talent_screener/api/) | Serves the job workflow at `/api/v1/jobs` and health. |
| [SQLite workflow](src/agentic_talent_screener/workflow/) | Persists jobs, drafts, intake reviews, scoring runs, ranking snapshots, shortlist approvals and the audit trail. A worker claims durable tasks with expiring leases. |
| [React workspace](frontend/) | Runs the [HR workflow](docs/WEB_UI_FLOWS.md) from JD upload and requirements approval through resume intake, ranking, and shortlist review. |
| [Shared OpenRouter client](src/agentic_talent_screener/llm.py) | Handles model configuration, structured JSON requests, and retries for transient failures. Used by Job Analysis, the intake security judge and extractor, and `LLMMatcher`. |

The Python handoff is: **JD → draft requirements → human approval**; **resume → verified facts**. The matcher proposes links and the scorer computes each candidate's credit. The job API freezes the eligible pool when HR starts a run and publishes the resulting rank order as a snapshot.

## Repository layout

```text
src/agentic_talent_screener/
├── job_analysis.py        # JD-to-draft agent and CLI
├── llm.py                 # shared OpenRouter client and settings
├── resume_intake/
│   ├── pipeline.py        # intake orchestration and CLI
│   ├── l0_forensics.py    # document checks and visible source spans
│   ├── l1_injection.py    # injection screening
│   ├── l2_resume_agent.py # quarantined structured extraction
│   ├── l3_evidence_verifier.py  # claim verification and evidence levels
│   ├── contracts.py, grounding.py, hooks.py, risk.py
│   └── ranking_adapter.py # verified facts and risk metadata → ranking profile
├── ranking/
│   ├── schemas.py         # requirements, facts, links, and result types
│   ├── matching.py        # OpenRouter and static matchers
│   ├── scorer.py, config.py    # deterministic scoring and configuration
│   ├── audit.py, eval_harness.py
│   └── sample_data.py     # synthetic profiles, facts, and preset links
└── api/
    ├── app.py, config.py, dependencies.py, workflow_models.py
    └── routers/           # health and versioned job workflow endpoints
tests/                     # intake, analysis, matching, ranking, API, and client tests
frontend/                  # React jobs workspace (TypeScript + Vite)
synthetic_test_data/       # tiny JD for live smoke tests
docs/                     # integration guide, ranking docs, and examples
```

For a production-style frontend bundle:

```powershell
cd frontend
npm run build
npm run preview
```

`npm run build` type-checks TypeScript and writes `frontend/dist/`. A deployed frontend must serve that directory with an `index.html` fallback for browser routes and forward `/api` to FastAPI on the same origin.

## Use the application

With all three processes running, use this local end-to-end workflow:

1. In **Jobs**, create a job and upload a supported job description (TXT or PDF).
2. Wait for the worker to draft the requirement profile, then open **Requirements**. Review source quotes, flags, active status, priorities, weights, and inferred requirements.
3. Edit as needed and select **Approve & lock**. Resume upload is unavailable until this human approval is recorded.
4. In **Resumes**, upload synthetic or otherwise permitted PDF, DOCX, or TXT resumes. Track the intake state for each file:
   - **Processing**: L0–L3 is running.
   - **Ready to score**: a usable verified profile is eligible.
   - **Review required**: inspect the safe review packet and either clear the hold with a reason or keep it on hold.
   - **Quarantined**: request a replacement; it cannot be released into scoring.
5. Select **Score ready resumes** once at least one candidate is ready. The worker freezes the eligible pool and profile version for that run, matches verified facts, and publishes a ranking snapshot when complete.
6. Open **Rankings & Shortlist** to inspect fit scores, gaps, requirement-level evidence, security indicators, and unranked reasons. Choose a shortlist size, record any membership overrides with reasons, then explicitly approve the shortlist.

The API exposes the same workflow under `/api/v1/jobs`. Send `Authorization: Bearer <configured-token>` on those requests and an `Idempotency-Key` on `POST` requests. The exact endpoint contracts, request bodies, response states, and upload limits are in [docs/WEB_UI_API.md](docs/WEB_UI_API.md).

## Test the application

### Automated backend tests

From the repository root:

```powershell
uv run pytest
```

This runs the ranking, matching, job-analysis, resume-intake, API/workflow, and evaluation tests. The ordinary suite mocks provider calls or uses static fixtures; it does not require an OpenRouter key. Tests explicitly marked as live are skipped unless their opt-in environment setting is configured.

Run focused groups while developing:

```powershell
uv run pytest -q tests/test_job_analysis.py tests/test_llm.py
uv run pytest -q tests/test_matching.py tests/test_ranking.py
uv run pytest -q tests/resume_intake
uv run pytest -q tests/api
```

### Frontend checks

From `frontend/` after `npm ci`:

```powershell
npm run typecheck
npm run build
```

### Manual integration test

Use the three-process procedure in [Run the application](#run-the-application), then verify:

1. `GET /health` returns `ok`, and the browser loads the workspace.
2. An authenticated job request is accepted only with a configured bearer token.
3. A job-description upload creates a draft task and the worker advances it to reviewable requirements.
4. A human-approved profile unlocks resume intake.
5. Candidate records move through processing, ready, review-required, or quarantined states without raw resumes appearing in ranking responses.
6. Starting a scoring run publishes a versioned ranking snapshot for ready candidates only.
7. Shortlist approval or an override records a review decision without changing computed ranking scores.

For more granular agent and ranking checks, including live Qwen smoke tests, follow [docs/integration-testing-guide.md](docs/integration-testing-guide.md). Those tests send synthetic fixtures to a provider; they require `OPENROUTER_API_KEY` and may require provider credits.

## Run individual agents

These commands are useful for controlled smoke testing. They require an OpenRouter key unless the selected operation is fully deterministic. Use only synthetic or consented test input.

### Draft requirements from a job description

```powershell
uv run python -m agentic_talent_screener.job_analysis synthetic_test_data/tiny_jd.txt
```

The command prints a validated, **unapproved** `RequirementProfile` JSON document. Supply `--model <openrouter-model-id>` to override `ATS_LLM_MODEL` for one run.

### Run resume intake

```powershell
uv run python -m agentic_talent_screener.resume_intake.pipeline path/to/synthetic-resume.pdf
```

The intake CLI accepts PDF, DOCX, or TXT input and emits a JSON pipeline result. The default L3 verifier uses OpenRouter with the configured model. For explicit alternatives:

```powershell
# Literal-only local verification; intended for deterministic development checks
uv run python -m agentic_talent_screener.resume_intake.pipeline path/to/resume.pdf --l3-verifier deterministic

# Opt-in local Ollama NLI backend (requires a locally imported compatible model)
uv run python -m agentic_talent_screener.resume_intake.pipeline path/to/resume.pdf --l3-verifier ollama --l3-model ats-l3-qwen2.5-3b
```

The Ollama URL is resolved from the machine that runs this CLI. A laptop-local `http://127.0.0.1:11434` is therefore available only to that laptop; it is not reachable by the hosted application or other team members. The durable hosted workflow currently uses the default OpenRouter verifier and does not select the local Ollama backend.

`--stop-after-l2` is a development-only option that returns unverified extracted data; never use it for scoring or ranking. See [docs/L3_NLI_EXPERIMENT.md](docs/L3_NLI_EXPERIMENT.md) for model training, import, replay, and experiment instructions.

## Deploy the platform

The repository ships the frontend, API, and durable worker as one containerized platform. The production image serves the compiled React workspace and FastAPI from the same origin, while starting the background worker in the same process group. Browser API requests therefore do not need a separate CORS setup in the standard deployment.

> **Data-handling notice:** Deploy only with synthetic or otherwise authorized data until the team's retention, access-control, storage-protection, and approved-model-provider policies are resolved. These items remain open in [SPEC.md](SPEC.md) and are not satisfied merely by setting `ATS_ENVIRONMENT=production`.

### Docker Compose deployment

Install Docker Engine with Docker Compose support on the target host. Create a git-ignored `.env` file alongside `docker-compose.yml` and configure at least the following production settings:

```text
ATS_ENVIRONMENT=production
ATS_WORKFLOW_TOKENS={"recruiter":"replace-with-a-long-random-token"}
OPENROUTER_API_KEY=replace-with-your-key

# Optional: select a published release instead of the default latest image
# ATS_VERSION=0.2.0
```

From the repository root, either build the current checkout or pull and run the published image:

```powershell
# Build and start the current checkout at http://localhost:8000
docker compose up --build

# Or pull the configured release image
docker compose up
```

The service listens on port `8000`; browse to `http://<host>:8000` and sign in with the bearer-token value configured for `recruiter`. In development, a missing `ATS_WORKFLOW_TOKENS` value causes a temporary token to be generated and saved as `.ats/session-token`. In production, startup fails without explicitly configured tokens.

Docker Compose stores the SQLite database, logs, generated session token, and model cache in the named `ats-data` volume mounted at `/app/.ats`. Treat that volume and any backup copies as sensitive application data: restrict host access, back it up before upgrades, and retain its WAL sidecar with the database when making filesystem-level backups.

To pin a version in PowerShell, set `ATS_VERSION` before starting Compose:

```powershell
$env:ATS_VERSION = "0.2.0"
docker compose up
```

The published image is available at `ghcr.io/asinzuar/agentic-talent-screening-platform`. `edge` follows merges to `main`; `latest` follows releases; exact semantic-version tags provide reproducible deployments. The image is published for Linux x86_64 and ARM64, uses CPU-only Torch, and needs about 2 GB RAM for Docling's PDF models (4 GB is recommended).

### Hosted deployment and operations

- **Current team deployment:** The hosted HR workspace is available at [https://143.110.248.109.sslip.io/jobs](https://143.110.248.109.sslip.io/jobs). Access requires a configured workflow bearer token; use synthetic or otherwise authorized data until the runtime data-handling policy is finalized.
- **TLS and exposure:** Place a TLS-terminating reverse proxy in front of the service for an internet-facing installation. Expose only the proxy's HTTPS endpoint; keep the application host, Docker socket, database volume, logs, and `.env` inaccessible to untrusted users.
- **Health and logs:** Monitor `GET /health` and the container health check. Inspect platform logs with `docker compose logs -f`; application logs are persisted in the `ats-data` volume under `.ats/logs/`.
- **Updates:** Choose a pinned `ATS_VERSION` for controlled upgrades. Back up the persistent volume, update the image/tag, run the platform's automated tests in a staging environment, then verify `/health`, authenticated UI access, and worker task processing after restart.
- **GitHub Codespaces:** The included devcontainer starts the platform on private port 8000. Put `OPENROUTER_API_KEY` in a personal Codespaces secret; do not make the forwarded port public when it may contain resumes.
- **Oracle Cloud sandbox:** The repository includes an Ubuntu/Oracle Always Free deployment kit with Caddy HTTPS and a five-minute update timer. Follow [docs/DEPLOY.md](docs/DEPLOY.md) for the exact VM setup, domain option, token retrieval, and version-pinning instructions.

For release mechanics, the GitHub Actions workflow tests the project, builds the frontend and Docker image, and publishes multi-architecture images. Conventional Commit messages drive release-please versioning; see [docs/DEPLOY.md](docs/DEPLOY.md) for the complete release and deployment procedure.

## Configuration reference

| Variable | Purpose | Default |
|---|---|---|
| `ATS_WORKFLOW_TOKENS` | JSON map of local actor IDs to distinct bearer tokens for the job API. | `{}` (no authenticated workflow access) |
| `ATS_ENVIRONMENT` | Runtime environment; the container requires workflow tokens when set to `production`. | `dev` |
| `ATS_WORKFLOW_DB` | Shared SQLite database path for API and worker. | `.ats/workflow.sqlite3` |
| `ATS_LOG_DIR` | Directory for server and worker logs. | `.ats/logs` |
| `ATS_WORKER_CONCURRENCY` | Maximum number of demand-scaled, one-task durable workers started by `deploy/start.sh`. | `10` (allowed `1`–`10`) |
| `OPENROUTER_API_KEY` | Credential for live OpenRouter model calls. | unset |
| `ATS_LLM_MODEL` | Default OpenRouter model for callers that do not provide one. | `google/gemma-4-31b-it:free` |
| `ATS_LLM_MAX_RETRIES` | Retry count for transient OpenRouter failures. | `4` |
| `ATS_OPENROUTER_BASE_URL` | OpenRouter API base URL; change only for a compatible endpoint. | `https://openrouter.ai/api/v1` |
| `ATS_L3_OLLAMA_URL` | URL for the opt-in **CLI-only** Ollama L3 verifier; it must be reachable from the process using it. The hosted worker uses OpenRouter by default. | `http://127.0.0.1:11434` |
| `ATS_API_TARGET` | Vite proxy target for `/api`; set in the frontend shell. | `http://127.0.0.1:8000` |
| `ATS_VERSION` | Docker Compose image tag to pull; use an exact version for a controlled deployment. | `latest` |
| `PORT` | HTTP listening port used by the container entrypoint. | `8000` |

Keep secrets in environment variables or the git-ignored `.env` file. Never commit them, print them in logs, or paste them into issues, test fixtures, or documentation.

## Further documentation

- [SPEC.md](SPEC.md): overall product intent, non-negotiable principles, and open questions.
- [RESUME_INTAKE_SPEC.md](RESUME_INTAKE_SPEC.md): L0–L3 intake design and trust boundary.
- [docs/WEB_UI_API.md](docs/WEB_UI_API.md): endpoint-level workflow API contract.
- [docs/WEB_UI_FLOWS.md](docs/WEB_UI_FLOWS.md): HR user flows and review states.
- [docs/DATA_MODEL.md](docs/DATA_MODEL.md): SQLite workflow data model and persistence rules.
- [docs/RANKING_SPEC.md](docs/RANKING_SPEC.md) and [docs/HR_SCORING_GUIDE.md](docs/HR_SCORING_GUIDE.md): scoring behavior and HR-facing explanation.
- [docs/integration-testing-guide.md](docs/integration-testing-guide.md): module-level and live model integration tests.
- [docs/DEPLOY.md](docs/DEPLOY.md): release automation, Docker, Codespaces, and Oracle Cloud deployment instructions.
- [docs/examples/requirement-profiles.md](docs/examples/requirement-profiles.md): illustrative draft requirement profiles.

## Team

Neeraj Gupta · Vaibhav Gupta · Rahul Chhiber · Hardik Vyas · Anut Verma
