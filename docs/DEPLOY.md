# Versioning, releases and deployment

The whole platform ships as one unit: the FastAPI API, the durable worker and the React HR workspace. CI is
`.github/workflows/release.yml`. All of it runs on GitHub at no cost and needs no repository secrets.

## How a change becomes a release

1. **Name PRs with [Conventional Commits](https://www.conventionalcommits.org/)** (`feat: …`, `fix: …`, `docs: …`,
   `feat!: …` for a breaking change). Version bumps and the changelog are built from these titles and commit
   messages. A title in any other form is left out of the changelog and does not bump the version.
2. **Every merge to `main`:**
   - CI runs the test suite and builds the wheel, the frontend bundle and the Docker image.
   - It publishes the image as `ghcr.io/asinzuar/agentic-talent-screening-platform:edge` (and `:sha-<commit>`).
   - [release-please](https://github.com/googleapis/release-please) opens or updates a **"release X.Y.Z"** PR. That PR bumps `pyproject.toml` (and the project version in `uv.lock`) and updates `CHANGELOG.md`.
3. **Merging the release PR** tags `vX.Y.Z`, creates the GitHub Release (changelog, wheel, sdist, frontend
   bundle) and publishes the image as `:X.Y.Z`, `:X.Y` and `:latest`.

The version follows SemVer. Before 1.0, `feat` bumps the minor version, `fix` bumps the patch, and a breaking
change bumps the minor version. `/health` reports the running version.

PRs that change the build or deploy files (`Dockerfile`, `deploy/`, the workflow, `pyproject.toml`, `uv.lock`
or the frontend's package files) get the same build as a dry run. The dry run publishes nothing.

## Run a release anywhere (Docker)

```bash
# .env (git-ignored): OPENROUTER_API_KEY=..., optionally ATS_WORKFLOW_TOKENS={"recruiter": "<long random token>"}
docker compose up      # pulls :latest; ATS_VERSION=0.2.0 pins a release; --build builds this checkout
```

Open <http://localhost:8000>. If `ATS_WORKFLOW_TOKENS` is not set, a sign-in token is generated for the run. Read
it with `docker compose exec ats cat .ats/session-token`. Jobs, logs and model caches live in the `ats-data`
volume. With `ATS_ENVIRONMENT=production` the container refuses to start without `ATS_WORKFLOW_TOKENS`.

The image uses the CPU build of the torch version in `uv.lock`, so it carries no CUDA libraries. Docling's PDF
models need about 2 GB of RAM, and 4 GB is comfortable.

## Live demo in GitHub Codespaces

1. On GitHub, set your own **Codespaces secret** `OPENROUTER_API_KEY` (Settings → Codespaces → Secrets) and give it
   access to this repository. This needs no repository admin. Every model call is billed to that key.
2. **Code → Codespaces → Create codespace on main.** The first start installs the locked environment and builds
   the workspace, which takes a few minutes.
3. The platform starts on port 8000 and the browser opens. The sign-in token is in `.ats/session-token`, and the
   logs are in `.ats/logs/platform.log`.

The forwarded port is **private** by default, so only you can open it. Keep it that way for anything that holds
resumes, because they are candidates' personal data. Free GitHub accounts include about 120 core-hours of
Codespaces a month, which is about 60 hours on the default 2-core machine. Stop the codespace when you are done.

## One-time repository settings (owner)

- **Settings → Actions → General → Workflow permissions:** allow *"GitHub Actions to create and approve pull
  requests"*. release-please needs this to open the release PR. The workflow's own `permissions:` already grant
  write access to contents, pull requests and packages.
- After the first publish, check that the package `agentic-talent-screening-platform` is **public** (Packages →
  Package settings), so `docker compose up` works without logging in.

## Adding an always-on host later

The image is host-agnostic. It listens on `$PORT` (default 8000), keeps its state under `/app/.ats` (mount a
persistent volume there) and reports health at `/health`. To deploy it automatically, add one step after the
image is published (for example `flyctl deploy --image ghcr.io/…:X.Y.Z`). That step needs that host's token as a
repository secret, which the repo owner must add.
