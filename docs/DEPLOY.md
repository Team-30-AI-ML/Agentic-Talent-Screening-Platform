# Versioning, releases and deployment

The whole platform ships as one unit: the FastAPI API, the durable worker and the React HR workspace. CI uses
`.github/workflows/build.yml` for tests, packages, and container builds. Release versioning runs separately in
`.github/workflows/release-please.yml`.

## How a change becomes a release

1. **Name PRs with [Conventional Commits](https://www.conventionalcommits.org/)** (`feat: …`, `fix: …`, `docs: …`,
   `feat!: …` for a breaking change). Version bumps and the changelog are built from these titles and commit
   messages. A title in any other form is left out of the changelog and does not bump the version.
2. **Every pull request:** CI runs the test suite and builds the Python and frontend packages. It does not build a Docker image.
3. **Every merge to `main`:**
   - CI builds each image architecture once and pushes it by digest to GHCR.
   - CI smoke-tests those exact pushed images. If both tests pass, it creates the multi-architecture `candidate`, `edge`, and commit-SHA tags from those digests. It does not rebuild the image.
   - CI copies the root Compose file to the DigitalOcean droplet and updates the running service to the `edge` image over SSH.
   - The separate [release-please](https://github.com/googleapis/release-please) workflow opens or updates a **"release X.Y.Z"** PR. That PR bumps `pyproject.toml` (and the project version in `uv.lock`) and updates `CHANGELOG.md`.
4. **Merging the release PR** creates the GitHub Release. CI builds and attaches the wheel, sdist, and frontend
   bundle. It adds `:X.Y.Z`, `:X.Y`, and `:latest` tags to the image digest already built for
   that release commit; it does not build another image.

The version follows SemVer. Before 1.0, `feat` bumps the minor version, `fix` bumps the patch, and a breaking
change bumps the minor version. `/health` reports the running version.

## Run a release anywhere (Docker)

```bash
# .env (git-ignored): OPENROUTER_API_KEY=..., optionally ATS_WORKFLOW_TOKENS={"recruiter": "<long random token>"}
docker compose up      # pulls :latest; ATS_VERSION=0.2.0 pins a release; --build builds this checkout
```

Open <http://localhost:8000>. If `ATS_WORKFLOW_TOKENS` is not set, a sign-in token is generated for the run. Read
it with `docker compose exec ats cat .ats/session-token`. Jobs, logs and model caches live in the `ats-data`
volume. With `ATS_ENVIRONMENT=production` the container refuses to start without `ATS_WORKFLOW_TOKENS`.

The image uses CPU builds of the Torch and TorchVision versions in `uv.lock`. The Dockerfile copies only the
cleaned environment from its dependency stage, so the runtime image does not carry the original CUDA layers.
CI logs the compressed layer size for each architecture and compares it with the previous `edge` image.
Docling's PDF models need about 2 GB of RAM, and 4 GB is comfortable.

For an existing workflow database, use a runtime where SQLite returns SQL `NULL` for `json_valid(NULL)`.
The container uses Debian Trixie for this behavior. Keep the existing data volume when you update the image.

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

- The build workflow does not request pull-request write permission. The separate release-please workflow uses an
  installation token from the Org-owned GitHub App. The app must be installed on this repository with **Contents:
  Read and write**, **Issues: Read and write**, and **Pull requests: Read and write** permissions.
- Add the Actions variable `RELEASE_PLEASE_APP_ID` and secret `RELEASE_PLEASE_APP_PRIVATE_KEY` at the
  organization or repository level. If you use organization settings, allow this repository to access them. The
  workflow scopes each installation token to this repository and requests only the permissions it needs.
- This setup does not require enabling **Allow GitHub Actions to create and approve pull requests** for
  `GITHUB_TOKEN`. The release App token creates and updates the release PR. The package and image build jobs do
  not use that token.
- After the first publish, check that the package `agentic-talent-screening-platform` is **public** (Packages →
  Package settings), so `docker compose up` works without logging in.
- For DigitalOcean auto-deploys, set Actions variables `DROPLET_HOST`, `DROPLET_USER`, and `DROPLET_PATH`.
  Set Actions secrets `DROPLET_SSH_PRIVATE_KEY` and `DROPLET_KNOWN_HOSTS`. The deploy user needs SSH access,
  Docker Compose access, and permission to read the droplet's `.env` file.
- The deploy job preserves the existing `.env` and data volume. Keep the service's Compose project name and
  deployment directory stable so Compose continues to use the same named volume.

## Deploy to the DigitalOcean Droplet

The shared HR workspace runs at <https://143.110.248.109.sslip.io/>. GitHub Actions deploys the tested `edge`
image after merges to `main` using the `deploy-droplet` job in [`.github/workflows/build.yml`](../.github/workflows/build.yml).

**One-time setup (Droplet owner):**

1. Install Docker Engine and the Docker Compose plugin. Create the directory designated by `DROPLET_PATH` and
   give the deploy user permission to write the Compose file there and run Docker Compose.
2. Create a protected `.env` in that directory. Set `ATS_ENVIRONMENT=production` and `ATS_WORKFLOW_TOKENS`;
   set `OPENROUTER_API_KEY` for live model calls. Keep these values on the host, out of the repository and logs.
3. Configure the [GitHub Actions variables and SSH secrets](#one-time-repository-settings-owner).
4. Configure a TLS-terminating reverse proxy to forward the workspace and API to the app on port `8000`.
   Keep port `8000` off the public internet.

**Updates and operations:** CI copies only the root `docker-compose.yml`, then pulls and starts `ats` with
`ATS_VERSION=edge`. The host's `.env` and the Compose-managed `ats-data` volume are preserved. Keep the
deployment directory and Compose project name stable so the service continues to use the same volume.
The next successful automatic deployment will replace a manually pinned image with `edge`.

Verify `/health`, authenticated UI access, and worker task processing after updates. Use `docker compose logs -f ats`
from the deployment directory to inspect logs. Back up `ats-data` before upgrades and use synthetic or otherwise
authorized resumes until the team's data-handling policy is settled.

## Other hosts

The image runs on any host. It listens on `$PORT` (default 8000), keeps its state under `/app/.ats` (mount a
persistent volume there) and reports health at `/health`.
