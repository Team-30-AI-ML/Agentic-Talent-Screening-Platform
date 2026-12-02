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
4. **Merging the release PR** creates the GitHub Release. CI builds and attaches the wheel, sdist, frontend
   bundle and Oracle VM kit. It adds `:X.Y.Z`, `:X.Y` and `:latest` tags to the image digest already built for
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

## The shared sandbox: Oracle Cloud "Always Free" VM

An always-on sandbox at a stable HTTPS address. It costs **$0** on Oracle's Always Free tier (Ampere ARM, up to 4
cores and 24 GB RAM, with a persistent disk). The VM pulls images from ghcr.io, so CI needs no secrets or SSH
access to it. The Oracle VM kit is a release artifact that contains the Compose file and setup assets.

**One-time setup (VM owner):**

1. Create an Oracle Cloud account. A card is used for identity verification only, and Always Free resources are
   not charged.
2. Create the instance:
   - **Compute → Instances → Create.**
   - Image: **Ubuntu 24.04**. Shape: **VM.Standard.A1.Flex** with 4 OCPU and 24 GB (2 OCPU and 12 GB also work).
   - Add your SSH key.
   - If the region reports "out of capacity", retry later or pick another availability domain.
3. Open the web ports in the subnet: **Networking → VCN → Security List → Add Ingress Rules**, source `0.0.0.0/0`,
   TCP ports `80` and `443`.
4. SSH in and run:

   ```bash
   git clone --depth 1 https://github.com/asinzuar/Agentic-Talent-Screening-Platform.git
   sudo bash Agentic-Talent-Screening-Platform/deploy/oracle/setup.sh   # or: --domain ats.example.org
   ```

   The script installs Docker, opens 80/443 in the VM's firewall and installs `/opt/ats`. That holds the compose
   file with the platform and Caddy for automatic HTTPS, plus a `.env` with a generated sign-in token. It
   then starts everything. With no `--domain`, the site is `https://<ip-with-dashes>.sslip.io`, a free DNS name
   for the VM's IP.
5. Add the OpenRouter key: `sudo nano /opt/ats/.env` (`OPENROUTER_API_KEY=...`), then
   `sudo systemctl start ats-update`. Read the sign-in token with
   `sudo sed -n 's/^ATS_WORKFLOW_TOKENS=//p' /opt/ats/.env`.

**Deployment:** `ats-update.timer` checks ghcr.io every 5 minutes and restarts the platform when a newer image is
published. `ATS_VERSION` in `/opt/ats/.env` selects what the sandbox runs:
- `edge`: every merge to main (the default)
- `latest`: releases only
- an exact version such as `0.2.0`: a pin

Jobs and logs survive updates in `/opt/ats/data`.

**Care:**
- The sandbox runs with `ATS_ENVIRONMENT=production`: it refuses to start without sign-in tokens, and every API
  call needs one.
- Share the token only with the team. Resumes are candidates' personal data, so use synthetic resumes in the
  sandbox until the team's data-handling policy is settled.
- Oracle may reclaim an Always Free instance that stays almost idle for 7 days. Upgrading the account to
  Pay-As-You-Go (still $0 within Always Free limits) prevents that.

## Other hosts

The image runs on any host. It listens on `$PORT` (default 8000), keeps its state under `/app/.ats` (mount a
persistent volume there) and reports health at `/health`.
