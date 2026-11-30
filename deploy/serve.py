"""Production entry point: the FastAPI app plus the built React workspace on one origin.

The app itself (``agentic_talent_screener.api.app``) serves only ``/health`` and ``/api/v1``. In a deployment the
frontend's ``dist/`` is served from the same origin, so the browser's ``/api`` calls reach FastAPI with no proxy
and no CORS. Any non-API path that is not a file falls back to ``index.html`` so client routes such as
``/jobs/<id>`` load the app.

Run: ``uvicorn --factory deploy.serve:build_app --host 0.0.0.0 --port 8000`` (``ATS_FRONTEND_DIST`` overrides the
dist folder). A factory, so importing this module has no side effects.
"""

from __future__ import annotations

import os
from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles

from agentic_talent_screener.api.app import create_app
from agentic_talent_screener.api.config import Settings

API_PREFIXES = ("api/", "health")


class SpaStaticFiles(StaticFiles):
    """Static files with an ``index.html`` fallback for client-side routes (never for API paths)."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            # Starlette hands over an OS-normalised path (backslashes on Windows).
            if exc.status_code != 404 or path.replace("\\", "/").startswith(API_PREFIXES):
                raise
            return await super().get_response("index.html", scope)


def build_app(dist: Path | None = None, settings: Settings | None = None):
    app = create_app(settings)
    dist = dist or Path(os.environ.get("ATS_FRONTEND_DIST", "frontend/dist"))
    if (dist / "index.html").is_file():
        # Mounted last: /health and /api/v1 routes are matched first.
        app.mount("/", SpaStaticFiles(directory=dist, html=True), name="frontend")
    return app
