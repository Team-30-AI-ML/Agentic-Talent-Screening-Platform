"""The deployment launcher: API and built React workspace on one origin (deploy/serve.py)."""

from pathlib import Path

from fastapi.testclient import TestClient

from agentic_talent_screener.api.config import Settings
from deploy.serve import build_app


def make_client(tmp_path: Path, with_dist: bool = True) -> TestClient:
    dist = tmp_path / "dist"
    if with_dist:
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
        (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    settings = Settings(workflow_db=tmp_path / "wf.sqlite3", log_dir=tmp_path / "logs")
    return TestClient(build_app(dist, settings))


def test_api_and_workspace_share_one_origin(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/health").json()["status"] == "ok"
    assert "id=root" in client.get("/").text
    assert client.get("/assets/app.js").text == "console.log(1)"


def test_client_routes_fall_back_to_index_but_api_paths_never_do(tmp_path):
    client = make_client(tmp_path)
    assert "id=root" in client.get("/jobs/some-job/rankings").text
    assert client.get("/api/v1/jobs").status_code == 401  # the real API answered, not index.html
    missing = client.get("/api/v1/no-such-route")
    assert missing.status_code == 404 and "id=root" not in missing.text


def test_without_a_built_workspace_only_the_api_is_served(tmp_path):
    client = make_client(tmp_path, with_dist=False)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 404
