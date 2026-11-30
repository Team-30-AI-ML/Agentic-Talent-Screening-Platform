"""Test isolation for the evaluation suite.

The repo-root ``eval_store.sqlite3`` is committed: real runs append ledger rows to it, and teammates clone it.
Tests must never write it, nor ``runs/`` or ``data/eval/`` under the repo root.

* ``isolated_project_root`` (autouse): every CLI path that resolves the project root (``cli._project_root``)
  gets a fresh temporary directory instead. A test that needs a specific root still patches it itself.
* ``committed_store_is_untouched`` (session, autouse): fingerprints the committed store before the session and
  fails the run if any test changed it, so a regression is caught here instead of in a later commit.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agentic_talent_screener.evaluation import cli
from agentic_talent_screener.evaluation.store import STORE_FILE, repo_root


def _fingerprint(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@pytest.fixture(scope="session", autouse=True)
def committed_store_is_untouched():
    path = repo_root() / STORE_FILE
    before = _fingerprint(path)
    yield
    after = _fingerprint(path)
    assert after == before, (
        f"a test modified the committed {path.name}. Point that test at a tmp_path root, then restore the file "
        f"with `git checkout -- {path.name}`.")


@pytest.fixture(autouse=True)
def isolated_project_root(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path_factory.mktemp("project-root")
    monkeypatch.setattr(cli, "_project_root", lambda: root)
    return root
