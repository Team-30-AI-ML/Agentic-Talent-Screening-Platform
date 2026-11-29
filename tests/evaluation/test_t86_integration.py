"""T86: the M2 branches (t79, t78, t80, t83, t81, t85) merged into one evaluation layer."""

from __future__ import annotations

import sqlite3

import pytest

from agentic_talent_screener.evaluation import budget as B
from agentic_talent_screener.evaluation import cli
from agentic_talent_screener.evaluation.store import SCHEMA_VERSION, EvalStore


def test_every_branchs_suite_and_command_is_registered():
    p = cli.build_parser()
    for suite in ("core", "claims", "fairness", "injections", "attacker"):
        assert suite in cli.SUITE_CHOICES, suite
    sub = next(a for a in p._actions if a.dest == "command")
    for command in ("data", "twins", "run", "report", "compare", "store", "phase-open", "audit", "grades"):
        assert command in sub.choices, command


def test_store_merge_and_scan_cover_every_table_in_the_schema(tmp_path):
    with EvalStore.for_root(tmp_path / "a") as a, EvalStore.for_root(tmp_path / "b") as b:
        assert a.schema_version == SCHEMA_VERSION == 3
        tables = {r[0] for r in a.conn.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                               "AND name NOT LIKE 'sqlite_%'")}
        assert "human_grades" in tables
        added = a.merge_from(b.path)
        assert set(added) == tables  # a table that merge ignores would silently lose rows
        assert set(a._SCAN_COLUMNS) == tables  # and every table's text is scanned for key shapes


def test_a_store_at_the_old_schema_migrates_in_place_to_v3(tmp_path):
    p = tmp_path / "old.sqlite3"
    with EvalStore(p) as s:
        s.conn.execute("DROP TABLE human_grades")
        s.conn.execute("PRAGMA user_version=2")
    with EvalStore(p) as s:
        assert s.schema_version == 3 and s.human_grades() == []
    assert sqlite3.connect(p).execute("PRAGMA user_version").fetchone()[0] == 3


def test_the_phase_cap_is_four_dollars_everywhere_it_is_shown():
    assert B.PHASE_CAP_USD == 4.00
    import pathlib

    root = pathlib.Path(cli.__file__).parent
    for doc in ("EFFICIENCY.md", "STORE.md"):
        text = (root / doc).read_text(encoding="utf-8")
        assert "$1.50" not in text and "$3.00" not in text, doc


def test_the_embedding_baseline_stops_cleanly_offline_in_the_multi_jd_robustness_path(tmp_path):
    """t79's multi-JD loop scored the clean pool outside its infrastructure handler: an uncached embedding aborted the
    whole run instead of reading 'not run: embedding not cached'."""
    from agentic_talent_screener.evaluation import runner
    from agentic_talent_screener.evaluation.systems import EmbeddingNotCached

    class Sut:
        def score(self, *a, **k):
            raise EmbeddingNotCached()

    rec = {"errors": {}}
    refusals: dict[str, str] = {}
    out = runner._paired_over_jds("embedding", Sut(), [], [{"jd": object(), "cases": []}], None, rec, refusals, {})
    assert out is None and rec["errors"]["robustness"] == "embedding not cached"
