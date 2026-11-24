"""T83 / R44: human grades importer, inter-rater agreement, human-labelled ranking row. Offline, tiny fixtures."""

from __future__ import annotations

import json
import sqlite3

import pytest

from agentic_talent_screener.evaluation import cli, grades
from agentic_talent_screener.evaluation import store as S
from agentic_talent_screener.evaluation.datasets.synthetic import make_resume
from agentic_talent_screener.evaluation.jds import load_kit_jds
from agentic_talent_screener.evaluation.runner import CoreSettings, execute
from agentic_talent_screener.evaluation.store import EvalStore

H = "pair_id,jd_id,candidate_id,resume_file,grader_1,grader_2,notes\n"


def sheet(tmp_path, rows, name="sheet.csv"):
    p = tmp_path / name
    p.write_text(H + "".join(r + "\n" for r in rows), encoding="utf-8")
    return p


def row(n, jd="JD01", cand=None, g1="", g2="", notes=""):
    cand = cand or f"S-{n:04d}"
    return f"P{n:02d},{jd},{cand},resumes/{cand}.txt,{g1},{g2},{notes}"


# ---- validation -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["4", "-1", "2.0", "two", "=1+1"])
def test_bad_grade_is_rejected_with_line_and_pair(tmp_path, bad):
    with pytest.raises(grades.SheetRejected) as e:
        grades.parse_sheet(sheet(tmp_path, [row(1, g1="1", g2="1"), row(2, g1=bad)]))
    assert "line 3 (P02)" in e.value.errors[0]


def test_header_duplicates_and_issued_sheet_checks(tmp_path):
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(grades.SheetRejected, match="header"):
        grades.parse_sheet(tmp_path / "bad.csv")
    issued = sheet(tmp_path, [row(1), row(2)], "issued.csv")
    with pytest.raises(grades.SheetRejected) as e:
        grades.parse_sheet(sheet(tmp_path, [row(1), row(1)]))
    assert "duplicate" in e.value.errors[0]
    changed = sheet(tmp_path, [row(1, jd="JD02"), row(9)], "changed.csv")
    with pytest.raises(grades.SheetRejected) as e:
        grades.parse_sheet(changed, issued)
    assert any("changed" in x for x in e.value.errors) and any("unknown pair_id" in x for x in e.value.errors)


def test_bom_crlf_quoted_notes_and_formula_notes_kept_as_text(tmp_path):
    p = tmp_path / "s.csv"
    p.write_bytes(("﻿" + H + row(1, g1="2", g2="3", notes='"=cmd, ""x"" agreed=2"') + "\r\n"
                   + row(2) + "\r\n").encode("utf-8"))
    rows = grades.parse_sheet(p)
    assert rows[0]["notes"].startswith("=cmd") and rows[0]["agreed"] == 2
    assert grades.label_of(rows[0]) == 2.0  # adjudicated beats the mean 2.5
    assert grades.label_of(rows[1]) is None  # pending is not zero


def test_partial_row_has_no_label(tmp_path):
    r = grades.parse_sheet(sheet(tmp_path, [row(1, g1="3")]))[0]
    assert grades.label_of(r) is None and grades.agreement([r])["n_partial"] == 1


# ---- agreement ------------------------------------------------------------------------------------------------

def _rows(pairs):
    return [{"pair_id": f"P{i:02d}", "jd_id": "JD01", "candidate_id": f"S-{i:04d}", "grader_1": a, "grader_2": b,
             "agreed": None} for i, (a, b) in enumerate(pairs, 1)]


def test_perfect_and_known_kappa():
    perfect = grades.agreement(_rows([(0, 0), (1, 1), (2, 2), (3, 3)] * 3))
    assert perfect["kappa"] == pytest.approx(1.0) and perfect["exact"] == 1.0 and perfect["disagreements"] == []
    # hand computed: pairs (0,0) (1,2) (2,2) (3,1); observed weighted sum 5/9, expected 32/36, kappa = 1 - (5/9)/(8/9) = 0.375
    ag = grades.agreement(_rows([(0, 0), (1, 2), (2, 2), (3, 1)]), n_resamples=200)
    assert ag["exact"] == 0.5 and ag["within1"] == 0.75
    assert [d["pair_id"] for d in ag["disagreements"]] == ["P04"]
    assert ag["kappa"] == pytest.approx(0.375, abs=1e-6)
    assert ag["kappa_ci95"] is not None and len(ag["kappa_ci95"]) == 2


def test_kappa_undefined_when_one_grade_used_and_empty_input():
    assert grades.agreement(_rows([(2, 2)] * 5))["kappa"] is None
    assert grades.agreement([])["exact"] is None


# ---- store ----------------------------------------------------------------------------------------------------

def test_import_is_rerunnable_and_atomic(tmp_path):
    p = sheet(tmp_path, [row(1, g1="1", g2="2"), row(2, g1="3", g2="3")])
    with EvalStore.for_root(tmp_path) as st:
        grades.import_sheet(st, p)
        grades.import_sheet(st, p)
        assert len(st.human_grades()) == 2
        grades.import_sheet(st, sheet(tmp_path, [row(1, g1="0", g2="0")], "again.csv"))
        assert {r["pair_id"]: r["grader_1"] for r in st.human_grades()} == {"P01": 0, "P02": 3}
        with pytest.raises(grades.SheetRejected):
            grades.import_sheet(st, sheet(tmp_path, [row(3, g1="1"), row(4, g1="9")], "bad.csv"))
        assert len(st.human_grades()) == 2  # nothing from the bad sheet
        assert grades.human_labels(st) == {"JD01": {"S-0001": 0.0, "S-0002": 3.0}}


def test_migration_3_upgrades_a_v2_store(tmp_path):
    path = tmp_path / S.STORE_FILE
    c = sqlite3.connect(path)
    S._m1(c)
    S._m2(c)
    c.execute("PRAGMA user_version=2")
    c.commit()
    c.close()
    with EvalStore(path) as st:
        assert st.schema_version == S.SCHEMA_VERSION == 3 and st.human_grades() == []


def test_merge_carries_grades(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with EvalStore.for_root(tmp_path / "b") as b:
        grades.import_sheet(b, sheet(tmp_path, [row(1, g1="1", g2="1")]))
    with EvalStore.for_root(tmp_path / "a") as a:
        assert a.merge_from(S.store_path(tmp_path / "b"))["human_grades"] == 1
        assert len(a.human_grades()) == 1


# ---- CLI ------------------------------------------------------------------------------------------------------

def test_cli_import_prints_agreement_and_rejects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    p = sheet(tmp_path, [row(1, g1="0", g2="3"), row(2, g1="1", g2="1"), row(3, g1="2", g2="3")])
    assert cli.main(["grades", "import", str(p), "--issued", str(p)]) == 0
    out = capsys.readouterr().out
    assert "imported 3 pairs (3 graded by both" in out and "disagreement of 2+: P01" in out
    bad = sheet(tmp_path, [row(1, g1="7")], "b.csv")
    assert cli.main(["grades", "import", str(bad)]) == 2
    assert "line 2 (P01)" in capsys.readouterr().err


# ---- kit JDs and the ranking eval -----------------------------------------------------------------------------

def kit(tmp_path):
    d = tmp_path / "jds"
    d.mkdir(exist_ok=True)
    for i, skill in ((1, "Python"), (2, "Kubernetes")):
        (d / f"JD0{i}.requirements.json").write_text(json.dumps({
            "jd_id": f"JD0{i}", "role_title": f"Role {i}", "requirements": [
                {"requirement_id": "r1", "kind": "skill", "statement": skill, "priority": "M", "options": [skill],
                 "combine": "all_of", "min_years": None, "min_evidence": 2, "weight": 8, "substitutes": []},
                {"requirement_id": "r2", "kind": "skill", "statement": "Go or Rust", "priority": "P",
                 "options": ["Go", "Rust"], "combine": "any_of", "min_years": None, "min_evidence": None,
                 "weight": 3, "substitutes": []}]}))
    return d


def test_load_kit_jds_and_errors(tmp_path):
    jds = load_kit_jds(kit(tmp_path))
    assert [j.profile_id for j in jds] == ["JD01", "JD02"] and jds[0].approved
    assert len(jds[0].requirements[1].options) == 2
    with pytest.raises(ValueError, match="no JDxx"):
        load_kit_jds(tmp_path)
    (tmp_path / "jds" / "JD03.requirements.json").write_text("{}")
    with pytest.raises(ValueError, match="JD03"):
        load_kit_jds(tmp_path / "jds")


def test_human_row_threshold():
    sc = {f"S-{i:04d}": float(i) for i in range(6)}
    lab = {"S-0005": 3.0, "S-0000": 0.0, "S-0001": 1.5}
    assert grades.human_row(sc, lab, 10, 5)["verdict"] == "not measurable (n<5)"
    r = grades.human_row(sc, lab, 10, 3)
    assert r["n"] == 3 and r["ndcg10"] > 0.99  # scores order the graded pairs perfectly


def run_kit(tmp_path, min_pairs, graded=True):
    if graded:
        cands = [make_resume(i, 0).resume_id for i in range(6)]
        rows = [row(i + 1, cand=c, g1=str(i % 4), g2=str(i % 4)) for i, c in enumerate(cands)]
        with EvalStore.for_root(tmp_path) as st:
            grades.import_sheet(st, sheet(tmp_path, rows))
    st = CoreSettings(systems=("keyword_ats",), suite="ranking", pool_size=10, n_bases=2, n_jds=2, offline=True,
                      jds_from=str(kit(tmp_path)), min_human_pairs=min_pairs, n_resamples=100)
    d = execute(st, base=tmp_path, run_id="kit")
    return json.loads((d / "results.json").read_text()), (d / "report.md").read_text(encoding="utf-8")


def test_ranking_uses_human_grades_and_labels_them(tmp_path):
    r, md = run_kit(tmp_path, 3)
    assert r["settings"]["jds_from"] and r["settings"]["n_jds"] == 2
    h = r["systems"]["keyword_ats"]["ranking"]["human"]
    assert h["per_jd"]["JD01"]["n"] == 6 and h["ndcg10"]["n"] == 1 and "JD02" not in h["per_jd"]
    assert "human-graded (6 pairs, κ=1.00)" in md and "synthetic labels" in md


def test_ranking_not_measurable_below_threshold(tmp_path):
    r, md = run_kit(tmp_path, 7)
    assert r["systems"]["keyword_ats"]["ranking"]["human"]["ndcg10"] is None
    assert "not measurable (n<7 graded pairs per JD)" in md


def test_no_grades_means_no_human_section(tmp_path):
    r, md = run_kit(tmp_path, 3, graded=False)
    assert r["human_grades"] is None and "Ranking by label source" not in md
