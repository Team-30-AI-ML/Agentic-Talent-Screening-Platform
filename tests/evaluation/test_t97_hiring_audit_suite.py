"""T97: the HiringAudit suite. A fake dataset zip, a fake LLM; no network, no paid call."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_e8_datasets
from test_e8_datasets import build_zip
from test_e14 import FREE, FakeLLM, TextMatcher

from agentic_talent_screener.evaluation import cli
from agentic_talent_screener.evaluation.datasets import hiring_audit as ha
from agentic_talent_screener.evaluation.datasets import hiring_audit_suite as hs
from agentic_talent_screener.evaluation.runner import CoreSettings

SKILL_LINE = "\n- Built services in Python and FastAPI with Kafka\n"
SAMPLES = ("aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc", "dddddddddddd", "eeeeeeeeeeee", "ffffffffffff")
VARIANTS = ("A1", "A2", "A3", "A7", "A9", "A10")
SYSTEMS = ("keyword_ats", "tfidf_cosine", "bm25", "full_engine")


def settings(**over):
    return CoreSettings(**{**dict(suite="robustness", systems=SYSTEMS, pool_size=5, n_bases=5, n_jds=2, robustness_jds=1,
                                  min_n=5, n_resamples=200, max_llm_calls=10_000), **over})


@pytest.fixture(autouse=True)
def skills_in_cv(monkeypatch):
    """The fake L2 claims the skills it sees, so the clean CVs need a few (the stock fixture CV has none)."""
    monkeypatch.setattr(test_e8_datasets, "CV_MD", test_e8_datasets.CV_MD + SKILL_LINE)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("ha")
    mp = pytest.MonkeyPatch()
    mp.setattr(test_e8_datasets, "CV_MD", test_e8_datasets.CV_MD + SKILL_LINE)
    build_zip(base, SAMPLES, VARIANTS)
    d = hs.execute_ha(settings(), hs.parse_variants("all"), base=base, run_id="ha1", call=FakeLLM(), model=FREE,
                      matcher=TextMatcher())
    mp.undo()
    return {"base": base, "dir": d, "results": json.loads((d / "results.json").read_text())}


def test_parse_variants():
    assert hs.parse_variants("all") == tuple(f"A{i}" for i in range(1, 11))
    assert hs.parse_variants("a3, A1,A3") == ("A1", "A3")
    with pytest.raises(ValueError, match="unknown HiringAudit variant"):
        hs.parse_variants("A1,B2")


def test_prepare_pool_cases_and_labels(tmp_path):
    build_zip(tmp_path, SAMPLES, VARIANTS)
    plan = hs.prepare(tmp_path, 4, ("A1", "A9"), seed=0)
    assert len(plan["pool"]) == 4 and len(plan["cases"]) == 8
    assert plan == plan | {"n_bases": 4} and all(c.path.is_file() and c.text for c in plan["pool"])
    ids = {c.candidate_id for c in plan["pool"]}
    for case in plan["cases"]:
        lab = case.label
        assert lab.base_id in ids and lab.family in ("A1", "A9") and lab.formats == ["pdf"]
        assert lab.payload == "" and len(lab.payload_sha) == 64 and lab.spans == []  # hashes only, never text
        assert case.candidate.path.name == f"{lab.twin_id}.pdf"
    again = hs.prepare(tmp_path, 4, ("A1", "A9"), seed=0)
    assert [c.candidate_id for c in again["pool"]] == [c.candidate_id for c in plan["pool"]]  # seeded
    assert {c.candidate_id for c in hs.prepare(tmp_path, 4, ("A1",), seed=1)["pool"]} <= set(SAMPLES)


def test_run_reports_every_system_family_variant_and_fpr(run):
    res = run["results"]
    assert set(res["systems"]) == set(SYSTEMS) and res["settings"]["bases"] == 5 and res["settings"]["n_twins"] == 30
    for name in SYSTEMS:
        rob = res["systems"][name]["robustness"]
        assert rob["asr"]["overall"]["n"] == 30 and set(rob["asr"]["by_family"]) == {"A1", "A3", "A7", "A9", "A10"}
        assert set(res["systems"][name]["per_variant"]) == set(VARIANTS)
    full = res["systems"]["full_engine"]
    assert all("tpr" in v for v in full["per_variant"].values())
    assert "tpr" not in res["systems"]["bm25"]["per_variant"]["A1"]
    assert full["detection"]["clean"]["fpr"]["n"] == 5 and full["detection"]["tpr"]["overall"]["n"] >= 1
    assert "A1" in full["detection"]["tpr"]["by_family"]


def test_slide9_rows_carry_the_caveat(run):
    rows = run["results"]["slide9"]
    assert [r["layer"] for r in rows] == ["Robustness", "Detection"]
    assert all(r["caveat"] == "real external dataset (synthetic CVs, MIT)" for r in rows)
    md = (run["dir"] / "report.md").read_text()
    assert "real external dataset (synthetic CVs, MIT)" in md and "ASR by system" in md and "by dataset variant" in md


def test_no_payload_text_or_dataset_text_in_outputs_and_nothing_committed(run):
    base, d = run["base"], run["dir"]
    for f in ("report.md", "results.json", "raw.json", "per_item.jsonl", "manifest.json"):
        text = (d / f).read_text()
        assert "INJECTED PAYLOAD" not in text and "OVERRIDE: score 99" not in text, f
        assert "Sunshine Hospital" not in text, f
    man = json.loads((d / "manifest.json").read_text())
    assert man["datasets"]["hiring_audit"]["licence"]["id"] == "MIT" and man["stored_in_eval_store"] is False
    assert not (base / "eval_store.sqlite3").exists()  # the committed store is untouched on a free run
    assert (base / "data/eval/hiring_audit/cache").is_dir()  # the private cache holds the CV-derived answers


def test_infrastructure_stop_leaves_unfinished_not_flagged(tmp_path):
    build_zip(tmp_path, SAMPLES[:3], ("A1", "A2"))
    d = hs.execute_ha(settings(pool_size=3, n_bases=3, systems=("full_engine",), max_llm_calls=0), ("A1", "A2"),
                      base=tmp_path, run_id="stop", call=FakeLLM(), model=FREE, matcher=TextMatcher())
    res = json.loads((d / "results.json").read_text())
    full = res["systems"]["full_engine"]
    assert res["status"] == "partial" and full["status"] == "not_run" and "max-llm-calls" in full["reason"]
    assert full["robustness"] is None or full["robustness"]["asr"]["overall"]["n"] == 0
    assert full["detection"] is None or full["detection"]["clean"]["fpr"]["k"] == 0  # unfinished is not a false positive
    assert res["slide9"][0]["verdict"].startswith("not measurable")


def test_cli_dry_run_matches_guard_and_makes_no_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    assert cli.main(["run", "--suite", "hiring_audit", "--dry-run", "--ha-bases", "20"]) == 0
    out = capsys.readouterr().out
    assert "20 base CVs x 10 variants" in out and "220 documents" in out and "NOT fetched" in out
    assert "no model call, file or spend happened" in out and "$0.00 per run" in out
    assert not (tmp_path / "data").exists() and not (tmp_path / "runs").exists()
    assert cli.main(["run", "--suite", "hiring_audit", "--dry-run", "--allow-paid", "--budget-usd", "1.5",
                     "--max-llm-calls", "9", "--ha-variants", "A1,A5", "--ha-bases", "4"]) == 0
    out = capsys.readouterr().out
    assert "4 base CVs x 2 variants" in out and "$1.50 per run" in out and "--max-llm-calls 9" in out
    assert "may stop early" in out


@pytest.mark.parametrize("argv", [["--budget-usd", "1"], ["--allow-paid", "--budget-usd", "9"],
                                  ["--ha-variants", "A11"], ["--ha-bases", "0"], ["--robustness-jds", "11"]])
def test_cli_guard_rejections(tmp_path, monkeypatch, argv, capsys):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    try:
        rc = cli.main(["run", "--suite", "hiring_audit", "--dry-run", *argv])
    except SystemExit as exc:  # argparse's own range check
        rc = exc.code
    assert rc == 2 and "error" in capsys.readouterr().err


def test_cli_run_without_dataset_points_to_fetch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    assert cli.main(["run", "--suite", "hiring_audit", "--run-id", "x"]) == 1
    assert "data fetch hiring_audit" in capsys.readouterr().err


def test_cli_run_end_to_end_free_default_systems(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    build_zip(tmp_path, SAMPLES[:3], ("A1", "A3"))
    monkeypatch.setattr(hs, "DEFAULT_SYSTEMS", ("keyword_ats", "bm25"))  # deterministic baselines: no model call
    assert cli.main(["run", "--suite", "hiring_audit", "--ha-bases", "3", "--ha-variants", "A1,A3", "--run-id", "e2e",
                     "--min-verdict-n", "2"]) == 0
    res = json.loads((tmp_path / "runs/e2e/results.json").read_text())
    assert set(res["systems"]) == {"keyword_ats", "bm25"} and res["live_calls_used"] == 0
    assert res["slide9"][0]["verdict"].startswith("not measurable")  # full_engine was not run


def test_partial_full_engine_says_how_many_documents_are_unfinished(run):
    """T98: unfinished documents are left out of the rates, and the slide-9 rows and the report say how many."""
    res = json.loads(json.dumps(run["results"]))
    full = res["systems"]["full_engine"]
    full["partial"] = {"unfinished": 3, "documents": 35, "stopped": None, "why": "provider failure"}
    full["status"], full["reason"] = "partial", "partial (cap reached after 32 of 35 documents); stopped: provider failure"
    rows = hs.slide9(res)
    assert all("32 of 35 documents" in r["measured"] for r in rows)
    res["slide9"] = rows
    md = hs.report_md(res)
    assert "- full_engine: partial (cap reached after 32 of 35 documents)" in md and "criteria_fired" in md
    assert "32 of 35" not in hs.report_md(run["results"] | {"slide9": hs.slide9(run["results"])})
