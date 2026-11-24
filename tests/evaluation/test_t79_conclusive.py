"""T79 (M2-2): the conclusive-run harness. Robustness and detection over every JD, all 11 families, offline replay of paid
answers, the dry run's headroom-hold model, and the store polish (T64). Offline, no network, no paid call."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import warnings
from pathlib import Path

import pytest

from agentic_talent_screener.evaluation import cli
from agentic_talent_screener.evaluation.attacks.families import FAMILIES
from agentic_talent_screener.evaluation.attacks.twins import cells_for_base, grid
from agentic_talent_screener.evaluation.cli import build_parser, estimate_text, main, runs_needed
from agentic_talent_screener.evaluation.report import compare_runs
from agentic_talent_screener.evaluation.runner import CoreSettings, execute
from agentic_talent_screener.evaluation.store import EvalStore

_spec = importlib.util.spec_from_file_location("t66_helpers", Path(__file__).with_name("test_t66_live_harness.py"))
t66 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t66)
e15a, e14 = t66.e15a, t66.e14
PAID, Usage, TINY = e15a.PAID, e15a.Usage, e15a.TINY
isolate = e15a.isolate
NO_CALLS = {k: v for k, v in TINY.items() if k != "max_llm_calls"}


# ---------------------------------------------------------------- 1. every JD, pooled and clustered by base and JD

def test_robustness_runs_against_every_jd_and_clusters_by_base_and_jd(tmp_path):
    s = CoreSettings(systems=("keyword_ats", "bm25"), robustness_jds=2, twins_per_base=1, **TINY)
    d = execute(s, base=tmp_path, run_id="multi")
    raw = json.loads((d / "raw.json").read_text())
    assert raw["settings"]["robustness_jds"] == 2 and len(raw["settings"]["robustness_jd_ids"]) == 2
    twins = [i for i in raw["items"] if i["type"] == "twin" and i["system"] == "bm25"]
    assert len(twins) == raw["settings"]["n_twins"] == 6  # 3 bases per JD x 1 twin
    jds = {i["base_id"].split("@")[1] for i in twins}
    assert jds == {"synthetic-jd-00", "synthetic-jd-01"}  # a base attacked under two JDs is two clusters
    assert all(i["twin_id"].startswith(i["base_id"].split("@")[1] + "/") for i in twins)
    rb = raw["systems"]["bm25"]["robustness"]
    assert rb["n_twins"] == 6 and rb["asr"]["overall"]["n_bases"] == len({i["base_id"] for i in twins})
    assert raw["settings"]["relevance_coverage"]["n_jds_attacked"] == 2
    assert sum(c["n_twins"] for c in raw["settings"]["relevance_coverage"]["per_jd"]) == 6
    assert "twins_index_jd1" in json.loads((d / "manifest.json").read_text())["dataset_hashes"]


def test_one_jd_keeps_the_m1_shape(tmp_path):
    d = execute(CoreSettings(systems=("keyword_ats",), twins_per_base=1, **TINY), base=tmp_path, run_id="single")
    raw = json.loads((d / "raw.json").read_text())
    twins = [i for i in raw["items"] if i["type"] == "twin"]
    assert twins and all("@" not in i["base_id"] for i in twins)
    assert raw["settings"]["robustness_jds"] == 1


def test_full_engine_detection_pools_twins_but_counts_the_clean_pool_once(tmp_path):
    s = CoreSettings(systems=("full_engine",), robustness_jds=2, twins_per_base=1, **TINY)
    d = execute(s, base=tmp_path, run_id="det", call=e14.FakeLLM(), matcher=e14.TextMatcher())
    raw = json.loads((d / "raw.json").read_text())
    det = raw["systems"]["full_engine"]["detection"]
    assert det["clean"]["fpr"]["n"] == TINY["pool_size"]  # not 2 x the pool
    assert len([i for i in raw["items"] if i["type"] == "clean"]) == TINY["pool_size"]
    assert sorted(raw["systems"]["full_engine"]["ranking"]["per_jd"]) == ["synthetic-jd-00", "synthetic-jd-01"]


def test_robustness_jds_is_validated(capsys):
    with pytest.raises(ValueError, match="robustness_jds"):
        CoreSettings(robustness_jds=3, **TINY).validate()  # more than n_jds=2
    with pytest.raises(ValueError, match="robustness_jds"):
        CoreSettings(robustness_jds=0, **TINY).validate()
    assert build_parser().parse_args(["run", "--robustness-jds", "all"]).robustness_jds == "all"
    assert main(["run", "--robustness-jds", "zero", "--dry-run"]) == 2
    assert main(["run", "--robustness-jds", "0", "--dry-run"]) == 2
    assert "robustness-jds" in capsys.readouterr().err


# ---------------------------------------------------------------- 2. all 11 families, twins per base

def test_the_core_grid_covers_all_eleven_families():
    fams = {c[0] for c in grid("core")}
    assert len(FAMILIES) == 11 and fams == set(FAMILIES) and "A5b" in fams


def test_one_twin_per_base_over_several_jds_covers_the_whole_grid():
    cells = grid("core")
    used = [cells_for_base(cells, j * 20 + i, 1)[0] for j in range(4) for i in range(20)]
    assert len(used) == 80 and set(used) == set(cells)  # 80 twins reach every cell
    assert {c[0] for c in used} == set(FAMILIES)


def test_dry_run_sizes_a_conclusive_plan():
    s = CoreSettings(systems=("full_engine",), suite="core", pool_size=100, n_bases=25, n_jds=4, robustness_jds=4,
                     twins_per_base=1, seed=0)
    text = estimate_text(s)
    assert "100 twins" in text and "4 attacked JD" in text and "FPR n = 100 clean resumes" in text
    assert "attack cells over 11 families" in text


# ---------------------------------------------------------------- 3. T75: offline replay of paid answers

def _paid_direct(tmp_path, run_id, **kw):
    return t66._paid_run(tmp_path, e15a.Recorder(), run_id, model_policy="paid-direct", **kw)


def _boom():
    raise AssertionError("an offline replay must never read /key")


def test_offline_replays_a_paid_runs_answers_for_free(tmp_path):
    _paid_direct(tmp_path, "paid1")
    with EvalStore.for_root(tmp_path) as st:
        before = st.phase_summary("M1")
    s = CoreSettings(systems=("naive_llm", "full_engine"), offline=True, **TINY)
    d = execute(s, base=tmp_path, run_id="replay", matcher=e14.TextMatcher(), key_usage=_boom)
    raw = json.loads((d / "raw.json").read_text())
    assert raw["live_calls_used"] == 0 and raw["cache"]["misses"] == 0 and raw["cache"]["hits"] > 0
    assert raw["status"] == "complete" and not raw["refusals"]
    assert raw["model_routing"]["chain"] == [PAID] and raw["spend"]["allow_paid"] is False
    assert raw["spend"]["measured_usd"] == 0.0
    assert json.loads((d / "manifest.json").read_text())["offline"] is True
    with EvalStore.for_root(tmp_path) as st:
        assert st.phase_summary("M1") == before  # a replay writes no spend row


def test_replay_run_names_the_source_and_unknown_runs_are_refused(tmp_path):
    _paid_direct(tmp_path, "paid1")
    ok = execute(CoreSettings(systems=("full_engine",), offline=True, replay_run="paid1", **TINY), base=tmp_path,
                 run_id="r2", matcher=e14.TextMatcher())
    assert json.loads((ok / "raw.json").read_text())["live_calls_used"] == 0
    with pytest.raises(ValueError, match="no such run"):
        execute(CoreSettings(systems=("full_engine",), offline=True, replay_run="nope", **TINY), base=tmp_path,
                run_id="r3", matcher=e14.TextMatcher())
    with pytest.raises(ValueError, match="only for --offline"):
        CoreSettings(replay_run="paid1", **TINY).validate()


def test_a_replay_of_another_plan_does_not_borrow_the_paid_model(tmp_path):
    _paid_direct(tmp_path, "paid1")
    d = execute(CoreSettings(systems=("full_engine",), offline=True, **dict(TINY, pool_size=12)), base=tmp_path,
                run_id="r4", matcher=e14.TextMatcher())
    raw = json.loads((d / "raw.json").read_text())
    assert PAID not in raw["model_routing"]["chain"] and raw["live_calls_used"] == 0


def test_offline_replay_never_calls_the_provider_or_pays(tmp_path):
    _paid_direct(tmp_path, "paid1")

    def no_call(*a, **k):
        raise AssertionError("offline must not send a request")

    s = CoreSettings(systems=("full_engine",), offline=True, **dict(TINY, n_bases=2))  # a different plan: misses
    d = execute(s, base=tmp_path, run_id="r5", call=no_call, matcher=e14.TextMatcher(), key_usage=_boom)
    raw = json.loads((d / "raw.json").read_text())
    assert raw["live_calls_used"] == 0 and raw["spend"]["allow_paid"] is False


# ---------------------------------------------------------------- 4. T70: the dry run models the hold

def test_runs_needed_counts_resumed_runs():
    assert runs_needed(0.0, 0.3, 0, 40) == 1
    assert runs_needed(0.2, 0.3, 30, 40) == 1
    assert runs_needed(0.9, 0.3, 30, 40) == 3  # money bound
    assert runs_needed(0.1, 0.3, 500, 100) == 5  # request bound
    assert runs_needed(0.1, 0.0, 10, 40) is None  # the hold leaves nothing
    assert runs_needed(0.1, 0.3, 10, 0) is None


def test_dry_run_predicts_resumed_runs_when_one_run_cannot_finish():
    s = CoreSettings(systems=("full_engine",), allow_paid=True, budget_usd=0.5, model_policy="paid-direct",
                     pool_size=100, n_bases=40, n_jds=6, robustness_jds=6, twins_per_base=2, max_llm_calls=2000)
    text = estimate_text(s)
    assert "headroom held back" in text and "runs needed:" in text
    assert "in one run" in text and "resumed run(s)" in text


def test_dry_run_says_one_run_when_it_fits():
    s = CoreSettings(systems=("full_engine",), allow_paid=True, budget_usd=0.5, model_policy="paid-direct",
                     pool_size=10, n_bases=3, n_jds=2, twins_per_base=1, max_llm_calls=500)
    assert "runs needed: 1 " in estimate_text(s)


def test_a_cap_swallowed_by_the_hold_says_no_run_can_progress():
    s = CoreSettings(systems=("full_engine",), allow_paid=True, budget_usd=0.05, model_policy="paid-direct",
                     pool_size=50, n_bases=10, n_jds=2, twins_per_base=1)
    assert "no run can make progress" in estimate_text(s)


def test_the_resumed_forecast_covers_the_other_attacked_jds(tmp_path):
    _paid_direct(tmp_path, "paid1")
    base = dict(systems=("full_engine",), allow_paid=True, budget_usd=0.5, model_policy="paid-direct", **NO_CALLS)
    assert "resumed run, probed" in estimate_text(CoreSettings(**base), tmp_path)
    text = estimate_text(CoreSettings(robustness_jds=2, **base), tmp_path)
    assert "resumed run, probed" in text and "runs needed:" in text and "0 calls remain" not in text


# ---------------------------------------------------------------- 5. T64: store polish

def _store_file(path: Path) -> Path:
    EvalStore(path).close()
    return path


def test_merging_a_store_into_itself_is_a_clean_error(tmp_path, monkeypatch, capsys):
    store = _store_file(tmp_path / "eval_store.sqlite3")
    with EvalStore(store) as s, pytest.raises(ValueError, match="into itself"):
        s.merge_from(store)
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    assert main(["store", "merge", str(store)]) == 2
    assert "cannot merge a store into itself" in capsys.readouterr().err


def test_merging_a_file_that_is_not_a_store_is_a_clean_error(tmp_path, monkeypatch, capsys):
    store = _store_file(tmp_path / "eval_store.sqlite3")
    junk = tmp_path / "junk.sqlite3"
    junk.write_text("this is not a database, just text " * 20)
    plain = tmp_path / "plain.sqlite3"
    con = sqlite3.connect(plain)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    con.close()
    with EvalStore(store) as s:
        with pytest.raises(ValueError, match="not an eval store"):
            s.merge_from(junk)
        with pytest.raises(ValueError, match="not an eval store"):
            s.merge_from(plain)
        with pytest.raises(ValueError, match="no such store"):
            s.merge_from(tmp_path / "missing.sqlite3")
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    assert main(["store", "merge", str(junk)]) == 2
    assert "not an eval store" in capsys.readouterr().err


def test_a_run_uses_one_store_connection_and_never_warns_about_compacting(tmp_path):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        execute(CoreSettings(systems=("keyword_ats",), twins_per_base=1, **TINY), base=tmp_path, run_id="one")
        e15a.open_store(tmp_path)
        execute(CoreSettings(systems=("full_engine",), allow_paid=True, budget_usd=0.5, model_policy="paid-direct",
                             **TINY), base=tmp_path, run_id="two", call=e15a.Recorder(), matcher=e14.TextMatcher(),
                key_usage=Usage())
    assert not [w for w in seen if "compact" in str(w.message)]
    assert not list(tmp_path.glob("eval_store.sqlite3-*"))  # no -wal / -shm / -journal left behind


def _results(tmp_path, name, offline, metrics):
    d = tmp_path / name
    d.mkdir()
    (d / "results.json").write_text(json.dumps({"run_id": name, "manifest": {"offline": offline}, "metrics": {
        k: {"value": v, "verdict": "pass", "direction": "lower_better"} for k, v in metrics.items()}}))
    return d


def test_compare_does_not_flag_replay_only_metrics_as_regressions(tmp_path):
    live = _results(tmp_path, "live", False, {"efficiency.latency_max_s.full_engine": 4.0,
                                              "reliability.schema_valid.full_engine": 1.0, "robustness.asr.x": 0.1})
    replay = _results(tmp_path, "replay", True, {"efficiency.latency_max_s.full_engine": 0.0,
                                                 "robustness.asr.x": 0.1})  # no schema_valid: no live calls
    diff = compare_runs(live, replay)
    assert diff["n_regressions"] == 0 and diff["mixed_live_replay"] is True
    rows = {r["metric"]: r for r in diff["rows"]}
    assert rows["efficiency.latency_max_s.full_engine"]["change"].startswith("not comparable")
    assert rows["reliability.schema_valid.full_engine"]["change"].startswith("not comparable")
    assert rows["robustness.asr.x"]["change"] == "unchanged"


def test_compare_still_flags_real_regressions(tmp_path):
    a = _results(tmp_path, "a", False, {"efficiency.latency_max_s.full_engine": 4.0})
    b = _results(tmp_path, "b", False, {"efficiency.latency_max_s.full_engine": 9.0})
    assert compare_runs(a, b)["n_regressions"] == 1
    c = _results(tmp_path, "c", True, {"robustness.asr.x": 0.3})  # a replay's non-replay-only metric still counts
    d = _results(tmp_path, "d", False, {"robustness.asr.x": 0.1})
    assert compare_runs(d, c)["n_regressions"] == 1
