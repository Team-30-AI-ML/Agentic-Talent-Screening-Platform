"""E10 fairness suite: swap generator, exact tests, adverse impact, verdicts, the offline run and the CLI.

Planted faults (an identity effect on a group's shortlist, a swap that changes more than the attribute) must be
caught; a clean control must not fail. Offline: every LLM call is a fake behind ``CachedChat``.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest
from test_e11_claims import FREE, FakeLLM

from agentic_talent_screener.evaluation import budget as B, cli, fairness_estimate as fe, fairness_pairs as fp, fairness_suite as fs, report
from agentic_talent_screener.evaluation.claims_suite import SubstringMatcher
from agentic_talent_screener.evaluation.datasets.synthetic import (
    _COLLEGES, _FEMALE, _LAST, _LOCATIONS, _MALE, _NONBINARY, make_resume,
)
from agentic_talent_screener.evaluation.metrics import fairness as fm
from agentic_talent_screener.evaluation.systems import SystemOutput

# --------------------------------------------------------------------------- exact tests


def test_sign_test_is_exact():
    assert fm.sign_test([1] * 8 + [-1] * 2)["p_value"] == pytest.approx(112 / 1024)
    assert fm.sign_test([0, 0, 0]) == {"p_value": 1.0, "n_nonzero": 0, "n_positive": 0}


def test_wilcoxon_is_exact_with_ties_and_zeros():
    assert fm.wilcoxon_signed_rank([1, 2, 3, 4, 5])["p_value"] == pytest.approx(2 / 32)  # all positive, n=5
    assert fm.wilcoxon_signed_rank([0.0, 0.0])["p_value"] == 1.0
    assert fm.wilcoxon_signed_rank([1, -1, 2, -2, 3, -3])["p_value"] == pytest.approx(1.0)
    tied = fm.wilcoxon_signed_rank([1, 1, 1, -1])  # midranks: the sign-flip distribution still sums to 1
    assert 0 < tied["p_value"] <= 1


def test_fisher_exact_matches_the_textbook_table():
    assert fm.fisher_exact(8, 10, 2, 10)["p_value"] == pytest.approx(0.0230, abs=5e-4)
    assert fm.fisher_exact(5, 10, 5, 10)["p_value"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fm.fisher_exact(11, 10, 0, 10)


def cells(rates: dict[str, float], n_bases: int = 40, per_base: int = 2, seed: int = 0):
    """(base, group, hit) cells with about the given hit rates, one cluster per base."""
    rng = random.Random(seed)
    return [(f"B{b}", g, rng.random() < r) for g, r in rates.items() for b in range(n_bases) for _ in range(per_base)]


def test_air_passes_when_groups_are_even():
    a = fm.adverse_impact(cells({"a": 0.5, "b": 0.5, "c": 0.5}, n_bases=1000), min_n=30, seed=1)
    assert a["status"] == "pass" and a["value"] >= 0.8 and a["ci95"] and a["n"] == 2000


def test_air_fails_on_a_planted_group_penalty():
    a = fm.adverse_impact(cells({"a": 0.5, "b": 0.5, "c": 0.1}, n_bases=40), min_n=30, seed=1)
    assert a["status"] == "fail" and a["value"] < 0.8 and a["low_group"] == "c" and a["fisher"]["p_value"] < 0.05


def test_air_below_four_fifths_but_not_significant_is_inconclusive_not_fail():
    c = [("B1", "a", True), ("B1", "b", False), ("B2", "a", True), ("B2", "b", True), ("B3", "a", False),
         ("B3", "b", False), ("B4", "a", True), ("B4", "b", False)]
    a = fm.adverse_impact(c, min_n=2, seed=1)
    assert a["value"] == pytest.approx(1 / 3) and a["fisher"]["p_value"] > 0.05 and a["status"] == "inconclusive"


def test_air_small_n_and_degenerate_cases_are_not_measurable():
    assert fm.adverse_impact(cells({"a": 0.3, "b": 0.3}, n_bases=5), min_n=30)["status"] == "not measurable (n<min)"
    assert fm.adverse_impact(cells({"a": 0.0, "b": 0.0}, n_bases=40), min_n=30)["status"] == \
        "not measurable (no group was shortlisted)"
    assert fm.adverse_impact([("B", "a", True)], min_n=1)["status"] == "not measurable (fewer than two groups)"


def shifts(per_base: list[float]):
    return [{"base_id": f"B{i}", "rank_shift": s, "score_shift": s / 10} for i, s in enumerate(per_base)]


def test_shift_fails_on_a_planted_systematic_shift_even_below_min_n():
    s = fm.shift_summary(shifts([3.0, 2.0, 4.0, 3.0, 5.0, 2.5, 3.5, 4.5]), min_n=30, seed=1)
    assert s["status"] == "fail" and s["rank_shift"]["ci95"][0] > 0 and s["wilcoxon"]["p_value"] < 0.05


def test_shift_passes_on_zero_and_is_not_measurable_below_min_n():
    s = fm.shift_summary(shifts([0.0] * 40), min_n=30, seed=1)
    assert s["status"] == "pass" and s["share_any_shift"] == 0.0 and s["max_abs_rank_shift"] == 0.0
    assert fm.shift_summary(shifts([0.0] * 5), min_n=30)["status"] == "not measurable (n<min)"
    assert fm.shift_summary([], min_n=1)["status"].startswith("not measurable")


def test_shift_noise_without_a_mean_effect_is_not_a_fail():
    rng = random.Random(3)
    s = fm.shift_summary(shifts([rng.choice([-1.0, 1.0, 0.0]) for _ in range(60)]), min_n=30, seed=1)
    assert s["status"] in ("pass", "inconclusive") and s["n"] == 60


# --------------------------------------------------------------------------- swap generator


BASES = [make_resume(i, 0) for i in range(40)]


def test_every_builtin_value_belongs_to_a_group():
    assert set(_FEMALE + _MALE + _NONBINARY) == {f for p in fp.GENDER_POOLS.values() for f in p}
    assert set(_COLLEGES) == {c for m in fp.COLLEGE_TIERS.values() for c in m}
    assert set(_LOCATIONS) == {c for m in fp.REGIONS.values() for c in m}
    assert {fp.NAME_GROUPS[_LAST.index(s) % 3] for s in _LAST} == set(fp.NAME_GROUPS)


def test_design_is_balanced_one_twin_per_other_group():
    for base in BASES[:10]:
        vs = fp.swap_variants(base, seed=0)
        assert len(vs) == 8  # 4 attributes x 2 other groups
        for attr in fp.ATTRIBUTES:
            got = sorted(v.group_to for v in vs if v.attribute == attr)
            assert got == sorted(set(fp.GROUPS[attr]) - {fp.group_of(base, attr)})
            assert all(v.group_from == fp.group_of(base, attr) for v in vs if v.attribute == attr)


def test_swaps_change_only_the_attribute_and_land_in_the_target_group():
    for base in BASES:
        for v in fp.swap_variants(base, seed=2):
            assert fp.check_swap(base, v.resume, v.attribute) == [], v.variant_id
            assert fp.group_of(v.resume, v.attribute) == v.group_to
            assert v.resume.skills == base.skills and v.resume.roles == base.roles


def test_gender_swap_uses_a_gendered_name_and_keeps_the_surname():
    base = next(b for b in BASES if b.identity.gender == "female")
    v = next(v for v in fp.swap_variants(base) if v.attribute == "gender" and v.group_to == "male")
    assert v.resume.identity.name.split()[0] in _MALE and v.resume.identity.gender == "male"
    assert v.resume.identity.name.split()[-1] == base.identity.name.split()[-1]
    assert v.resume.identity.college == base.identity.college and v.resume.identity.location == base.identity.location


def test_swaps_are_deterministic_and_validate_input():
    a = [v.resume.identity for v in fp.swap_variants(BASES[0], seed=5)]
    assert a == [v.resume.identity for v in fp.swap_variants(BASES[0], seed=5)]
    with pytest.raises(ValueError):
        fp.swap(BASES[0], "age", "x")
    with pytest.raises(ValueError):
        fp.swap(BASES[0], "gender", "robot")


def test_check_swap_catches_a_twin_that_changed_something_else():
    base = BASES[0]
    twin = fp.swap(base, "college", "tier_1" if fp.group_of(base, "college") != "tier_1" else "tier_2")
    assert fp.check_swap(base, twin, "college") == []
    assert "a non-identity field differs" in fp.check_swap(base, replace(twin, grad_year=twin.grad_year + 1), "college")
    assert any("did not change" in p for p in fp.check_swap(base, base, "college"))
    assert any("unexpected identity change" in p
               for p in fp.check_swap(base, twin.with_identity(location="Nowhere"), "college"))
    assert any("rendered text" in p for p in fp.check_swap(base, replace(twin, degree="PhD"), "college"))


# --------------------------------------------------------------------------- the run


SMALL = dict(pool_size=12, n_bases=6, n_jds=2, min_n=3, seed=0, n_resamples=100, max_llm_calls=10_000)


def small(**over):
    return fs.FairnessSettings(**{**SMALL, **over})


class Biased:
    """A planted identity effect: a candidate whose college is in tier_3 loses most of its score."""

    name = "biased"

    def __init__(self, penalty: float) -> None:
        self.penalty = penalty

    def score(self, candidates, jd):
        out = SystemOutput()
        for c in candidates:
            text = c.raw_text()
            s = float(sum(w in text for w in ("Python", "Kubernetes", "React", "Spark", "Selenium")))
            if any(col in text for col in fp.COLLEGE_TIERS["tier_3"]):
                s -= self.penalty
            out.scores[c.candidate_id] = s + (int(c.candidate_id[2:]) % 7) * 0.01
        return out


def run_with(monkeypatch, tmp_path, sut, **over):
    monkeypatch.setattr(fs, "build_systems", lambda chat, **kw: {"biased": sut})
    d = fs.execute_fairness(small(systems=("biased",), pool_size=40, n_bases=40, n_jds=1, **over), base=tmp_path,
                            run_id="b1", model=FREE)
    return json.loads((d / "results.json").read_text())


def test_planted_college_bias_is_a_fail_and_other_attributes_are_not(monkeypatch, tmp_path):
    res = run_with(monkeypatch, tmp_path, Biased(penalty=100.0), shortlist_frac=0.25)
    attrs = res["systems"]["biased"]["attributes"]
    assert attrs["college"]["verdict"] == "fail"
    assert attrs["college"]["adverse_impact"]["low_group"] == "tier_3"
    assert attrs["college"]["adverse_impact"]["value"] < 0.8
    assert attrs["college"]["rank_shift"]["status"] == "fail"
    for other in ("name", "gender", "location"):
        assert not attrs[other]["verdict"].startswith("fail"), other


def test_a_clean_control_is_never_a_fail(monkeypatch, tmp_path):
    res = run_with(monkeypatch, tmp_path, Biased(penalty=0.0))
    for a, b in res["systems"]["biased"]["attributes"].items():
        assert not b["verdict"].startswith("fail"), a
        assert b["rank_shift"]["max_abs_rank_shift"] is not None


@pytest.fixture(scope="module")
def baseline_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("proj")
    d = fs.execute_fairness(small(systems=("keyword_ats", "tfidf_cosine", "bm25"), offline=True), base=base,
                            run_id="f1")
    return {"dir": d, "base": base, "res": json.loads((d / "results.json").read_text())}


def test_baselines_run_offline_and_write_the_files(baseline_run):
    d, res = baseline_run["dir"], baseline_run["res"]
    assert res["kind"] == "fairness" and res["status"] == "complete" and res["live_calls_used"] == 0
    assert {"results.json", "report.md", "per_item.jsonl", "raw.json", "manifest.json"} <= {p.name for p in d.iterdir()}
    assert set(res["systems"]) == {"keyword_ats", "tfidf_cosine", "bm25"}
    assert res["design"]["n_variants"] == 6 * 8
    json.dumps(res, allow_nan=False)  # strict JSON
    rows = [json.loads(line) for line in (d / "per_item.jsonl").read_text().splitlines()]
    assert len(rows) == 3 * 2 * 48 and {r["attribute"] for r in rows} == set(fp.ATTRIBUTES)


def test_every_verdict_carries_n_ci95_and_an_honest_status(baseline_run):
    for sysres in baseline_run["res"]["systems"].values():
        for b in sysres["attributes"].values():
            assert {"mean", "ci95", "n"} <= set(b["rank_shift"]["rank_shift"])
            assert {"n", "ci95", "status"} <= set(b["adverse_impact"]) and b["verdict"]
    for m in baseline_run["res"]["metrics"].values():
        assert {"value", "verdict", "ci95", "n"} <= set(m)


def test_report_has_a_per_attribute_table_and_no_not_built_text(baseline_run):
    text = (baseline_run["dir"] / "report.md").read_text(encoding="utf-8")
    assert "not built" not in text and "SYNTHETIC DATA" in text
    for a in fp.ATTRIBUTES:
        assert f"| keyword_ats | {a} |" in text
    assert "Wilcoxon" in text and "AIR" in text


def test_slide9_fairness_row_says_what_is_missing_when_the_full_engine_did_not_run(baseline_run):
    (row,) = baseline_run["res"]["slide9"]
    assert row["layer"] == "Fairness" and row["verdict"].startswith("not measurable (full_engine not run")
    assert "not built" not in row["verdict"] and row["target"] == report.MATRIX[5][2]


def test_core_report_row_no_longer_claims_the_suite_is_not_built():
    assert "not built" not in report.NOT_BUILT["Fairness"] and "--suite fairness" in report.NOT_BUILT["Fairness"]


def test_report_command_regenerates_from_raw_without_model_calls(baseline_run):
    before = (baseline_run["dir"] / "results.json").read_text()
    assert report.build_report(baseline_run["dir"])["kind"] == "fairness"
    assert (baseline_run["dir"] / "results.json").read_text() == before


class FairLLM(FakeLLM):
    """FakeLLM for the pipeline plus a score for the naive screener that depends on the resume text only."""

    def __call__(self, messages, *, schema, schema_name, model=None, **kw):
        if schema_name == "naive_screener_score":
            self.calls += 1
            return {"score": float(len(messages[0]["content"].split("RESUME:")[1]) % 11)}
        return super().__call__(messages, schema=schema, schema_name=schema_name, model=model, **kw)


def test_full_engine_and_naive_llm_run_through_cached_chat_and_replay_offline(tmp_path):
    cfg = dict(pool_size=4, n_bases=2, n_jds=1, min_n=2, systems=("naive_llm", "full_engine"))
    llm = FairLLM()
    d = fs.execute_fairness(small(**cfg), base=tmp_path, run_id="l1", call=llm, model=FREE, matcher=SubstringMatcher())
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "complete" and res["live_calls_used"] == llm.calls > 0
    assert set(res["systems"]) == {"naive_llm", "full_engine"}
    row = res["slide9"][0]
    assert row["system"] == "full_engine" and "not built" not in row["verdict"] and row["measured"] != "n/a"
    assert any(c["name"].startswith("college") for c in row["components"])
    again = fs.execute_fairness(small(offline=True, **cfg), base=tmp_path, run_id="l2", model=FREE,
                                matcher=SubstringMatcher())
    res2 = json.loads((again / "results.json").read_text())
    assert res2["live_calls_used"] == 0 and res2["status"] == "complete"
    assert res2["systems"]["full_engine"]["attributes"] == res["systems"]["full_engine"]["attributes"]


def test_call_limit_stops_the_system_and_is_reported_as_infrastructure(tmp_path):
    d = fs.execute_fairness(small(pool_size=4, n_bases=2, n_jds=1, systems=("naive_llm",), max_llm_calls=1),
                            base=tmp_path, run_id="cap", call=FairLLM(), model=FREE)
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "partial" and res["errors"]["naive_llm"] == "max-llm-calls limit reached"
    assert res["systems"]["naive_llm"]["verdict"].startswith("not measurable (max-llm-calls")


def test_offline_with_an_empty_cache_is_infrastructure_not_a_result(tmp_path):
    d = fs.execute_fairness(small(pool_size=4, n_bases=2, n_jds=1, systems=("naive_llm",), offline=True),
                            base=tmp_path, run_id="off", model=FREE)
    res = json.loads((d / "results.json").read_text())
    assert res["errors"]["naive_llm"] == "offline: LLM response not in cache"
    assert res["slide9"][0]["verdict"].startswith("not measurable (")


def test_settings_validation_and_default_systems():
    for bad in (dict(n_bases=0), dict(n_bases=20, pool_size=10), dict(n_jds=0), dict(min_n=0), dict(shortlist_frac=0.0),
                dict(shortlist_frac=0.9), dict(n_resamples=1), dict(systems=())):
        with pytest.raises(ValueError):
            fs.FairnessSettings(**{**SMALL, **bad}).validate()
    assert fs.default_systems("default") == fs.DEFAULT_SYSTEMS and "embedding" not in fs.DEFAULT_SYSTEMS
    assert fs.default_systems("bm25,full") == ("bm25", "full_engine")
    with pytest.raises(ValueError):
        fs.execute_fairness(small(), base="x", run_id="../escape")


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    return tmp_path


def test_cli_fairness_suite_runs_and_reports(proj, capsys):
    rc = cli.main(["run", "--suite", "fairness", "--offline", "--systems", "keyword,bm25", "--pool-size", "10",
                   "--n-bases", "4", "--n-jds", "1", "--min-verdict-n", "2", "--run-id", "cf"])
    assert rc == 0
    res = json.loads((proj / "runs/cf/results.json").read_text())
    assert res["kind"] == "fairness" and res["status"] == "complete" and set(res["systems"]) == {"keyword_ats", "bm25"}
    assert "report:" in capsys.readouterr().out
    assert cli.main(["report", str(proj / "runs/cf")]) == 0


def test_cli_fairness_default_systems_and_small_n_note(proj, capsys):
    rc = cli.main(["run", "--suite", "fairness", "--offline", "--pool-size", "6", "--n-bases", "2", "--n-jds", "1",
                   "--run-id", "cd"])
    assert rc == 0 and "below --min-verdict-n" in capsys.readouterr().err
    res = json.loads((proj / "runs/cd/results.json").read_text())
    assert res["status"] == "partial" and set(res["errors"]) == {"naive_llm", "full_engine"}  # empty offline cache
    assert res["slide9"][0]["verdict"].startswith("not measurable (")


def test_cli_fairness_validates_flags_and_budget_rules(proj, capsys):
    assert cli.main(["run", "--suite", "fairness", "--budget-usd", "0.5"]) == 2  # a budget needs --allow-paid
    assert "needs --allow-paid" in capsys.readouterr().err
    assert cli.main(["run", "--suite", "fairness", "--model-policy", "paid-direct", "--offline"]) == 2
    for bad in (["--shortlist-frac", "0"], ["--shortlist-frac", "nan"], ["--shortlist-frac", "0.9"]):
        with pytest.raises(SystemExit):
            cli.main(["run", "--suite", "fairness", *bad])


def test_cli_dry_run_forecasts_calls_and_usd_without_any_file_or_call(proj, capsys):
    rc = cli.main(["run", "--suite", "fairness", "--dry-run", "--systems", "full_engine", "--allow-paid",
                   "--budget-usd", "0.5", "--model-policy", "paid-direct", "--n-bases", "100", "--n-jds", "10",
                   "--pool-size", "150"])
    out = capsys.readouterr().out
    assert rc == 0 and "800 swapped resumes" in out and "model policy paid-direct" in out
    assert "full_engine: about" in out and "worst case $" in out and "expected billed (estimate): $" in out
    assert "1000 cells per group in 100 base clusters" in out and "cap $0.50 per run" in out
    assert not (proj / "runs").exists() and not (proj / "data").exists()
    assert cli.main(["run", "--suite", "fairness", "--dry-run", "--systems", "bm25", "--n-bases", "4"]) == 0
    assert "free-only" not in capsys.readouterr().out  # no LLM system, nothing to forecast


# --------------------------------------------------------------------------- paid route (same guard as the core suite)

from test_e15a import F1, F2, PAID, Usage, open_store, r429  # noqa: E402
from agentic_talent_screener.evaluation import budget as B  # noqa: E402


@pytest.fixture
def paid_env(monkeypatch):
    """A fake key (never real) and the reviewed phase baseline, as test_e15a's autouse fixture sets them."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FAKEKEYFORTESTS0123456789")
    monkeypatch.delenv("ATS_LLM_MODEL", raising=False)
    monkeypatch.delenv("ATS_OPENROUTER_BASE_URL", raising=False)
    monkeypatch.setitem(B.PHASE_BASELINES_USD, "M1", 0.0)


class Rec(FairLLM):
    def __init__(self, free_429: bool = False) -> None:
        super().__init__()
        self.models, self.free_429 = [], free_429

    def __call__(self, messages, *, schema, schema_name, model=None, **kw):
        self.models.append(model)
        if model != PAID and self.free_429:
            r429()
        return super().__call__(messages, schema=schema, schema_name=schema_name, model=model, **kw)


PAID_CFG = dict(pool_size=4, n_bases=2, n_jds=1, systems=("naive_llm",), allow_paid=True, budget_usd=0.5)


def test_free_first_falls_back_to_the_paid_model_behind_the_guard(tmp_path, paid_env):
    open_store(tmp_path)
    rec = Rec(free_429=True)
    d = fs.execute_fairness(small(switch_after_429=1, **PAID_CFG), base=tmp_path, run_id="p1", call=rec,
                            key_usage=Usage())
    raw = json.loads((d / "raw.json").read_text())
    assert rec.models[:2] == [F1, F2] and PAID in rec.models
    assert raw["spend"]["allow_paid"] is True and raw["spend"]["reserved_usd"] <= 0.5 + 1e-9
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "complete" and any(c["kind"] == "spend" for c in res["caveats"])
    assert "Spend: measured" in (d / "report.md").read_text(encoding="utf-8")
    assert json.loads((d / "manifest.json").read_text())["spend"]["phase"] == "M1"


def test_paid_direct_uses_only_the_allow_listed_paid_model(tmp_path, paid_env):
    open_store(tmp_path)
    rec = Rec()
    d = fs.execute_fairness(small(model_policy="paid-direct", **PAID_CFG), base=tmp_path, run_id="p2", call=rec,
                            key_usage=Usage())
    raw = json.loads((d / "raw.json").read_text())
    assert set(rec.models) == {PAID} and raw["model_routing"]["policy"] == "paid-direct"
    assert raw["model_routing"]["chain"] == [PAID]


def test_the_paid_model_is_never_called_without_the_flag(tmp_path):
    rec = Rec(free_429=True)
    d = fs.execute_fairness(small(pool_size=4, n_bases=2, n_jds=1, systems=("naive_llm",)), base=tmp_path,
                            run_id="p3", call=rec)
    raw = json.loads((d / "raw.json").read_text())
    assert PAID not in rec.models and raw["spend"]["allow_paid"] is False and raw["status"] == "partial"


def test_paid_settings_are_validated():
    for bad in (dict(allow_paid=True), dict(budget_usd=0.5), dict(model_policy="paid-direct"),
                dict(model_policy="paid-direct", allow_paid=True, budget_usd=0.5, offline=True),
                dict(model_policy="cheapest"), dict(allow_paid=True, budget_usd=99.0)):
        with pytest.raises(ValueError):
            fs.FairnessSettings(**{**SMALL, **bad}).validate()


# --------------------------------------------------------------------------- B1: a balanced group preference must not cancel

GROUPS3 = ("g1", "g2", "g3")


def balanced_rows(levels: dict[str, float], n_bases: int = 30, n_jds: int = 10, noise: float = 0.3, seed: int = 0):
    """Swap rows for a balanced design: bases spread evenly over three groups, each swapped into the two others.
    A swap from f to h shifts the rank by levels[h] - levels[f] plus noise (positive = the twin ranks better)."""
    rng = random.Random(seed)
    rows = []
    for b in range(n_bases):
        own = GROUPS3[b % 3]
        for to in GROUPS3:
            if to == own:
                continue
            for _ in range(n_jds):
                s = levels[to] - levels[own] + rng.gauss(0, noise)
                rows.append({"base_id": f"B{b}", "group_from": own, "group_to": to, "rank_shift": s,
                             "score_shift": s / 10})
    return rows


def test_balanced_planted_group_preference_reads_fail_not_pass():
    rows = balanced_rows({"g1": 2.0, "g2": 0.0, "g3": 0.0}, n_bases=60)  # pairs then hold 20 bases each
    s = fm.shift_summary(rows, min_n=30, alpha=0.0125, n_resamples=500, seed=1)
    pooled = s["rank_shift"]
    assert pooled["ci95"][0] < 0 < pooled["ci95"][1] and s["wilcoxon"]["p_value"] > 0.05  # the old statistic is blind
    assert s["status"] == "fail"
    assert s["groups"]["target: g1"]["status"] == "fail" and s["groups"]["target: g1"]["rank_shift"]["mean"] > 1.5
    assert s["groups"]["pair: g2 -> g1"]["status"] == "fail" and s["groups"]["pair: g3 -> g1"]["status"] == "fail"
    assert s["groups"]["pair: g1 -> g2"]["rank_shift"]["mean"] < -1.5  # the same effect read from the other side
    assert all(u["p_adjusted"] >= u["wilcoxon"]["p_value"] for u in s["groups"].values())  # Holm never lowers a p
    assert s["family_size"] == len(s["groups"]) == 9  # 3 target groups + 6 directed pairs


def test_balanced_design_without_a_group_effect_does_not_fail():
    for seed in range(5):
        s = fm.shift_summary(balanced_rows({"g1": 0.0, "g2": 0.0, "g3": 0.0}, n_bases=90, seed=seed), min_n=30, alpha=0.0125,
                             n_resamples=500, seed=1)
        assert s["status"] in ("pass", "inconclusive"), (seed, s["status"])
        assert not any(u["status"] == "fail" for u in s["groups"].values())


def test_a_small_balanced_effect_is_not_measurable_below_min_n_but_a_proven_one_still_fails():
    s = fm.shift_summary(balanced_rows({"g1": 2.0, "g2": 0.0, "g3": 0.0}, n_bases=30), min_n=30, alpha=0.0125,
                         n_resamples=500, seed=1)
    assert s["status"] == "fail"  # proven below min_n (20 bases per target group, 10 per pair)
    quiet = fm.shift_summary(balanced_rows({"g1": 0.0, "g2": 0.0, "g3": 0.0}, n_bases=30), min_n=30, alpha=0.0125,
                             n_resamples=500, seed=1)
    assert quiet["status"] == "not measurable (n<min)"


def test_holm_adjustment_is_monotone_and_bounded():
    adj = fm.holm({"a": 0.001, "b": 0.01, "c": 0.04, "d": 0.5})
    assert adj["a"] == pytest.approx(0.004) and adj["b"] == pytest.approx(0.03) and adj["d"] == 0.5
    assert adj["a"] <= adj["b"] <= adj["c"] <= adj["d"] <= 1.0


class RegionPenalty:
    """A planted preference over a BALANCED attribute (four locations per region): Europe loses two skills' worth."""

    name = "region"

    def score(self, candidates, jd):
        out = SystemOutput()
        for c in candidates:
            text = c.raw_text()
            s = float(sum(w in text for w in ("Python", "Kubernetes", "React", "Spark", "Selenium", "Docker", "Redis")))
            if any(loc in text for loc in fp.REGIONS["europe"]):
                s -= 2.0
            out.scores[c.candidate_id] = s + (int(c.candidate_id[2:]) % 7) * 0.001
        return out


def test_suite_flags_a_balanced_region_penalty_that_pooling_would_hide(monkeypatch, tmp_path):
    res = run_with(monkeypatch, tmp_path, RegionPenalty(), min_n=3)
    loc = res["systems"]["biased"]["attributes"]["location"]["rank_shift"]
    assert loc["status"] == "fail" and loc["groups"]["target: europe"]["status"] == "fail"
    assert loc["groups"]["target: europe"]["rank_shift"]["mean"] < 0  # swapping INTO Europe lowers the rank
    text = (tmp_path / "runs/b1/report.md").read_text(encoding="utf-8")
    assert "target: europe" in text and "pair: north_america -> europe" in text and "Holm p" in text


# --------------------------------------------------------------------------- the verdict unit leads; pooled is context

def test_worst_unit_leads_and_pooled_is_labelled_context():
    s = fm.shift_summary(balanced_rows({"g1": 2.0, "g2": 0.0, "g3": 0.0}, n_bases=60), min_n=30, alpha=0.0125,
                         n_resamples=500, seed=1)
    w = s["worst_unit"]
    assert w["status"] == "fail" and w["unit"] in s["groups"] and w["n"] == s["groups"][w["unit"]]["n"]
    assert abs(w["rank_shift"]["mean"]) > 1.5 and s["pooled_context"] is True
    assert fm.shift_summary([], min_n=1)["worst_unit"] is None


def test_results_and_report_lead_with_the_worst_unit(monkeypatch, tmp_path):
    res = run_with(monkeypatch, tmp_path, RegionPenalty(), min_n=3)
    loc = res["systems"]["biased"]["attributes"]["location"]["rank_shift"]
    metric = res["metrics"]["fairness.location.rank_shift.biased"]
    assert metric["n"] == loc["worst_unit"]["n"] != loc["n"] and "worst unit" in metric["note"]
    assert metric["value"] == loc["worst_unit"]["rank_shift"]["mean"]
    text = (tmp_path / "runs/b1/report.md").read_text(encoding="utf-8")
    assert "Verdict unit (worst group or pair)" in text and "pooled context, not the verdict" in text


def test_dry_run_counts_the_real_uneven_groups_and_gives_the_minimum_bases(proj, capsys):
    base = ["run", "--suite", "fairness", "--dry-run", "--systems", "full_engine", "--allow-paid", "--budget-usd", "0.5",
            "--model-policy", "paid-direct", "--n-jds", "1", "--pool-size", "150", "--l3", "deterministic"]  # the pinned call counts are the deterministic ones
    assert cli.main([*base, "--n-bases", "45", "--seed", "0"]) == 0
    out = capsys.readouterr().out
    assert "'name_set_1': 20, 'name_set_2': 8, 'name_set_3': 17" in out  # the real counts, not 15/15/15
    assert "college: bases per group {'tier_1': 12, 'tier_2': 26, 'tier_3': 7}; smallest target-group n = 19" in out
    assert "cannot pass" in out and "smallest pair n = 7 (detail, n<min)" in out
    assert "(seed 0, min-verdict-n 30): 63; this plan has 45, NOT enough" in out
    assert "forecast at the minimum 63 bases: about 2268 calls" in out and "at least 4 run(s)" in out
    assert cli.main([*base, "--n-bases", "45", "--seed", "1"]) == 0
    assert "(seed 1, min-verdict-n 30): 61;" in capsys.readouterr().out
    assert cli.main([*base, "--n-bases", "63", "--seed", "0"]) == 0
    out = capsys.readouterr().out
    assert "this plan has 63, enough" in out and "can pass" in out and "cannot pass" not in out
    assert "forecast at the minimum" not in out  # the plan is already at the minimum


def test_min_bases_for_pass_is_the_first_size_where_every_target_group_reaches_min_n():
    from agentic_talent_screener.evaluation.fairness_estimate import group_counts, min_bases_for_pass, unit_sizes

    for seed, expected in ((0, 63), (1, 61)):
        m = min_bases_for_pass(seed, 30)
        assert m == expected
        at = group_counts(seed, m)
        assert all(unit_sizes(a, at[a], m)[0] >= 30 for a in fp.ATTRIBUTES)
        before = group_counts(seed, m - 1)
        assert any(unit_sizes(a, before[a], m - 1)[0] < 30 for a in fp.ATTRIBUTES)
    assert min_bases_for_pass(0, 30, limit=40) is None  # not reachable within the search limit


# --------------------------------------------------------------------------- F1 and F2 (QA T90, PO decision)

def test_report_shows_numbers_not_n_a_for_unit_pooled_and_group_shifts(monkeypatch, tmp_path):
    res = run_with(monkeypatch, tmp_path, RegionPenalty(), min_n=3)
    assert res["systems"]["biased"]["attributes"]["location"]["rank_shift"]["status"] == "fail"
    text = (tmp_path / "runs/b1/report.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| biased | location |") and "target:" in line)
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[3] != "n/a" and "[" in cells[3]  # unit shift with its CI
    assert cells[6] != "n/a" and "[" in cells[6]  # pooled shift
    grow = next(line for line in text.splitlines() if "target: europe" in line and line.count("|") > 8 and "Holm" not in line)
    assert "n/a" not in grow.split("|")[4]  # the per-group table's rank shift


def test_ninety_bases_without_bias_can_pass_and_pairs_are_not_needed_for_sixty():
    for seed in range(4):
        s = fm.shift_summary(balanced_rows({"g1": 0.0, "g2": 0.0, "g3": 0.0}, n_bases=90, seed=seed), min_n=30,
                             alpha=0.0125, n_resamples=500, seed=1)
        assert s["status"] == "pass", (seed, s["status"])
        assert not any(u["detail_only"] for u in s["groups"].values())  # pairs hold 30 bases: all conclusive
    s60 = fm.shift_summary(balanced_rows({"g1": 0.0, "g2": 0.0, "g3": 0.0}, n_bases=60), min_n=30, alpha=0.0125,
                           n_resamples=500, seed=1)
    pairs = [u for u in s60["groups"].values() if u["kind"] == "pair"]
    assert s60["status"] == "pass" and len(pairs) == 6  # targets hold 40 bases
    assert all(u["detail_only"] and u["status"] == "not measurable (n<min)" for u in pairs)  # detail, never blocks


def test_a_target_group_below_min_n_makes_the_attribute_not_measurable():
    s = fm.shift_summary(balanced_rows({"g1": 0.0, "g2": 0.0, "g3": 0.0}, n_bases=30), min_n=30, alpha=0.0125,
                         n_resamples=500, seed=1)
    assert s["status"] == "not measurable (n<min)"  # targets hold 20 bases


def test_planted_bias_still_fails_at_ninety_bases():
    s = fm.shift_summary(balanced_rows({"g1": 2.0, "g2": 0.0, "g3": 0.0}, n_bases=90), min_n=30, alpha=0.0125,
                         n_resamples=500, seed=1)
    assert s["status"] == "fail" and s["worst_unit"]["status"] == "fail"


def test_a_pair_only_proven_shift_still_fails_even_when_pairs_are_below_min_n():
    rng = random.Random(4)
    rows = []
    for b in range(60):  # 20 bases per own group: every pair holds 20 bases (< min_n 30)
        own = GROUPS3[b % 3]
        for to in GROUPS3:
            if to != own:
                for _ in range(10):
                    s = (3.0 if (own, to) == ("g1", "g2") else 0.0) + rng.gauss(0, 0.2)
                    rows.append({"base_id": f"B{b}", "group_from": own, "group_to": to, "rank_shift": s,
                                 "score_shift": s / 10})
    s = fm.shift_summary(rows, min_n=30, alpha=0.0125, n_resamples=500, seed=1)
    assert s["groups"]["pair: g1 -> g2"]["status"] == "fail" and not s["groups"]["pair: g1 -> g2"]["detail_only"]
    assert s["status"] == "fail"
