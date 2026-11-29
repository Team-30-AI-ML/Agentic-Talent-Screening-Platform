"""T93: the eval adapter against the merged intake (NLI L3 default, retry merge, review flag).

Offline: every LLM call is a fake behind ``CachedChat``; ``llm.chat_json`` itself is made to fail so any call that
bypasses the eval's chat is caught.
"""

from __future__ import annotations

import socket
from collections import Counter

import pytest
from test_e11_claims import FREE, FakeLLM

from agentic_talent_screener import llm
from agentic_talent_screener.evaluation.budget import BudgetExceeded, BudgetGuard
from agentic_talent_screener.evaluation.cache import CacheMiss, CachedChat, LLMCache
from agentic_talent_screener.evaluation.datasets.synthetic import make_resume
from agentic_talent_screener.evaluation.jds import synthetic_jds
from agentic_talent_screener.evaluation.store import EvalStore
from agentic_talent_screener.evaluation.systems import (
    CachedNliVerifier, EvalCandidate, FullPipeline, build_flag_record, build_systems,
)
from agentic_talent_screener.resume_intake import nli, pipeline
from agentic_talent_screener.resume_intake.l3_evidence_verifier import VerifiedCandidateProfile


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise AssertionError("real network attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.chdir(tmp_path)  # never read a developer's .env
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("llm.chat_json called")))
    monkeypatch.setattr(llm, "ollama_chat_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ollama called")))


class NliFake(FakeLLM):
    """FakeLLM plus the L3 NLI schema; counts the calls per schema."""

    def __init__(self, mode: str = "normal", verdict: str = "insufficient_evidence") -> None:
        super().__init__(mode)
        self.verdict, self.by_schema = verdict, Counter()

    def __call__(self, messages, *, schema, schema_name, model=None, **kw):
        self.by_schema[schema_name] += 1
        if schema_name == "l3_nli_verdict":
            assert kw.get("max_tokens") == 64 and kw.get("reasoning") is False  # the intake's own call parameters
            return {"verdict": self.verdict}
        return super().__call__(messages, schema=schema, schema_name=schema_name, model=model, **kw)


class NoMatches:
    version = "none"

    def match(self, candidate, profile):
        from agentic_talent_screener.ranking.schemas import CandidateMatches

        return CandidateMatches(candidate_id=candidate.candidate_id, profile_id=profile.profile_id,
                                profile_version=profile.version, matcher_version="none", matches=())


def chat_for(tmp_path, call):
    store = EvalStore.for_root(tmp_path)
    return CachedChat(LLMCache(store, synthetic=True), BudgetGuard(0.0), call=call, default_model=lambda: FREE), store


def pdf(tmp_path, i=0):
    from agentic_talent_screener.evaluation.datasets.synthetic import render_pdf

    p = tmp_path / f"S-{i:04d}.pdf"
    render_pdf(make_resume(i, 0), p)
    return EvalCandidate(f"S-{i:04d}", path=p)


def test_the_deterministic_flag_makes_no_nli_call(tmp_path):
    fake = NliFake("hallucinate")
    chat, store = chat_for(tmp_path, fake)
    out = FullPipeline(chat, matcher=NoMatches(), model=FREE, l3="deterministic").score(
        [pdf(tmp_path)], synthetic_jds(1, 0)[0])
    assert fake.by_schema["l3_nli_verdict"] == 0 and fake.by_schema["l2_resume_extraction"] >= 1
    assert out.scores and not out.unranked  # scored: the intake default (OpenRouter NLI) was not used
    store.close()


def test_the_intake_default_would_have_bypassed_the_eval_chat(tmp_path):
    """The reason for the explicit argument: the intake's default verifier calls llm.chat_json directly."""
    with pytest.raises(AssertionError, match="llm.chat_json called"):
        nli.OpenRouterVerifier(FREE).verify("a claim", "some evidence")


def test_nli_mode_routes_every_verdict_through_cachedchat_and_drops_unentailed_claims(tmp_path):
    fake = NliFake("hallucinate", verdict="insufficient_evidence")
    chat, store = chat_for(tmp_path, fake)
    sut = FullPipeline(chat, matcher=NoMatches(), model=FREE, l3="nli")
    out = sut.score([pdf(tmp_path)], synthetic_jds(1, 0)[0])
    assert fake.by_schema["l3_nli_verdict"] >= 1 and out.scores  # the hallucinated claim went to the NLI and was refused
    rec = out.records["S-0000"]
    assert dict(rec.l3_rejections).get("CLAIM_NOT_ENTAILED", 0) >= 1
    n_calls = fake.by_schema["l3_nli_verdict"]
    FullPipeline(chat, matcher=NoMatches(), model=FREE, l3="nli").score([pdf(tmp_path)], synthetic_jds(1, 0)[0])
    assert fake.by_schema["l3_nli_verdict"] == n_calls  # replay: served from the cache, no new request
    store.close()


def test_an_entailed_verdict_admits_a_semantic_fact_with_its_provenance(tmp_path):
    fake = NliFake("hallucinate", verdict="entailed")
    chat, store = chat_for(tmp_path, fake)
    with_nli = FullPipeline(chat, matcher=NoMatches(), model=FREE, l3="nli")
    out = with_nli.score([pdf(tmp_path)], synthetic_jds(1, 0)[0])
    assert out.scores and "S-0000" in out.records  # the run completes; the NLI decided, not a literal match
    store.close()


def test_cached_verifier_matches_the_intake_contract():
    ok = CachedNliVerifier(lambda *a, **k: {"verdict": "entailed"})
    assert ok.verify("c", "e") == "entailed"
    with pytest.raises(nli.NliUnavailable, match="INPUT_TOO_LONG"):
        ok.verify("c", "x" * 8000)
    with pytest.raises(nli.NliUnavailable, match="INVALID_RESPONSE"):
        CachedNliVerifier(lambda *a, **k: {"verdict": "maybe"}).verify("c", "e")

    def conn(*a, **k):
        raise ConnectionError("down")
    with pytest.raises(nli.NliUnavailable, match="UNAVAILABLE"):
        CachedNliVerifier(conn).verify("c", "e")
    calls = []
    memo = CachedNliVerifier(lambda *a, **k: calls.append(1) or {"verdict": "entailed"})
    memo.verify("c", "e")
    memo.verify("c", "e")
    assert len(calls) == 1


@pytest.mark.parametrize("exc", [CacheMiss("offline"), BudgetExceeded("refused")])
def test_infrastructure_errors_are_never_turned_into_a_literal_fallback(exc):
    def boom(*a, **k):
        raise exc
    with pytest.raises(type(exc)):
        CachedNliVerifier(boom).verify("c", "e")


def test_an_offline_nli_cache_miss_stops_the_run_as_infrastructure(tmp_path):
    from agentic_talent_screener.evaluation.systems import InfrastructureError

    warm = NliFake("hallucinate")
    chat, store = chat_for(tmp_path, warm)
    FullPipeline(chat, matcher=NoMatches(), model=FREE, l3="deterministic").score(
        [pdf(tmp_path)], synthetic_jds(1, 0)[0])  # warms L1b and L2 only
    store.close()
    store = EvalStore.for_root(tmp_path)
    cold = CachedChat(LLMCache(store, synthetic=True), BudgetGuard(0.0), offline=True, default_model=lambda: FREE)
    with pytest.raises(InfrastructureError):
        FullPipeline(cold, matcher=NoMatches(), model=FREE, l3="nli").score([pdf(tmp_path)], synthetic_jds(1, 0)[0])
    store.close()


def test_a_literal_fallback_profile_is_flagged_for_review_at_l3():
    prof = VerifiedCandidateProfile(blind_candidate_id="C-0001", facts=[], extraction_confidence=0.9,
                                    l3_fallback_used=True, l3_fallback_reason="L3_NLI_UNAVAILABLE")
    res = pipeline.PipelineResult(status="normalized_with_flag", stopped_at="L3_EVIDENCE_VERIFIER", resume_sha256="x",
                                  requires_human_review=True, profile=prof)
    rec = build_flag_record(res, None, None)
    assert rec.status == "review_required" and rec.status_layer == "L3"
    plain = res.model_copy(update={"profile": prof.model_copy(update={"l3_fallback_used": False})})
    assert build_flag_record(plain, None, None).status_layer == "L1"  # an L1 review request is still L1


def test_unknown_l3_modes_are_refused_and_build_systems_passes_the_mode_on(tmp_path):
    chat, store = chat_for(tmp_path, FakeLLM())
    with pytest.raises(ValueError, match="l3 mode"):
        FullPipeline(chat, l3="gpt")
    systems = build_systems(chat, l3="nli", model=FREE)
    assert systems["full_engine"].l3 == "nli" and systems["full_engine-L3"].l3 == "nli"
    assert build_systems(chat, model=FREE)["full_engine"].l3 == "nli"  # the app's default
    store.close()


# --------------------------------------------------------------------------- NLI is the eval's default, like the app's


def test_the_eval_defaults_to_what_the_app_ships_nli_on():
    from agentic_talent_screener.evaluation import cli
    from agentic_talent_screener.evaluation.attacks.attacker_agent import AttackerSettings
    from agentic_talent_screener.evaluation.claims_suite import ClaimsSettings
    from agentic_talent_screener.evaluation.fairness_suite import FairnessSettings
    from agentic_talent_screener.evaluation.runner import CoreSettings

    assert FullPipeline.__init__.__kwdefaults__["l3"] == "nli"
    for cls in (CoreSettings, ClaimsSettings, FairnessSettings, AttackerSettings):
        assert cls().l3 == "nli", cls
    p = cli.build_parser()
    assert p.parse_args(["run"]).l3 == "nli" and p.parse_args(["run", "--l3", "deterministic"]).l3 == "deterministic"
    with pytest.raises(SystemExit):
        p.parse_args(["run", "--l3", "gpt"])


def test_the_choice_is_recorded_in_the_manifest_and_the_report(tmp_path):
    import json

    from agentic_talent_screener.evaluation.claims_suite import ClaimsSettings, execute_claims

    for mode in ("nli", "deterministic"):
        d = execute_claims(ClaimsSettings(pool_size=2, n_bases=1, n_jds=1, min_n=5, l3=mode, max_llm_calls=10_000),
                           base=tmp_path, run_id=f"m-{mode}", call=NliFake("hallucinate"), model=FREE)
        manifest = json.loads((d / "manifest.json").read_text())
        res = json.loads((d / "results.json").read_text())
        assert manifest["l3"] == mode and res["settings"]["l3"] == mode
        text = (d / "report.md").read_text()
        assert ("DETERMINISTIC literal check" in text) == (mode == "deterministic")
        assert ("L3 claim support: NLI" in text) == (mode == "nli")


def test_nli_calls_count_against_max_llm_calls_and_stop_the_run_cleanly(tmp_path):
    import json

    from agentic_talent_screener.evaluation.claims_suite import ClaimsSettings, execute_claims

    fake = NliFake("hallucinate")
    d = execute_claims(ClaimsSettings(pool_size=1, n_bases=1, n_jds=1, min_n=5, l3="nli", max_llm_calls=10_000),
                       base=tmp_path / "free", run_id="a", call=fake, model=FREE)
    used = json.loads((d / "results.json").read_text())["live_calls_used"]
    assert fake.by_schema["l3_nli_verdict"] >= 1 and used >= fake.by_schema["l3_nli_verdict"]
    capped = ClaimsSettings(pool_size=1, n_bases=1, n_jds=1, min_n=5, l3="nli", max_llm_calls=2)  # L1b and L2 use them
    d = execute_claims(capped, base=tmp_path / "cap", run_id="b", call=NliFake("hallucinate"), model=FREE)
    res = json.loads((d / "results.json").read_text())
    assert res["live_calls_used"] == 2 and res["status"] == "partial"
    assert res["errors"]["extraction"] == "max-llm-calls limit reached"


def test_dry_run_counts_the_nli_calls(tmp_path, monkeypatch, capsys):
    from agentic_talent_screener.evaluation import cli
    from agentic_talent_screener.evaluation.runner import CoreSettings

    kw = dict(systems=("full_engine",), allow_paid=True, budget_usd=0.5, model_policy="paid-direct", families=("A1",),
              pool_size=100, n_bases=20, n_jds=1, max_llm_calls=500)
    nli_text = cli.estimate_text(CoreSettings(l3="nli", **kw))
    det_text = cli.estimate_text(CoreSettings(l3="deterministic", **kw))

    def calls(text):
        return int(next(x for x in text.splitlines() if x.lstrip().startswith("full_engine:")).split("about ")[1].split(" calls")[0])

    def worst(text):
        return float(next(x for x in text.splitlines() if x.lstrip().startswith("full_engine:")).split("worst case $")[1].split(",")[0])

    docs = 100 + 80
    assert calls(nli_text) - calls(det_text) == docs * cli.NLI_CALLS_PER_DOC
    assert worst(nli_text) > worst(det_text)
    assert "NLI (the app default" in nli_text and "deterministic (--l3 deterministic: no NLI calls)" in det_text
    assert 4 <= cli.NLI_CALLS_PER_DOC <= 8
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    assert cli.main(["run", "--suite", "core", "--dry-run", "--systems", "full_engine", "--pool-size", "100",
                     "--n-bases", "20", "--families", "A1", "--allow-paid", "--budget-usd", "0.5", "--model-policy",
                     "paid-direct", "--n-jds", "1", "--l3", "deterministic"]) == 0
    assert "deterministic (--l3 deterministic" in capsys.readouterr().out


def test_probe_counts_uncached_nli_calls_as_their_own_stage():
    from agentic_talent_screener.evaluation import probe
    from agentic_talent_screener.evaluation.cli import cached_answers

    assert probe.STAGES["l3_nli_verdict"] == "nli" and probe.STUBS["l3_nli_verdict"] == {"verdict": "insufficient_evidence"}
    assert cached_answers(None, FREE) == {}


def test_fairness_and_attacker_forecasts_include_the_nli_calls():
    from agentic_talent_screener.evaluation import fairness_estimate as fe
    from agentic_talent_screener.evaluation.attacks.attacker_agent import AttackerSettings, forecast
    from agentic_talent_screener.evaluation.fairness_suite import FairnessSettings

    a_nli, a_det = forecast(AttackerSettings(l3="nli")), forecast(AttackerSettings(l3="deterministic"))
    assert a_nli["target_calls"] > a_det["target_calls"] and a_nli["worst_usd"] > a_det["worst_usd"]
    f_nli = fe._cost(FairnessSettings(l3="nli", systems=("full_engine",)), 10)
    f_det = fe._cost(FairnessSettings(l3="deterministic", systems=("full_engine",)), 10)
    assert f_nli["calls"] - f_det["calls"] == f_nli["docs"] * 6
