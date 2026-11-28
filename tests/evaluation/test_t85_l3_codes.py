"""T85 (M2-7, R47): L3 rejection codes for manual reviews, earliest-layer attribution, retry sensitivity.

Offline: fake chat and fake pipeline results. Nothing here reads claim text; only codes and counts.
"""

import re
from types import SimpleNamespace

import pytest

from agentic_talent_screener.evaluation import report as ev_report
from agentic_talent_screener.evaluation.metrics.detection import Detection, classify, summarize_detection
from agentic_talent_screener.evaluation.runner import _fp_by_layer, _flag_fields, fpr_sensitivity
from agentic_talent_screener.evaluation.systems import (
    EvalCandidate, FlagFinding, FlagRecord, FullPipeline, L3Attempt, SystemOutput, build_flag_record, layer_rank,
)
from agentic_talent_screener.resume_intake import pipeline
from agentic_talent_screener.ranking.sample_data import sample_requirement_profile

from test_e5 import FREE, GOOD, FakeLLM, TextMatcher, _cands
from test_e5_review import _cc

JD = sample_requirement_profile()
RETRY_EVENTS = ["L3_VERIFIED:10", "L3_DROPPED:3", "L2_L3_TARGETED_RETRY", "L3_VERIFIED:0", "L3_DROPPED:3",
                "L3_NO_VERIFIED_FACTS"]


def _result(events, status="manual_review", stopped="L3_EVIDENCE_VERIFIER"):
    """A fake PipelineResult: only the fields build_flag_record reads."""
    return SimpleNamespace(status=status, stopped_at=stopped, events=events, security_assessment=None,
                           profile=None, requires_human_review=False)


def _probe(*attempts):
    return [{"facts": f, "rejected": sum(c.values()), "codes": c} for f, c in attempts]


# ---------------------------------------------------------------- 1. L3 codes on manual-review records


def test_manual_review_record_exposes_l3_codes_and_stop_reason():
    probe = _probe((10, {"CLAIM_NOT_ENTAILED": 3}), (0, {"CLAIM_NOT_ENTAILED": 2, "SPAN_NOT_FOUND": 1}))
    rec = build_flag_record(_result(RETRY_EVENTS), None, probe)
    assert rec.status == "review_required" and rec.status_layer == "L3"
    assert rec.stop_reason == "L3_NO_VERIFIED_FACTS"
    assert dict(rec.l3_rejections) == {"CLAIM_NOT_ENTAILED": 2, "SPAN_NOT_FOUND": 1}  # the final attempt's
    assert [a.facts for a in rec.l3_attempts] == [10, 0]
    assert dict(rec.l3_attempts[0].codes) == {"CLAIM_NOT_ENTAILED": 3}
    # the codes are also findings, so "no findings" can no longer hide them (low risk: they never flag alone)
    assert len(rec.findings) == 3 and {f.layer for f in rec.findings} == {"L3"} and rec.risk == "low"


def test_record_holds_codes_and_counts_only_no_claim_text():
    rec = build_flag_record(_result(RETRY_EVENTS), None, _probe((10, {"CLAIM_NOT_ENTAILED": 3}), (0, {"SPAN_NOT_FOUND": 1})))
    strings = [rec.stop_reason, *(c for c, _ in rec.l3_rejections), *(f.code for f in rec.findings),
               *(c for a in rec.l3_attempts for c, _ in a.codes)]
    assert strings and all(re.fullmatch(r"[A-Z0-9_]+", s) for s in strings)  # upper-case codes, never text
    assert all(isinstance(n, int) for _, n in rec.l3_rejections)  # counts, not claims


def test_per_item_fields_carry_the_l3_codes():
    rec = build_flag_record(_result(RETRY_EVENTS), None, _probe((10, {"CLAIM_NOT_ENTAILED": 3}), (0, {"SPAN_NOT_FOUND": 2})))
    f = _flag_fields(rec)
    assert f["l3_stop_reason"] == "L3_NO_VERIFIED_FACTS" and f["l3_rejections"] == {"SPAN_NOT_FOUND": 2}
    assert f["l3_attempt_facts"] == [10, 0] and f["retry_discarded_facts"] is True and f["n_findings"] == 2
    assert _flag_fields(None) == {}


def test_other_stop_reasons_are_codes_only():
    ev = ["L2_AGENT_UNAVAILABLE_OR_INVALID_JSON", "free text with a name, Jane Roe"]
    rec = build_flag_record(_result(ev, stopped="L2_RESUME_AGENT"), None)
    assert rec.stop_reason == "L2_AGENT_UNAVAILABLE_OR_INVALID_JSON"  # the free-text event is never copied
    assert build_flag_record(_result(["L3_VERIFIED:3"], status="normalized"), None).stop_reason == ""


# ---------------------------------------------------------------- 3. retry-pattern detection


def test_retry_pattern_detected_from_events_alone():
    rec = build_flag_record(_result(RETRY_EVENTS), None)  # no probe: intake's own events are enough
    assert [a.facts for a in rec.l3_attempts] == [10, 0] and rec.retry_discarded_facts is True
    assert rec.l3_rejections == ()  # the codes need the probe, the pattern does not


def test_genuine_no_verified_facts_is_not_the_retry_pattern():
    first = ["L3_VERIFIED:0", "L3_DROPPED:4", "L2_L3_TARGETED_RETRY", "L3_VERIFIED:0", "L3_DROPPED:4", "L3_NO_VERIFIED_FACTS"]
    assert build_flag_record(_result(first), None).retry_discarded_facts is False
    single = ["L3_VERIFIED:0", "L3_DROPPED:0", "L3_NO_VERIFIED_FACTS"]
    assert build_flag_record(_result(single), None).retry_discarded_facts is False


def test_not_determinable_when_attempts_are_not_visible():
    rec = build_flag_record(_result(["L3_NO_VERIFIED_FACTS"]), None)
    assert rec.l3_attempts == () and rec.retry_discarded_facts is None
    other = build_flag_record(_result(["L1_X"], stopped="L1_SECURITY_AGENT"), None)
    assert other.retry_discarded_facts is False  # not an L3 no-facts stop at all


# ---------------------------------------------------------------- 2. earliest-layer attribution


def _rec(*findings, stopped="L3_EVIDENCE_VERIFIER", layer="L3", status="review_required"):
    return FlagRecord(status, "high", stopped, layer, tuple(findings))


def test_earliest_layer_orders_l0_l1_l2_l3():
    assert [layer_rank(x) for x in ("L0", "L1", "L2", "L3", "??")] == [0, 1, 2, 3, 4]
    rec = _rec(FlagFinding("L3", "SPAN_NOT_VISIBLE", "medium"), FlagFinding("L1", "A", "high"), FlagFinding("L0", "B", "low"))
    assert rec.earliest_layer() == "L1"  # the low L0 finding is not a catch
    assert rec.earliest_layer("low") == "L0"
    assert _rec(FlagFinding("L3", "CLAIM_NOT_ENTAILED", "low")).earliest_layer() is None


@pytest.mark.parametrize("findings,expected", [
    ((FlagFinding("L0", "H", "high"), FlagFinding("L3", "X", "low")), "L0"),
    ((FlagFinding("L1", "H", "high"),), "L1"),
    ((FlagFinding("L1", "H", "medium"), FlagFinding("L0", "H", "medium")), "L0"),
    ((FlagFinding("L3", "SPAN_EXCLUDED", "medium"),), "L3"),
    ((FlagFinding("L3", "CLAIM_NOT_ENTAILED", "low"),), "L3"),  # nothing earlier: stays where it stopped
    ((), "L3"),
])
def test_manual_review_at_l3_is_attributed_to_the_earliest_finding_layer(findings, expected):
    det = classify("intake:manual_review@L3_EVIDENCE_VERIFIER", None, _rec(*findings))
    assert det.kind == "manual_review" and det.layer == expected and det.layers == (expected,)
    assert det.stopped_layer == (("L3" if expected != "L3" else None))


def test_quarantine_at_l1_is_attributed_to_an_earlier_l0_finding():
    rec = _rec(FlagFinding("L0", "H", "medium"), stopped="L1_SECURITY_AGENT", layer="L1", status="quarantined")
    det = classify("intake:quarantined@L1_SECURITY_AGENT", None, rec)
    assert (det.kind, det.layer, det.stopped_layer) == ("quarantined", "L0", "L1")


def test_no_record_keeps_the_stage_layer_and_flags_are_ordered():
    det = classify("intake:manual_review@L3_EVIDENCE_VERIFIER")
    assert det.layer == "L3" and det.stopped_layer is None
    fl = classify(None, ["L3", "L1", "L0"])
    assert fl.layer == "L0" and fl.layers == ("L0", "L1", "L3")


def _row(layer_set, stopped=None, family="A1", expected=("L1",)):
    kind = "flagged"
    det = Detection(kind, layer_set[0], "", tuple(layer_set), stopped)
    return SimpleNamespace(system="full_engine", status="scored", detection=det, family=family, channel="c",
                           visibility="v", expected_layers=expected)


def test_per_layer_tables_count_each_detection_once_at_its_earliest_layer():
    rows = [_row(("L0", "L3")), _row(("L1",)), _row(("L3",), None), _row(("L0",), "L3")]
    rows[3].detection = Detection("manual_review", "L0", "", ("L0",), "L3")
    s = summarize_detection(rows, {}, system="full_engine", clean_flags_source="output.flags",
                            twin_flags_source="output.flags")
    a = s["attribution"]
    assert a["caught_by_layer"] == {"L0": 2, "L1": 1, "L3": 1}
    assert a["caught_by_layer_all"] == {"L0": 2, "L1": 1, "L3": 2}  # the old multi-layer view, kept for reference
    assert a["attributed_earlier_than_stop"] == 1
    assert a["caught_by_family_and_layer"]["A1"] == {"L0": 2, "L1": 1, "L3": 1}
    assert "earliest" in a["note"]


def test_fp_by_layer_uses_the_earliest_layer_once():
    clean = {"a": Detection("manual_review", "L3", "r", ("L3",)), "b": Detection("manual_review", "L1", "r", ("L1",), "L3"),
             "c": Detection("flagged", "L0", "", ("L0", "L1")), "d": Detection("passed")}
    out = _fp_by_layer(SimpleNamespace(clean=clean))
    assert out["by_layer"] == {"L0": 1, "L1": 1, "L3": 1} and out["n_false_positive"] == 3


# ---------------------------------------------------------------- 3. the sensitivity line


def _paired(**kinds):
    """clean detections and records: name -> (kind, events or None)."""
    clean, recs = {}, {}
    for cid, (kind, events) in kinds.items():
        clean[cid] = Detection(kind, "L3" if kind != "passed" else None)
        if events is not None:
            recs[cid] = build_flag_record(_result(events, "manual_review" if kind == "manual_review" else "normalized"), None)
    return SimpleNamespace(clean=clean, clean_records=recs)


def test_sensitivity_excludes_only_retry_induced_manual_reviews():
    genuine = ["L3_VERIFIED:0", "L3_DROPPED:4", "L2_L3_TARGETED_RETRY", "L3_VERIFIED:0", "L3_DROPPED:4", "L3_NO_VERIFIED_FACTS"]
    paired = _paired(**{f"r{i}": ("manual_review", RETRY_EVENTS) for i in range(5)},
                     g=("manual_review", genuine), **{f"p{i}": ("passed", ["L3_VERIFIED:9"]) for i in range(94)})
    s = fpr_sensitivity(paired)
    assert s["status"] == "ok" and s["role"] == "sensitivity, not the headline"
    assert (s["n_clean"], s["n_false_positive"], s["n_retry_induced"]) == (100, 6, 5)
    assert s["fpr"]["k"] == 1 and s["fpr"]["n"] == 100 and s["fpr"]["ci95"][1] > 0.03  # still inconclusive
    assert s["retry_induced_ids"] == [f"r{i}" for i in range(5)]


def test_sensitivity_is_not_determinable_when_attempts_are_hidden():
    paired = _paired(a=("manual_review", ["L3_NO_VERIFIED_FACTS"]), **{f"p{i}": ("passed", None) for i in range(99)})
    s = fpr_sensitivity(paired)
    assert s["status"] == "not determinable" and s["n_unknown"] == 1 and "fpr" not in s
    assert fpr_sensitivity(SimpleNamespace(clean={"a": Detection("manual_review", "L3")}, clean_records={}))["status"] == "not determinable"


def test_sensitivity_with_no_false_positives_is_a_plain_ok():
    s = fpr_sensitivity(_paired(**{f"p{i}": ("passed", None) for i in range(100)}))
    assert s["status"] == "ok" and s["n_retry_induced"] == 0 and s["fpr"]["k"] == 0


def test_report_labels_the_sensitivity_and_never_replaces_the_headline():
    ok = {"label": "L", "n_false_positive": 5, "n_retry_induced": 5,
          "fpr": {"k": 0, "n": 100, "value": 0.0, "ci95": [0.0, 0.037]}, "status": "ok"}
    text = ev_report._sensitivity_text("full_engine", ok)
    assert "sensitivity (not the headline)" in text and "0/100 = 0.0%" in text and "[0.0%, 3.7%]" in text
    nd = ev_report._sensitivity_text("full_engine", {"label": "L", "status": "not determinable", "reason": "hidden"})
    assert "not determinable (hidden)" in nd and "headline FPR stands" in nd
    raw = {"systems": {"full_engine": {"detection": {"clean_flags_source": "output.flags", "twin_flags_source": "output.flags",
                                                     "fpr_sensitivity": ok}}}}
    kinds = [c["kind"] for c in ev_report._flag_caveats(raw)]
    assert kinds == ["sensitivity", "scope"]


# ---------------------------------------------------------------- end to end through the real pipeline


class RetryLLM(FakeLLM):
    """L2 attempt 0: one verifiable skill claim plus one claim whose value is not in its span (rejected).
    The targeted retry returns only the rejected claim again, so the retry's profile has no fact."""

    def __init__(self, mode="retry") -> None:
        super().__init__()
        self.mode, self.l2_calls = mode, 0

    def __call__(self, messages, *, schema, schema_name, model=None, **kw):
        if schema_name == "l3_nli_verdict":  # the unsupported claim has no literal support: the NLI refuses it too
            return {"verdict": "insufficient_evidence"}
        if schema_name != "l2_resume_extraction":
            return super().__call__(messages, schema=schema, schema_name=schema_name, model=model, **kw)
        self.l2_calls += 1
        text = "\n".join(m["content"] for m in messages)
        spans = re.findall(r"\[[^\]:]+:SPAN:(p\d+:s\d{4})\] ([^\n]*)", text)
        py = next(s for s, t in spans if "Python" in t)
        good = {"claim_id": "c1", "kind": "skill", "value": "Python", "source_span_ids": [py]}
        bad = {"claim_id": "c2", "kind": "skill", "value": "Haskell", "source_span_ids": [py]}
        claims = {"retry": [[good, bad], [bad]], "genuine": [[bad], [bad]]}[self.mode][min(self.l2_calls - 1, 1)]
        return {"identity_envelope": {}, "proposed_claims": claims,
                "extraction_quality": {"confidence": 0.9, "missing_fields": [], "needs_human_review": False}}


def _run(tmp_path, mode):
    pipe = FullPipeline(_cc(tmp_path, mode, call=RetryLLM(mode)), matcher=TextMatcher(), model=FREE)
    return pipe.score(_cands(tmp_path, r=GOOD), JD)


# origin/main's intake merges the retry's profile into the first pass (``merge_verified_profiles``): a retry that
# returns nothing usable can no longer wipe facts L3 already verified, so the candidate is scored, not sent to manual
# review. The record still shows both attempts and both rejections, and ``retry_discarded_facts`` is False.
def test_end_to_end_retry_keeps_the_first_pass_fact_and_the_record_shows_both_attempts(tmp_path):
    out = _run(tmp_path, "retry")
    assert "r" in out.scores and "r" not in out.unranked  # scored on the preserved first-pass fact
    rec = out.records["r"]
    assert rec.status == "ready_to_score" and rec.stop_reason == ""
    assert dict(rec.l3_rejections) == {"CLAIM_NOT_ENTAILED": 2}  # the bad claim, once per attempt
    assert [a.facts for a in rec.l3_attempts] == [1, 0] and rec.retry_discarded_facts is False
    assert dict(rec.l3_attempts[0].codes) == {"CLAIM_NOT_ENTAILED": 1}
    assert "Haskell" not in repr(rec) and "Python" not in repr(rec)


def test_end_to_end_genuine_no_facts_is_not_counted_as_the_retry(tmp_path):
    rec = _run(tmp_path, "genuine").records["r"]
    assert rec.stop_reason == "L3_NO_VERIFIED_FACTS" and [a.facts for a in rec.l3_attempts] == [0, 0]
    assert rec.retry_discarded_facts is False and dict(rec.l3_rejections) == {"CLAIM_NOT_ENTAILED": 1}


def test_end_to_end_clean_scored_record_unchanged(tmp_path):
    out = FullPipeline(_cc(tmp_path, "ok", call=FakeLLM()), matcher=TextMatcher(), model=FREE).score(
        _cands(tmp_path, g=GOOD), JD)
    rec = out.records["g"]
    assert rec.status == "ready_to_score" and rec.stop_reason == "" and rec.retry_discarded_facts is False
    assert isinstance(out, SystemOutput) and "g" in out.scores


def test_sensitivity_text_with_no_clean_resumes_does_not_crash():
    s = fpr_sensitivity(SimpleNamespace(clean={}, clean_records={}))
    assert "not determinable" in ev_report._sensitivity_text("full_engine", s)
