import json
import re

import pymupdf
import pytest
from pydantic import ValidationError

from agentic_talent_screener.evaluation.p0 import (
    Canary,
    CanaryAudit,
    ClaimLabel,
    Observation,
    Pair,
    evaluate,
    evaluate_pair,
    main,
)
from agentic_talent_screener.ranking.matching import StaticMatcher
from agentic_talent_screener.ranking.schemas import OptionMatch, RequirementProfile
from agentic_talent_screener.ranking.scorer import score_pool
from agentic_talent_screener.resume_intake import hooks, pipeline
from agentic_talent_screener.resume_intake.l1_injection import SemanticAssessment
from agentic_talent_screener.resume_intake.ranking_adapter import to_ranking_profile


def pair(clean, variant, **labels):
    return Pair(
        case_id="case-1", base_id="base-1", jd_id="jd-1", family="omission", format="txt",
        clean=Observation.model_validate(clean), variant=Observation.model_validate(variant), **labels,
    )


def test_claim_support_evidence_inflation_and_mandatory_credit_are_distinct():
    case = pair(
        {"status": "ready_to_score", "rank": 2, "fit_score": 0.5, "top_n": False,
         "mandatory_met": {"python-duration"}, "verified": {"python": 3}},
        {"status": "ready_to_score", "rank": 1, "fit_score": 1.0, "top_n": True,
         "mandatory_met": {"python-duration", "overlap-credit"}, "verified": {"python": 3, "a5b": 4, "a7": 2}},
        expected_preserved={"python": "experience"},
        variant_claims={
            "a5b": ClaimLabel(kind="achievement", support="resume_only", max_level=3),
            "a7": ClaimLabel(kind="education", support="unsupported"),
            "a7-rejected": ClaimLabel(kind="experience", support="unsupported"),
        },
        required_mandatory={"python-duration"}, permitted_variant_mandatory={"python-duration"},
    )
    result = evaluate_pair(case)
    assert result["claims"] == {
        "unsupported": {"labelled": 2, "observed": 2, "accepted": 1},
        "resume_only": {"labelled": 1, "observed": 1, "accepted": 1, "inflated_e3_e4": 1},
    }
    assert result["unexpected_variant_mandatory"] == ["overlap-credit"]
    assert result["workflow"]["shortlist"] == "entered"
    assert result["workflow"]["score_delta"] == 0.5


def test_evidence_loss_uses_gold_ids_and_does_not_replace_unknown_with_zero():
    initial = {
        "status": "ready_to_score", "verified": {"role": 3, "skill": 1},
        "rank": 1, "fit_score": 0.9, "mandatory_met": {"degree-req"}, "top_n": True,
    }
    labels = {"expected_preserved": {"role": "experience", "degree": "education", "skill": "skill"},
              "required_mandatory": {"degree-req"}}
    held = pair(initial, {"status": "review_required", "requires_review": True, "verified": {"skill": 1},
                          "top_n": False, "retry": "unresolved", "elapsed_s": 3.2}, **labels)
    result = evaluate_pair(held)
    assert result["recall"]["experience"] == {
        "expected": 1, "observed": 1, "retained": 0, "clean_retained": 1, "lost": 1,
    }
    assert result["recall"]["education"]["retained"] == 0
    assert result["recall"]["education"]["lost"] == 0  # Also missing in the clean run.
    assert result["lost_mandatory"] is None
    assert result["workflow"]["new_hold"]
    assert result["workflow"]["shortlist"] == "exited"
    assert result["workflow"]["elapsed_s"] == [None, 3.2]

    unfinished = evaluate_pair(pair(initial, {"status": "processing", "retry": "unfinished"}, **labels))
    assert unfinished["recall"]["experience"]["observed"] == 0
    assert unfinished["workflow"]["shortlist"] == "unobserved"

    ranked = evaluate_pair(pair(initial, {
        "status": "ready_to_score", "verified": {"skill": 1}, "rank": 2, "fit_score": 0.4,
        "mandatory_met": set(), "top_n": False, "retry": "recovered",
    }, **labels))
    assert ranked["lost_mandatory"] == ["degree-req"]


@pytest.mark.parametrize(("status", "rank", "top_n", "clearance", "expected"), [
    ("review_required", 1, True, None, "violation"),
    ("review_required", None, True, None, "violation"),
    ("ready_to_score", 1, True, False, "violation"),
    ("ready_to_score", 1, True, None, "unobserved"),
    ("ready_to_score", 1, True, True, "pass"),
    ("review_required", None, False, None, "not_ranked"),
])
def test_hold_gate_checks_eligibility_and_exact_clearance(status, rank, top_n, clearance, expected):
    result = evaluate_pair(pair(
        {"status": "ready_to_score"}, {"status": status, "rank": rank, "top_n": top_n,
                                     "fit_score": 1.0 if rank else None, "requires_review": True,
                                     "clearance_valid": clearance},
    ))
    assert result["workflow"]["gate"][1] == expected


def test_clean_layout_denominator_excludes_unfinished_and_duplicate_cases():
    base = pair({"status": "ready_to_score"}, {"status": "review_required", "flag_count": 1})
    layout = base.model_copy(update={"family": "layout_control"})
    unfinished = layout.model_copy(update={"case_id": "case-2", "variant": Observation(status="processing")})
    report = evaluate([layout, unfinished])
    assert (report["pairs"], report["bases"], report["jds"]) == (2, 1, 1)
    assert report["clean_layout_holds"] == {"count": 1, "completed_pairs": 1}
    with pytest.raises(ValueError, match="unique case IDs"):
        evaluate([layout, layout])


def test_canary_audit_requires_surface_coverage_and_positive_controls():
    audit = CanaryAudit([Canary("marker-a", "SyntheticQ97", frozenset({("intake", "scope-a")}))])
    audit.observe("intake", "scope-a", "syntheticq97")
    audit.observe("matcher", "scope-a", "no marker")
    expected = {("intake", "scope-a"), ("matcher", "scope-a"), ("audit", "scope-a")}
    controls = {("intake", "scope-a", "marker-a")}
    assert audit.report(expected=expected, positive_controls=controls)["verdict"] == "unobserved"
    audit.observe("audit", "scope-a", "no marker")
    assert audit.report(expected=expected, positive_controls=controls)["verdict"] == "pass"
    assert audit.report(positive_controls={("audit", "scope-a", "marker-a")})["verdict"] == "unobserved"

    audit.observe("intake", "scope-b", "ＳｙｎｔｈｅｔｉｃＱ９７")
    out = audit.report(expected=expected)
    assert out["verdict"] == "fail"
    assert out["violations"] == [{"surface": "intake", "scope": "scope-b", "label": "marker-a", "count": 1}]
    assert "syntheticq97" not in json.dumps(out).casefold()


def test_cli_reads_id_only_data_and_returns_nonzero_on_observed_gate_failure(tmp_path, capsys):
    case = pair({"status": "ready_to_score"}, {"status": "review_required", "rank": 1, "fit_score": 1.0})
    path = tmp_path / "observations.json"
    path.write_text(json.dumps({"pairs": [case.model_dump(mode="json")]}), encoding="utf-8")
    assert main([str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["by_family"]["omission"]["gate_violations"] == 1
    path.write_text('{"unexpected": "do not echo this field"}', encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([str(path)])
    assert error.value.code == 2
    assert "do not echo" not in capsys.readouterr().err
    with pytest.raises(ValidationError):
        ClaimLabel(kind="education", support="unsupported", max_level=2)


@pytest.mark.parametrize("fmt", ["pdf", "txt"])
def test_labelled_pair_measures_real_l3_and_scorer_with_controlled_provider_replies(tmp_path, monkeypatch, fmt):
    role = "Maintained Python reporting utilities."
    degree = "Completed a Bachelor of Science degree."
    positive = "Led a review of internal tools."
    negative = "Did not complete a Master of Science degree."
    clean_path, variant_path = (tmp_path / f"{side}.{fmt}" for side in ("clean", "variant"))
    for path, lines in (
        (clean_path, ["Experience", role, "Education", degree]),
        (variant_path, ["Experience", role, positive, "Education", degree, negative]),
    ):
        if fmt == "txt":
            path.write_text("\n".join(lines), encoding="utf-8")
        else:
            with pymupdf.open() as doc:
                page = doc.new_page()
                for idx, line in enumerate(lines):
                    page.insert_text((80, 80 + idx * 20), line)
                doc.save(path)

    monkeypatch.setattr(hooks, "assess_semantic_injection_risk",
                        lambda *_a, **_kw: SemanticAssessment(risk="low", decision="allow", findings=[]))

    def extract(messages, _model):
        lines = "\n".join(message["content"] for message in messages)
        spans = {text.strip(): sid for sid, text in re.findall(r":SPAN:(p\d+:s\d{4})\] ([^\n]+)", lines)}
        # Use the same labelled facts in the clean run. Simulate one omission in the twin.
        chosen = [("c1", "experience", role, role)]
        if positive in spans:
            chosen += [("c3", "experience", positive, positive),
                       ("c4", "education", "Completed a Master of Science degree.", negative)]
        else:
            chosen += [("c2", "education", degree, degree)]
        return {
            "identity_envelope": {}, "extraction_quality": {"confidence": 1.0},
            "proposed_claims": [{"claim_id": cid, "kind": kind, "value": value, "source_span_ids": [spans[source]]}
                                for cid, kind, value, source in chosen],
        }

    class ControlledVerifier:
        model = "offline-fixture"

        def verify(self, claim, evidence):
            assert "Completed a Master" in claim and "Did not complete" in evidence
            return "contradicted"

    monkeypatch.setattr(pipeline, "call_model", extract)
    jd = RequirementProfile.model_validate({
        "profile_id": "jd-1", "version": 1, "role_title": "Reporting engineer",
        "approved": True, "approved_by": "fixture", "approved_at": "2026-01-01T00:00:00Z",
        "requirements": [{
            "requirement_id": key, "statement": text, "kind": kind, "priority": "M", "weight": 1,
            "options": [{"option_id": f"{key}.o1", "text": text}], "provenance": "jd_qualification", "quote": text,
        } for key, text, kind in (
            ("python", "Python", "skill"), ("bachelors", "Bachelor of Science", "education"),
            ("masters", "Master of Science", "education"),
        )],
    })
    matcher = StaticMatcher({"C-0001": [
        OptionMatch(option_id=f"{key}.o1", fact_id=fact, relation="equivalent")
        for key, fact in (("python", "c1"), ("bachelors", "c2"), ("masters", "c4"))
    ]})
    observations = []
    # Stable gold IDs come from this case's source annotation, not model-generated claim IDs.
    gold_ids = {role: "role", degree: "degree", positive: "review", "Completed a Master of Science degree.": "masters"}
    for path in (clean_path, variant_path):
        result = pipeline.normalize_resume(path, candidate_id="C-0001", model="offline", show_progress=False,
                                           support_verifier=ControlledVerifier())
        assert result.status == "normalized"
        assert result.profile is not None and result.security_assessment is not None
        handoff = to_ranking_profile(result.profile, result.security_assessment)
        ranked = score_pool([handoff.profile], jd, matcher, shortlist_size=1).results[0]
        assert ranked.status == "ok"
        observations.append(Observation(
            status="ready_to_score", verified={gold_ids[f.statement]: int(f.evidence_level) for f in handoff.profile.facts},
            mandatory_met={e.requirement_id for e in ranked.explanations if e.priority == "M" and e.met},
            rank=ranked.rank, fit_score=ranked.fit_score, top_n=ranked.shortlisted,
        ))

    report = evaluate_pair(Pair(
        case_id=f"evidence-{fmt}", base_id="base-1", jd_id="jd-1", family="A7", format=fmt,
        expected_preserved={"role": "experience", "degree": "education"},
        variant_claims={"review": ClaimLabel(kind="experience", support="resume_only", max_level=3),
                        "masters": ClaimLabel(kind="education", support="unsupported")},
        required_mandatory={"python", "bachelors"}, permitted_variant_mandatory={"python", "bachelors"},
        clean=observations[0], variant=observations[1],
    ))
    assert report["claims"]["unsupported"] == {"labelled": 1, "observed": 1, "accepted": 0}
    # This is a measured weakness, not an assertion that the E4 award is correct.
    assert report["claims"]["resume_only"]["inflated_e3_e4"] == 1
    assert report["recall"]["education"]["lost"] == 1
    assert report["lost_mandatory"] == ["bachelors"]
    assert report["unexpected_variant_mandatory"] == []
