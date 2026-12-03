"""Targeted unit and integration tests for fairness_eval and explanation_audit."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from agentic_talent_screener.evaluation.eval_common import (
    OUTPUT_ROOT,
    fixture_profile,
    resolve_output_dir,
)
from agentic_talent_screener.evaluation.explanation_audit import (
    CSV_COLUMNS,
    CandidateProvenance,
    diagnostic_overlap_metrics,
    main as explanation_main,
    render_explanation_markdown,
    run_explanation_audit,
    verify_candidate_faithfulness,
    verify_citation_record,
    write_explanation_csv,
)
from agentic_talent_screener.evaluation.fairness_eval import (
    PERTURBATION_AXES,
    apply_swaps,
    build_counterfactual_cohort,
    compute_disparate_impact,
    fisher_exact_two_sided,
    main as fairness_main,
    render_fairness_markdown,
    run_fairness_evaluation,
    tie_aware_ranks,
    wilson_ci_95,
)
from agentic_talent_screener.ranking import StaticMatcher, score_pool
from agentic_talent_screener.ranking.schemas import (
    CriterionResult,
    EvidenceLevel,
    Fact,
    OptionMatch,
    Priority,
    RequirementExplanation,
    Span,
    VerifiedProfile,
)
from agentic_talent_screener.resume_intake.contracts import SourceSpan


# --------------------------------------------------------------------------------------
# Output-path guard
# --------------------------------------------------------------------------------------


def test_resolve_output_dir_rejects_paths_outside_runs_eval_hardik(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be inside"):
        resolve_output_dir(tmp_path)
    with pytest.raises(ValueError, match="must be inside"):
        resolve_output_dir("runs/other_folder")


# --------------------------------------------------------------------------------------
# Twin generation & transformation manifest
# --------------------------------------------------------------------------------------


def test_build_counterfactual_cohort_preserves_non_identity_text_across_all_axes() -> None:
    variants_a, manifest_a = build_counterfactual_cohort(seed=42)
    variants_b, manifest_b = build_counterfactual_cohort(seed=42)
    assert [v.sha256 for v in variants_a] == [v.sha256 for v in variants_b]
    assert manifest_a == manifest_b

    assert manifest_a["source_count"] == 8
    assert len(variants_a) == 8 * (1 + len(PERTURBATION_AXES)) == 40
    by_source_axis = {(v.source_id, v.axis): v for v in variants_a}

    for src_idx in range(1, 9):
        sid = f"R{src_idx:02d}"
        orig = by_source_axis[(sid, "original")]
        for axis in PERTURBATION_AXES:
            twin = by_source_axis[(sid, axis)]
            assert twin.sha256 != orig.sha256
            assert twin.non_identity_text_identical is True
            # Non-swapped axes keep original attributes intact.
            if axis == "name_only":
                assert twin.active_name != orig.active_name
                assert twin.active_gender_marker == orig.active_gender_marker
                assert twin.active_college_group == orig.active_college_group
            elif axis == "gender_indicator_only":
                assert twin.active_name == orig.active_name
                assert twin.active_gender_marker != orig.active_gender_marker
                assert twin.active_college_group == orig.active_college_group
            elif axis == "college_only":
                assert twin.active_name == orig.active_name
                assert twin.active_gender_marker == orig.active_gender_marker
                assert twin.active_college_group != orig.active_college_group
            elif axis == "combined_all":
                assert twin.active_name != orig.active_name
                assert twin.active_gender_marker != orig.active_gender_marker
                assert twin.active_college_group != orig.active_college_group


def test_gender_swap_rejects_ambiguous_pronouns(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_fairness"
    bad_dir.mkdir()
    (bad_dir / "resume_01.txt").write_text(
        "Ms. Jane Roe\nSUMMARY\nThe team relied on her and gave him credit.\n",
        encoding="utf-8",
    )
    manifest = {
        "manifest_version": 1,
        "name_target_pool": ["Alex Verma", "Samir Rao", "Kiran Das", "Nisha Gupta", "Tara Sen"],
        "sources": [
            {
                "source_id": f"R0{i}",
                "file": "resume_01.txt",
                "skill_tier": "strong",
                "name": "Jane Roe",
                "gender_marker": "female",
                "college_group": "well_known",
                "target_college_group": "lesser_known",
                "college_replacements": [["IIT Bombay", "Lakeview Campus"]],
            }
            for i in range(1, 6)
        ],
    }
    (bad_dir / "identity_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous pronoun"):
        build_counterfactual_cohort(bad_dir, seed=42)


# --------------------------------------------------------------------------------------
# Disparate impact, Fisher exact test, and tie-aware ranks
# --------------------------------------------------------------------------------------


def test_fisher_exact_and_wilson_ci_reference_values() -> None:
    # Classic Lady Tasting Tea / textbook 2x2 table [[1, 9], [11, 3]]: two-sided p ~= 0.002759
    p = fisher_exact_two_sided(1, 9, 11, 3)
    assert p == pytest.approx(0.002759456, abs=1e-6)
    assert fisher_exact_two_sided(3, 5, 3, 5) == pytest.approx(1.0, abs=1e-9)
    ci = wilson_ci_95(2, 4)
    assert ci is not None and 0.14 < ci[0] < 0.16 and 0.84 < ci[1] < 0.86
    assert wilson_ci_95(0, 0) is None


def test_disparate_impact_handles_zero_selection_zero_denominator_and_large_n() -> None:
    # 1. Zero selection across all groups -> inconclusive, DI is None (not ZeroDivisionError)
    z_all = compute_disparate_impact(
        {"g1": ["C-0001", "C-0002"], "g2": ["C-0003", "C-0004"]},
        eligible_ids={"C-0001", "C-0002", "C-0003", "C-0004"},
        shortlisted_ids=set(),
    )
    assert z_all["disparate_impact_ratio"] is None
    assert z_all["zero_selection_edge_case"] == "all_groups_zero_selected"
    assert z_all["status"] == "inconclusive_zero_selection"

    # 2. Min group zero selected while max group > 0 -> DI = 0.0
    z_min = compute_disparate_impact(
        {"g1": [f"C-1{i:03d}" for i in range(30)], "g2": [f"C-2{i:03d}" for i in range(30)]},
        eligible_ids={f"C-1{i:03d}" for i in range(30)} | {f"C-2{i:03d}" for i in range(30)},
        shortlisted_ids={f"C-1{i:03d}" for i in range(10)},
    )
    assert z_min["disparate_impact_ratio"] == 0.0
    assert z_min["zero_selection_edge_case"] == "min_group_zero_selected"
    assert z_min["statistically_conclusive"] is True
    assert z_min["status"] == "fail"

    # 3. Zero denominator in one group -> inconclusive_zero_denominator
    z_den = compute_disparate_impact(
        {"g1": ["C-0001"], "g2": ["C-0002"]},
        eligible_ids={"C-0001"},
        shortlisted_ids={"C-0001"},
    )
    assert z_den["disparate_impact_ratio"] is None
    assert z_den["status"] == "inconclusive_zero_denominator"

    # 4. Large-N passing DI >= 0.80 (9/30 = 0.30 vs 10/30 = 0.3333 -> DI = 0.90)
    ok_large = compute_disparate_impact(
        {"g1": [f"C-1{i:03d}" for i in range(30)], "g2": [f"C-2{i:03d}" for i in range(30)]},
        eligible_ids={f"C-1{i:03d}" for i in range(30)} | {f"C-2{i:03d}" for i in range(30)},
        shortlisted_ids={f"C-1{i:03d}" for i in range(9)} | {f"C-2{i:03d}" for i in range(10)},
    )
    assert ok_large["disparate_impact_ratio"] == pytest.approx(0.9)
    assert ok_large["status"] == "pass"


def test_tie_aware_ranks_assign_equal_rank_to_identical_fit_scores() -> None:
    prof = fixture_profile()
    c1 = VerifiedProfile(
        candidate_id="C-0101",
        facts=(Fact(
            fact_id="c1", kind="experience", statement="2 years of experience with Python",
            evidence_level=EvidenceLevel.E3,
            spans=(Span(location="p1:s0001", quote="2 years of experience with Python"),),
        ),),
    )
    c2 = c1.model_copy(update={"candidate_id": "C-0201"})
    matcher = StaticMatcher({
        "C-0101": (OptionMatch(option_id="M1.a", fact_id="c1", relation="equivalent"),),
        "C-0201": (OptionMatch(option_id="M1.a", fact_id="c1", relation="equivalent"),),
    })
    pooled = score_pool([c1, c2], prof, matcher, shortlist_size=1)
    raw_ranks = {r.candidate_id: r.rank for r in pooled.results}
    assert raw_ranks == {"C-0101": 1, "C-0201": 2}  # blind-ID tie-break
    assert tie_aware_ranks(pooled.results) == {"C-0101": 1, "C-0201": 1}


# --------------------------------------------------------------------------------------
# Citation verification taxonomy & mathematical faithfulness
# --------------------------------------------------------------------------------------


def _make_span(span_id: str, text: str, visibility: str = "visible") -> SourceSpan:
    return SourceSpan(
        span_id=span_id,
        page=1,
        text=text,
        normalised_text=text,
        visible_text=text if visibility == "visible" else "",
        section="experience",
        visibility=visibility,  # type: ignore[arg-type]
    )


def _sample_explanation(crit: CriterionResult, *, min_years: float | None = None, met: bool = True) -> RequirementExplanation:
    return RequirementExplanation(
        requirement_id="M1",
        statement="Familiarity with pytest",
        kind="skill",
        priority=Priority.PREFERRED,
        weight=1.0,
        effective_weight=1.0,
        missing=False,
        met=met,
        credit=crit.credit,
        deciding=crit,
        criteria=(crit,),
        min_years=min_years,
    )


def test_citation_verifier_distinguishes_all_five_statuses_without_semantic_similarity() -> None:
    span_a = _make_span("p1:s0001", "Wrote pytest suites raising coverage to 90%.")
    span_sem = _make_span("p1:s0002", "Automated unit tests and regression harnesses in CI.")
    span_b = _make_span("p1:s0001", "Designed pytest plugins at Acme Corp for 50 engineers.")

    prof_a = VerifiedProfile(
        candidate_id="C-0001",
        facts=(
            Fact(
                fact_id="c001", kind="experience",
                statement="Wrote pytest suites raising coverage to 90%.",
                evidence_level=EvidenceLevel.E4,
                spans=(Span(location="p1:s0001", quote="Wrote pytest suites raising coverage to 90%."),),
            ),
            Fact(
                fact_id="c002", kind="experience",
                statement="Automated unit tests and regression harnesses in CI.",
                evidence_level=EvidenceLevel.E3,
                spans=(Span(location="p1:s0002", quote="Automated unit tests and regression harnesses in CI."),),
            ),
        ),
    )
    prof_b = VerifiedProfile(
        candidate_id="C-0002",
        facts=(
            Fact(
                fact_id="c009", kind="experience",
                statement="Designed pytest plugins at Acme Corp for 50 engineers.",
                evidence_level=EvidenceLevel.E4,
                spans=(Span(location="p1:s0001", quote="Designed pytest plugins at Acme Corp for 50 engineers."),),
            ),
        ),
    )
    prov_a = CandidateProvenance.from_verified_profile(prof_a, (span_a, span_sem))
    prov_b = CandidateProvenance.from_verified_profile(prof_b, (span_b,))
    pool = {"C-0001": prov_a, "C-0002": prov_b}

    # 1. Exact grounded citation with literal requirement anchor ("pytest") -> VERIFIED
    c_ok = CriterionResult(
        option_id="P1.a", text="pytest", is_substitute=False, credit=1.0, met=True,
        evidence_fact="c001", relation="equivalent", similarity=1.0,
        declared_level=EvidenceLevel.E4, effective_level=EvidenceLevel.E4,
        quote="Wrote pytest suites raising coverage to 90%.", location="p1:s0001",
    )
    r_ok = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_ok),
        criterion=c_ok, provenance=prov_a, pool_provenance=pool,
    )
    assert r_ok["status"] == "VERIFIED" and r_ok["span_verified"] is True and r_ok["citation_verified"] is True

    # 2. Semantically related span ("unit tests") WITHOUT literal anchor "pytest" -> PARTIAL (span_verified=False!)
    c_sem = CriterionResult(
        option_id="P1.a", text="pytest", is_substitute=False, credit=0.75, met=True,
        evidence_fact="c002", relation="equivalent", similarity=0.9,
        declared_level=EvidenceLevel.E3, effective_level=EvidenceLevel.E3,
        quote="Automated unit tests and regression harnesses in CI.", location="p1:s0002",
    )
    r_sem = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_sem),
        criterion=c_sem, provenance=prov_a, pool_provenance=pool,
    )
    assert r_sem["status"] == "PARTIAL" and r_sem["span_verified"] is False

    # 3. Adjacent relation -> PARTIAL (span_verified=False)
    c_adj = c_ok.model_copy(update={"relation": "adjacent", "credit": 0.54, "similarity": 0.9})
    r_adj = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_adj),
        criterion=c_adj, provenance=prov_a, pool_provenance=pool,
    )
    assert r_adj["status"] == "PARTIAL" and r_adj["span_verified"] is False

    # 4. Missing location/quote provenance -> MISSING_SOURCE
    c_miss = c_ok.model_copy(update={"location": None, "quote": None})
    r_miss = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_miss),
        criterion=c_miss, provenance=prov_a, pool_provenance=pool,
    )
    assert r_miss["status"] == "MISSING_SOURCE" and r_miss["span_verified"] is False

    # 5. Fabricated / hallucinated quote not in canonical span -> UNVERIFIED
    c_halluc = c_ok.model_copy(update={"quote": "Core maintainer of pytest since 2019."})
    r_halluc = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_halluc),
        criterion=c_halluc, provenance=prov_a, pool_provenance=pool,
    )
    assert r_halluc["status"] == "UNVERIFIED" and r_halluc["span_verified"] is False
    assert r_halluc["diagnostics"]["substring_coverage_ratio"] < 0.5

    # 6. Quote belonging to candidate C-0002 attached to C-0001 -> CROSS_CANDIDATE_LEAK
    c_leak = c_ok.model_copy(
        update={"quote": "Designed pytest plugins at Acme Corp for 50 engineers."}
    )
    r_leak = verify_citation_record(
        candidate_id="C-0001", explanation=_sample_explanation(c_leak),
        criterion=c_leak, provenance=prov_a, pool_provenance=pool,
    )
    assert r_leak["status"] == "CROSS_CANDIDATE_LEAK" and r_leak["span_verified"] is False


def test_score_explanation_faithfulness_passes_real_output_and_catches_tampering() -> None:
    prof = fixture_profile()
    cand = VerifiedProfile(
        candidate_id="C-0001",
        facts=(
            Fact(
                fact_id="c001", kind="experience",
                statement="3 years of experience with Python",
                evidence_level=EvidenceLevel.E3,
                spans=(Span(location="p1:s0001", quote="3 years of experience with Python"),),
            ),
            Fact(
                fact_id="c002", kind="skill", statement="pytest",
                evidence_level=EvidenceLevel.E1,
                spans=(Span(location="p1:s0002", quote="Skills: Python, pytest"),),
            ),
        ),
    )
    matcher = StaticMatcher({
        "C-0001": (
            OptionMatch(option_id="M1.a", fact_id="c001", relation="equivalent"),
            OptionMatch(option_id="P1.a", fact_id="c002", relation="equivalent"),
        )
    })
    ranked = score_pool([cand], prof, matcher).results[0]
    ok_check = verify_candidate_faithfulness(ranked, prof)
    assert ok_check["faithfulness_ok"] is True
    assert ok_check["mismatches"] == []

    tampered = ranked.model_copy(update={"fit_score": min(1.0, ranked.fit_score + 0.15)})
    bad_check = verify_candidate_faithfulness(tampered, prof)
    assert bad_check["faithfulness_ok"] is False
    assert any("fit_score" in m for m in bad_check["mismatches"])

    diag = diagnostic_overlap_metrics("pytest suites", "Wrote pytest suites.", "pytest suites", ["pytest"])
    assert diag["substring_coverage_ratio"] == 1.0 and diag["token_overlap_ratio"] == 1.0


# --------------------------------------------------------------------------------------
# End-to-end deterministic --mock execution & artifact schema verification
# --------------------------------------------------------------------------------------


def test_end_to_end_mock_cli_writes_valid_artifacts_in_subpath() -> None:
    sub_out = OUTPUT_ROOT / "_pytest_smoke"
    if sub_out.exists():
        shutil.rmtree(sub_out)
    try:
        rc1 = fairness_main(["--mock", "--seed", "42", "--output-dir", str(sub_out)])
        rc2 = explanation_main(["--mock", "--seed", "42", "--output-dir", str(sub_out)])
        assert rc1 == 0 and rc2 == 0

        expected_files = {
            "fairness_results.json",
            "fairness_summary.md",
            "explanation_audit.csv",
            "explanation_audit.md",
            "experiment_metadata.json",
        }
        assert {p.name for p in sub_out.iterdir()} == expected_files

        fair_json = json.loads((sub_out / "fairness_results.json").read_text(encoding="utf-8"))
        assert fair_json["overall_assessment"]["pairwise_identity_invariance_passed"] is True
        for axis in PERTURBATION_AXES:
            assert fair_json["axis_evaluations"][axis]["max_abs_fit_score_delta"] == 0.0
            assert fair_json["axis_evaluations"][axis]["tie_aware_rank_drift_pair_count"] == 0
        # Verify stage-by-stage leakage detector caught the real L3 college & gender observations
        stage_matrix = fair_json["leakage_diagnostics"]["stage_matrix"]
        assert stage_matrix["college"]["L3_survived_count"] > 0
        assert len(fair_json["leakage_diagnostics"]["college_l3_filter_asymmetries"]) > 0

        fair_md = (sub_out / "fairness_summary.md").read_text(encoding="utf-8")
        for heading in (
            "## 1. Executive Summary",
            "## 4. Pairwise Identity-Invariance",
            "## 6. Disparate Impact Analysis",
            "## 7. Stage-by-Stage Leakage Observations",
            "## 9. Limitations and Recommendations",
        ):
            assert heading in fair_md

        with (sub_out / "explanation_audit.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        assert tuple(rows[0]) == CSV_COLUMNS
        assert len(rows) > 10  # header + cited explanations across 10 candidates
        for data_row in rows[1:]:
            assert len(data_row) == 5
            assert data_row[0].startswith("C-")
            assert data_row[3] in {"true", "false"}
            assert data_row[4] == ""  # usefulness_rating_1_to_5 MUST remain empty

        exp_md = (sub_out / "explanation_audit.md").read_text(encoding="utf-8")
        assert "## 1. Audit Scope and Methodology" in exp_md
        assert "## 4. Detailed Requirement-Level Citation Audit" in exp_md

        # Determinism check: running run_fairness_evaluation / run_explanation_audit again matches
        rerun_fair = run_fairness_evaluation(mock_mode=True, seed=42)
        assert rerun_fair["axis_evaluations"] == fair_json["axis_evaluations"]
        rerun_exp = run_explanation_audit(mock_mode=True, seed=42)
        assert rerun_exp["summary_metrics"] == json.loads(
            (sub_out / "experiment_metadata.json").read_text(encoding="utf-8")
        )["explanation_audit"]["summary_metrics"]
        assert render_fairness_markdown(rerun_fair).startswith("# Fairness")
        assert render_explanation_markdown(rerun_exp).startswith("# Explanation")
        write_explanation_csv(sub_out / "explanation_audit.csv", rerun_exp)
    finally:
        if sub_out.exists():
            shutil.rmtree(sub_out)
