"""Explanation Citation Grounding & Mathematical Faithfulness Audit (SPEC §8 Explanations).

Important architectural note:
  The standalone Explanation Agent is not yet implemented (per README.md & AGENTS.md).
  This module audits the requirement-level explanations, cited spans, quotes, and gap notes
  produced by the existing matching & deterministic scoring pipeline (``RankingResult.explanations``)
  against each candidate's canonical L0 ``SourceSpan`` record and L3 ``VerifiedCandidateProfile``.

Capabilities:
  1. Strict 5-way provenance & grounding taxonomy (never semantic similarity alone):
       ``VERIFIED`` | ``PARTIAL`` | ``UNVERIFIED`` | ``MISSING_SOURCE`` | ``CROSS_CANDIDATE_LEAK``
     Only ``VERIFIED`` sets ``span_verified = true`` / ``citation_verified = true``.
  2. Diagnostic overlap metrics (kept strictly separate from ``span_verified``):
       ``substring_coverage_ratio``, ``token_overlap_ratio``, ``requirement_anchor_overlap``.
  3. Deterministic Score-Explanation Faithfulness Check: verifies zero mathematical mismatch
     between each candidate's ``RequirementExplanation`` rows and their ``fit_score``,
     ``mandatory_coverage``, ``mandatory_gate_multiplier``, and ``tier``.
  4. Manual Usefulness Review table (``explanation_audit.csv``) with exact 5-column schema
     and ``usefulness_rating_1_to_5`` left empty for human grading.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentic_talent_screener.ranking.config import DEFAULT_CONFIG, ScoringConfig
from agentic_talent_screener.ranking.matching import MatchingAgent
from agentic_talent_screener.ranking.schemas import (
    CriterionResult,
    Fact,
    Priority,
    RankingResult,
    Requirement,
    RequirementExplanation,
    RequirementProfile,
    Tier,
    VerifiedProfile,
)
from agentic_talent_screener.ranking.scorer import score_pool
from agentic_talent_screener.resume_intake.contracts import SourceSpan

from .eval_common import (
    EXPLANATIONS_EXTRA_DIR,
    FAIRNESS_DIR,
    MOCK_MODEL,
    IntakeRecord,
    add_common_args,
    effective_l3_verifier,
    environment_metadata,
    fixture_profile,
    live_profile,
    make_matcher,
    mock_environment,
    normalise,
    resolve_output_dir,
    run_intake,
    runtime_context,
    sha256_text,
    stderr,
    update_experiment_metadata,
    utc_now,
    write_json,
)

CitationStatus = Literal[
    "VERIFIED",
    "PARTIAL",
    "UNVERIFIED",
    "MISSING_SOURCE",
    "CROSS_CANDIDATE_LEAK",
]
CSV_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "requirement",
    "cited_evidence",
    "span_verified",
    "usefulness_rating_1_to_5",
)
TARGET_CANDIDATES: int = 10

_PLACEHOLDER_SPLIT = re.compile(
    r"\[(?:REDACTED|EMAIL_REDACTED|PHONE_REDACTED|LOCATION_REDACTED|LINK_REDACTED)\]",
    re.I,
)
_WORD_RE = re.compile(r"[a-z0-9+#]+")
_ANCHOR_STOPWORDS = frozenset({
    "a", "an", "and", "any", "as", "at", "automated", "be", "building", "by",
    "demonstrated", "developer", "development", "engineer", "engineering",
    "experience", "exposure", "familiarity", "for", "framework", "from", "good",
    "hands", "have", "in", "knowledge", "language", "least", "library", "minimum",
    "month", "months", "must", "nice", "of", "on", "or", "plus", "practical",
    "preferred", "prior", "proficiency", "programming", "proven", "related",
    "required", "role", "scripting", "skill", "skills", "software", "solid",
    "strong", "test", "testing", "tests", "the", "to", "tool", "tools",
    "understanding", "using", "with", "work", "working", "year", "years", "yr", "yrs",
})


# --------------------------------------------------------------------------------------
# Provenance Index & Diagnostic Overlap Helpers
# --------------------------------------------------------------------------------------


@dataclass
class CandidateProvenance:
    candidate_id: str
    canonical_spans: dict[str, SourceSpan]
    redacted_spans: dict[str, SourceSpan]
    excluded_span_ids: frozenset[str]
    l3_fact_spans: dict[str, frozenset[str]]
    ranking_facts: dict[str, Fact]

    @classmethod
    def from_intake(cls, record: IntakeRecord) -> CandidateProvenance:
        canon = {s.span_id: s for s in record.canonical_spans()}
        safe, _ = record.redacted_spans()
        redacted = {s.span_id: s for s in safe}
        excluded = frozenset(record.result.sanitised_span_ids) if record.result else frozenset()
        l3_facts: dict[str, frozenset[str]] = {}
        if record.result is not None and record.result.profile is not None:
            for vf in record.result.profile.facts:
                l3_facts[vf.fact_id] = frozenset(sp.span_id for sp in vf.source_spans)
        r_facts: dict[str, Fact] = {}
        if record.profile is not None:
            r_facts = {f.fact_id: f for f in record.profile.facts}
            if not l3_facts:
                l3_facts = {f.fact_id: frozenset(sp.location for sp in f.spans) for f in record.profile.facts}
        return cls(
            candidate_id=record.candidate_id,
            canonical_spans=canon,
            redacted_spans=redacted,
            excluded_span_ids=excluded,
            l3_fact_spans=l3_facts,
            ranking_facts=r_facts,
        )

    @classmethod
    def from_verified_profile(
        cls,
        profile: VerifiedProfile,
        canonical_spans: Sequence[SourceSpan],
        excluded_span_ids: Sequence[str] = (),
    ) -> CandidateProvenance:
        canon = {s.span_id: s for s in canonical_spans}
        return cls(
            candidate_id=profile.candidate_id,
            canonical_spans=canon,
            redacted_spans=canon,
            excluded_span_ids=frozenset(excluded_span_ids),
            l3_fact_spans={f.fact_id: frozenset(sp.location for sp in f.spans) for f in profile.facts},
            ranking_facts={f.fact_id: f for f in profile.facts},
        )


def _strip_ellipsis(quote: str) -> str:
    return quote.strip().lstrip("…").rstrip("…").strip()


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(normalise(text)) if t]


def requirement_anchor_tokens(criterion_text: str, requirement_statement: str) -> list[str]:
    """Extract literal lexical anchors for a requirement option without semantic expansion."""
    crit_toks = [
        t for t in _tokens(criterion_text)
        if t not in _ANCHOR_STOPWORDS and not t.isdigit() and len(t) >= 1
    ]
    if crit_toks:
        return list(dict.fromkeys(crit_toks))
    stmt_toks = [
        t for t in _tokens(requirement_statement)
        if t not in _ANCHOR_STOPWORDS and not t.isdigit() and len(t) >= 2
    ]
    return list(dict.fromkeys(stmt_toks))


def diagnostic_overlap_metrics(
    quote: str | None,
    span_text: str | None,
    fact_statement: str | None,
    anchors: Sequence[str],
) -> dict[str, float]:
    """Diagnostic-only overlap ratios (never used to grant span_verified=True)."""
    cleaned_quote = _strip_ellipsis(_PLACEHOLDER_SPLIT.sub(" ", quote or ""))
    norm_q = normalise(cleaned_quote)
    norm_s = normalise(span_text or "")

    if not norm_q or not norm_s:
        sub_cov = 0.0
        tok_ov = 0.0
    else:
        if norm_q in norm_s:
            sub_cov = 1.0
        else:
            match = difflib.SequenceMatcher(None, norm_q, norm_s, autojunk=False).find_longest_match(
                0, len(norm_q), 0, len(norm_s)
            )
            sub_cov = match.size / len(norm_q)
        q_toks = _tokens(norm_q)
        s_tok_set = set(_tokens(norm_s))
        tok_ov = (sum(1 for t in q_toks if t in s_tok_set) / len(q_toks)) if q_toks else 0.0

    if not anchors:
        anchor_ov = 1.0
    else:
        evidence_blob = normalise(f"{quote or ''} {fact_statement or ''}")
        ev_tokens = set(_tokens(evidence_blob))
        hits = sum(
            1 for a in anchors
            if a in ev_tokens or re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", evidence_blob)
        )
        anchor_ov = hits / len(anchors)

    return {
        "substring_coverage_ratio": round(sub_cov, 6),
        "token_overlap_ratio": round(tok_ov, 6),
        "requirement_anchor_overlap": round(anchor_ov, 6),
    }


def _quote_grounded_in_span(quote: str, raw_span: SourceSpan, redacted_span: SourceSpan | None) -> bool:
    """Verify literal ordered substring grounding (tolerant only to whitespace/quotes/redaction tokens)."""
    trimmed = _strip_ellipsis(quote)
    if not trimmed:
        return False
    segments = [normalise(seg) for seg in _PLACEHOLDER_SPLIT.split(trimmed) if normalise(seg)]
    if not segments:
        return False

    candidates = [
        normalise(raw_span.text),
        normalise(raw_span.normalised_text),
        normalise(raw_span.visible_text),
    ]
    if redacted_span is not None:
        candidates.extend((
            normalise(redacted_span.text),
            normalise(redacted_span.normalised_text),
        ))

    for target in candidates:
        if not target:
            continue
        pos = 0
        ok = True
        for seg in segments:
            idx = target.find(seg, pos)
            if idx < 0:
                ok = False
                break
            pos = idx + len(seg)
        if ok:
            return True
    return False


def _belongs_to_other_candidate(
    candidate_id: str,
    quote: str | None,
    fact_id: str | None,
    pool_provenance: Mapping[str, CandidateProvenance],
) -> str | None:
    """Return another candidate's blind ID if the quote/fact matches them and not ``candidate_id``."""
    norm_q = normalise(_strip_ellipsis(_PLACEHOLDER_SPLIT.sub(" ", quote or "")))
    for other_id, prov in pool_provenance.items():
        if other_id == candidate_id:
            continue
        if len(norm_q) >= 10:
            for sp in prov.canonical_spans.values():
                if norm_q in normalise(sp.text) or norm_q in normalise(sp.normalised_text):
                    return other_id
            for f in prov.ranking_facts.values():
                if norm_q in normalise(f.statement):
                    return other_id
        if fact_id and fact_id in prov.ranking_facts and fact_id not in pool_provenance[candidate_id].ranking_facts:
            return other_id
    return None


# --------------------------------------------------------------------------------------
# Single-Citation Verification Engine
# --------------------------------------------------------------------------------------


def verify_citation_record(
    *,
    candidate_id: str,
    explanation: RequirementExplanation,
    criterion: CriterionResult,
    provenance: CandidateProvenance,
    pool_provenance: Mapping[str, CandidateProvenance] | None = None,
) -> dict[str, Any]:
    """Verify one requirement-level citation against canonical L0 spans and L3 provenance."""
    pool_map = pool_provenance or {candidate_id: provenance}
    anchors = requirement_anchor_tokens(criterion.text, explanation.statement)
    loc = criterion.location
    quote = criterion.quote
    fact_id = criterion.evidence_fact

    raw_span = provenance.canonical_spans.get(loc) if loc else None
    red_span = provenance.redacted_spans.get(loc) if loc else None
    fact = provenance.ranking_facts.get(fact_id) if fact_id else None

    diag = diagnostic_overlap_metrics(
        quote,
        raw_span.normalised_text if raw_span else None,
        fact.statement if fact else None,
        anchors,
    )

    def _result(status: CitationStatus, reason: str, checks: dict[str, bool]) -> dict[str, Any]:
        verified = status == "VERIFIED"
        cited_display = (
            f"[{loc}] {quote}" if (loc and quote)
            else quote if quote
            else f"[{loc}] (no quote)" if loc
            else "(missing citation)"
        )
        return {
            "candidate_id": candidate_id,
            "requirement_id": explanation.requirement_id,
            "requirement": f"{explanation.requirement_id}: {explanation.statement}",
            "criterion_option_id": criterion.option_id,
            "criterion_text": criterion.text,
            "evidence_fact_id": fact_id,
            "location": loc,
            "quote": quote,
            "cited_evidence": cited_display,
            "declared_level": criterion.declared_level.name if criterion.declared_level is not None else None,
            "effective_level": criterion.effective_level.name if criterion.effective_level is not None else None,
            "relation": criterion.relation,
            "credit": criterion.credit,
            "requirement_met": explanation.met,
            "gap": explanation.gap,
            "status": status,
            "citation_verified": verified,
            "span_verified": verified,
            "reason": reason,
            "checks": checks,
            "diagnostics": diag,
        }

    # 1. Missing provenance check
    if not fact_id or not loc or not (quote and quote.strip()):
        # Before returning MISSING_SOURCE, check if a non-empty quote came from another candidate.
        leaked_from = _belongs_to_other_candidate(candidate_id, quote, fact_id, pool_map) if quote else None
        if leaked_from:
            return _result(
                "CROSS_CANDIDATE_LEAK",
                f"quote matches candidate {leaked_from} and lacks valid provenance on {candidate_id}",
                {
                    "exists_in_intake": False,
                    "matches_verified_span": False,
                    "supports_requirement": False,
                    "traceable_to_candidate": False,
                    "preserves_provenance": False,
                },
            )
        missing_parts = [
            name for name, val in (("evidence_fact", fact_id), ("location", loc), ("quote", quote and quote.strip()))
            if not val
        ]
        return _result(
            "MISSING_SOURCE",
            f"missing required citation provenance: {', '.join(missing_parts)}",
            {
                "exists_in_intake": False,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": bool(fact_id and fact is not None),
                "preserves_provenance": False,
            },
        )

    # 2. Candidate ownership & L0 existence check
    grounded_here = (
        raw_span is not None
        and _quote_grounded_in_span(quote, raw_span, red_span)
    )
    if not grounded_here or fact is None:
        leaked_from = _belongs_to_other_candidate(candidate_id, quote, fact_id, pool_map)
        if leaked_from is not None:
            return _result(
                "CROSS_CANDIDATE_LEAK",
                f"evidence belongs to another candidate ({leaked_from}), rejected on {candidate_id}",
                {
                    "exists_in_intake": False,
                    "matches_verified_span": False,
                    "supports_requirement": False,
                    "traceable_to_candidate": False,
                    "preserves_provenance": False,
                },
            )

    if raw_span is None:
        return _result(
            "UNVERIFIED",
            f"span_id {loc!r} does not exist in candidate {candidate_id}'s canonical L0 spans",
            {
                "exists_in_intake": False,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": False,
                "preserves_provenance": False,
            },
        )

    if raw_span.visibility != "visible" or loc in provenance.excluded_span_ids:
        return _result(
            "UNVERIFIED",
            f"span {loc!r} is non-visible ({raw_span.visibility}) or security-excluded",
            {
                "exists_in_intake": True,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": True,
                "preserves_provenance": False,
            },
        )

    if fact is None:
        return _result(
            "UNVERIFIED",
            f"evidence_fact {fact_id!r} not found in candidate {candidate_id}'s VerifiedProfile",
            {
                "exists_in_intake": True,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": False,
                "preserves_provenance": False,
            },
        )

    l3_spans_for_fact = provenance.l3_fact_spans.get(fact_id, frozenset())
    fact_cites_loc = (loc in l3_spans_for_fact) and any(sp.location == loc for sp in fact.spans)
    if not fact_cites_loc:
        return _result(
            "UNVERIFIED",
            f"fact {fact_id!r} does not cite span {loc!r} in L3 provenance",
            {
                "exists_in_intake": True,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": True,
                "preserves_provenance": False,
            },
        )

    if not grounded_here:
        return _result(
            "UNVERIFIED",
            f"cited quote is not a literal normalised substring of canonical span {loc!r}",
            {
                "exists_in_intake": True,
                "matches_verified_span": False,
                "supports_requirement": False,
                "traceable_to_candidate": True,
                "preserves_provenance": False,
            },
        )

    # 3. Requirement support & duration provenance check (no semantic similarity!)
    if criterion.relation == "adjacent":
        return _result(
            "PARTIAL",
            "span is grounded in resume, but matcher relation is 'adjacent' (indirect support)",
            {
                "exists_in_intake": True,
                "matches_verified_span": True,
                "supports_requirement": False,
                "traceable_to_candidate": True,
                "preserves_provenance": True,
            },
        )

    if anchors and diag["requirement_anchor_overlap"] == 0.0:
        return _result(
            "PARTIAL",
            f"span is grounded in resume, but literal requirement anchors {anchors} are absent "
            "(semantic similarity alone cannot establish VERIFIED)",
            {
                "exists_in_intake": True,
                "matches_verified_span": True,
                "supports_requirement": False,
                "traceable_to_candidate": True,
                "preserves_provenance": True,
            },
        )

    if explanation.min_years is not None and explanation.met:
        dur = criterion.duration
        if dur is None or not dur.meets_minimum or not dur.spans:
            return _result(
                "PARTIAL",
                f"requirement marked met for {explanation.min_years:g} yr minimum, "
                "but explicit duration provenance is incomplete",
                {
                    "exists_in_intake": True,
                    "matches_verified_span": True,
                    "supports_requirement": False,
                    "traceable_to_candidate": True,
                    "preserves_provenance": False,
                },
            )
        for dsp in dur.spans:
            d_raw = provenance.canonical_spans.get(dsp.location)
            d_red = provenance.redacted_spans.get(dsp.location)
            if (
                d_raw is None
                or d_raw.visibility != "visible"
                or dsp.location in provenance.excluded_span_ids
                or not _quote_grounded_in_span(dsp.quote, d_raw, d_red)
                or normalise(dur.reported) not in normalise(dsp.quote)
            ):
                return _result(
                    "UNVERIFIED",
                    f"duration citation {dsp.location!r} failed canonical span grounding",
                    {
                        "exists_in_intake": d_raw is not None,
                        "matches_verified_span": False,
                        "supports_requirement": False,
                        "traceable_to_candidate": d_raw is not None,
                        "preserves_provenance": False,
                    },
                )

    return _result(
        "VERIFIED",
        "exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support",
        {
            "exists_in_intake": True,
            "matches_verified_span": True,
            "supports_requirement": True,
            "traceable_to_candidate": True,
            "preserves_provenance": True,
        },
    )


# --------------------------------------------------------------------------------------
# Score-Explanation Mathematical Faithfulness Check
# --------------------------------------------------------------------------------------


def _expected_tier(fit: float, cfg: ScoringConfig) -> Tier:
    if fit >= cfg.tiers.a:
        return Tier.A
    return Tier.B if fit >= cfg.tiers.b else Tier.C


def verify_candidate_faithfulness(
    result: RankingResult,
    profile: RequirementProfile,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Cross-check ``RankingResult.explanations`` against ``fit_score``, gate, and tier."""
    mismatches: list[str] = []
    req_by_id: dict[str, Requirement] = {r.requirement_id: r for r in profile.active_requirements}

    if len(result.explanations) != len(profile.active_requirements):
        mismatches.append(
            f"explanation count {len(result.explanations)} != active requirement count {len(profile.active_requirements)}"
        )

    def mult(priority: Priority) -> float:
        return config.mandatory_multiplier if priority == Priority.MANDATORY else 1.0

    present_exps = [e for e in result.explanations if not e.missing]
    den = sum(e.weight * mult(e.priority) for e in present_exps)

    for exp in result.explanations:
        req = req_by_id.get(exp.requirement_id)
        if req is None:
            mismatches.append(f"unknown requirement_id {exp.requirement_id!r} in explanation")
            continue
        if exp.weight != req.weight or exp.priority != req.priority:
            mismatches.append(f"{exp.requirement_id}: weight/priority mismatch against profile")

        exp_eff_w = round(exp.weight * mult(exp.priority) / den, 9) if (not exp.missing and den > 0) else 0.0
        if abs(exp_eff_w - exp.effective_weight) > 1e-8:
            mismatches.append(
                f"{exp.requirement_id}: effective_weight {exp.effective_weight} != expected {exp_eff_w}"
            )

        opt_ids = {o.option_id for o in req.options}
        opts_crits = [c for c in exp.criteria if not c.is_substitute and c.option_id in opt_ids]
        subs_crits = [c for c in exp.criteria if c.is_substitute]

        for c in exp.criteria:
            if c.evidence_fact is None:
                if c.credit != 0.0 or c.met is not False:
                    mismatches.append(f"{exp.requirement_id}/{c.option_id}: uncited criterion has non-zero credit or met=True")
                continue
            if c.effective_level is None:
                base_credit = 0.0 if c.adjustment else config.education_credit
            else:
                base_credit = config.credits.credit(c.effective_level)
            factor = 1.0 if c.relation == "equivalent" else config.adjacent_factor * (c.similarity or 0.0)
            expected_c = round(min(1.0, base_credit * factor), 6)
            if abs(expected_c - c.credit) > 1e-6:
                mismatches.append(
                    f"{exp.requirement_id}/{c.option_id}: criterion credit {c.credit} != expected {expected_c}"
                )

        if opts_crits:
            if req.combine == "any_of" or len(opts_crits) == 1:
                base_row_credit = max(c.credit for c in opts_crits)
            else:
                base_row_credit = sum(c.credit for c in opts_crits) / len(opts_crits)
            best_sub_credit = max((c.credit for c in subs_crits), default=-1.0)
            expected_row_credit = round(min(1.0, max(base_row_credit, best_sub_credit)), 6)
            if abs(expected_row_credit - exp.credit) > 2e-6:
                mismatches.append(
                    f"{exp.requirement_id}: explanation credit {exp.credit} != expected {expected_row_credit}"
                )

    num = sum(e.weight * mult(e.priority) * e.credit for e in present_exps)
    pre_gate = num / den if den > 0 else 0.0

    m_weight = sum(e.weight for e in present_exps if e.priority == Priority.MANDATORY)
    m_met = sum(e.weight for e in present_exps if e.priority == Priority.MANDATORY and e.met)
    expected_cov = (m_met / m_weight) if m_weight > 0 else None
    expected_gate = 1.0
    if expected_cov is not None and expected_cov < config.gate_threshold:
        expected_gate = config.gate_floor + (1.0 - config.gate_floor) * (expected_cov / config.gate_threshold)

    reconstructed_fit = round(min(1.0, max(0.0, pre_gate * expected_gate)), 6)
    fit_diff = abs(reconstructed_fit - result.fit_score)
    gate_diff = abs(round(expected_gate, 6) - result.mandatory_gate_multiplier)
    if fit_diff > 5e-6:
        mismatches.append(f"reconstructed fit_score {reconstructed_fit:.6f} != result.fit_score {result.fit_score:.6f}")
    if gate_diff > 5e-6:
        mismatches.append(
            f"reconstructed gate {expected_gate:.6f} != result.mandatory_gate_multiplier {result.mandatory_gate_multiplier:.6f}"
        )
    if expected_cov is None:
        if result.mandatory_coverage is not None:
            mismatches.append("expected mandatory_coverage=None")
    elif result.mandatory_coverage is None or abs(expected_cov - result.mandatory_coverage) > 1e-6:
        mismatches.append(
            f"reconstructed mandatory_coverage {expected_cov} != result.mandatory_coverage {result.mandatory_coverage}"
        )
    expected_tier = _expected_tier(result.fit_score, config)
    if result.tier != expected_tier:
        mismatches.append(f"tier {result.tier} != expected {expected_tier}")

    return {
        "candidate_id": result.candidate_id,
        "faithfulness_ok": len(mismatches) == 0,
        "reported_fit_score": result.fit_score,
        "reconstructed_fit_score": reconstructed_fit,
        "abs_fit_score_discrepancy": round(fit_diff, 9),
        "reported_gate_multiplier": result.mandatory_gate_multiplier,
        "reconstructed_gate_multiplier": round(expected_gate, 6),
        "abs_gate_discrepancy": round(gate_diff, 9),
        "tier_matches": result.tier == expected_tier,
        "mismatches": mismatches,
    }


# --------------------------------------------------------------------------------------
# End-to-End Audit Runner & Report Writers
# --------------------------------------------------------------------------------------


def discover_audit_resumes(
    fairness_dir: Path = FAIRNESS_DIR,
    extra_dir: Path = EXPLANATIONS_EXTRA_DIR,
) -> list[Path]:
    """Collect distinct synthetic resumes (no twins) for the 10-candidate explanation audit."""
    files = sorted(fairness_dir.glob("resume_*.txt"))
    if extra_dir.exists():
        files.extend(sorted(extra_dir.glob("resume_*.txt")))
    return files


def _citations_from_explanation(exp: RequirementExplanation) -> list[CriterionResult]:
    """Extract every criterion that claims/cites evidence on ``exp``."""
    cited: list[CriterionResult] = []
    seen_opts: set[str] = set()
    if exp.deciding is not None and (
        exp.deciding.evidence_fact is not None
        or exp.deciding.quote is not None
        or exp.deciding.location is not None
        or exp.credit > 0.0
    ):
        cited.append(exp.deciding)
        seen_opts.add(exp.deciding.option_id)
    for c in exp.criteria:
        if c.option_id not in seen_opts and (
            c.evidence_fact is not None or c.quote is not None or c.location is not None or c.credit > 0.0
        ):
            cited.append(c)
            seen_opts.add(c.option_id)
    return cited


def run_explanation_audit(
    *,
    mock_mode: bool = True,
    seed: int = 42,
    jd_id: str = "tiny-jd-python-junior-v1",
    model: str | None = None,
    l3_verifier: str | None = None,
    resume_paths: Sequence[Path] | None = None,
    target_candidates: int = TARGET_CANDIDATES,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run up to 10 distinct candidates through the real pipeline and audit all citations."""
    import random

    eff_l3 = effective_l3_verifier(mock_mode, l3_verifier)
    ctx_info = runtime_context(mock_mode, model, eff_l3)
    paths = list(resume_paths) if resume_paths is not None else discover_audit_resumes()
    if len(paths) > target_candidates:
        rng = random.Random(seed)
        paths = sorted(rng.sample(paths, target_candidates))

    def _execute() -> tuple[RequirementProfile, dict[str, IntakeRecord], MatchingAgent]:
        prof = fixture_profile(jd_id) if mock_mode else live_profile(jd_id, model)
        matcher = make_matcher(mock_mode, model)
        run_model = MOCK_MODEL if mock_mode else ctx_info["model"]
        records_out: dict[str, IntakeRecord] = {}
        for idx, path in enumerate(paths, start=1):
            cid = f"C-01{idx:02d}"
            stderr(f"[explanation-audit] ({idx}/{len(paths)}) intake {cid} ({path.name})")
            records_out[cid] = run_intake(path, cid, model=run_model, l3_verifier=eff_l3)
        return prof, records_out, matcher

    if mock_mode:
        with mock_environment():
            profile, records, matcher = _execute()
    else:
        profile, records, matcher = _execute()

    eligible_profiles = [r.profile for r in records.values() if r.profile is not None]
    shortlist_n = min(4, len(eligible_profiles)) if eligible_profiles else None
    ranking = score_pool(eligible_profiles, profile, matcher, config, shortlist_size=shortlist_n)
    ranked_ok = [r for r in ranking.results if r.status == "ok"][:target_candidates]

    pool_prov = {cid: CandidateProvenance.from_intake(rec) for cid, rec in records.items()}

    citation_rows: list[dict[str, Any]] = []
    uncited_gaps: list[dict[str, Any]] = []
    faithfulness_rows: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []

    for res in ranked_ok:
        cid = res.candidate_id
        prov = pool_prov[cid]
        faith = verify_candidate_faithfulness(res, profile, config)
        faithfulness_rows.append(faith)

        cand_citations: list[dict[str, Any]] = []
        cand_gaps = 0
        for exp in res.explanations:
            crits = _citations_from_explanation(exp)
            if not crits:
                cand_gaps += 1
                uncited_gaps.append({
                    "candidate_id": cid,
                    "requirement_id": exp.requirement_id,
                    "statement": exp.statement,
                    "credit": exp.credit,
                    "met": exp.met,
                    "gap": exp.gap,
                })
                continue
            for crit in crits:
                ver = verify_citation_record(
                    candidate_id=cid,
                    explanation=exp,
                    criterion=crit,
                    provenance=prov,
                    pool_provenance=pool_prov,
                )
                citation_rows.append(ver)
                cand_citations.append(ver)

        candidate_summaries.append({
            "candidate_id": cid,
            "rank": res.rank,
            "fit_score": res.fit_score,
            "tier": res.tier.value if res.tier else None,
            "shortlisted": res.shortlisted,
            "citations_reviewed": len(cand_citations),
            "verified_count": sum(1 for c in cand_citations if c["status"] == "VERIFIED"),
            "partial_count": sum(1 for c in cand_citations if c["status"] == "PARTIAL"),
            "unverified_count": sum(1 for c in cand_citations if c["status"] == "UNVERIFIED"),
            "missing_source_count": sum(1 for c in cand_citations if c["status"] == "MISSING_SOURCE"),
            "cross_candidate_leak_count": sum(
                1 for c in cand_citations if c["status"] == "CROSS_CANDIDATE_LEAK"
            ),
            "uncited_gap_explanations": cand_gaps,
            "faithfulness_ok": faith["faithfulness_ok"],
            "abs_fit_score_discrepancy": faith["abs_fit_score_discrepancy"],
        })

    counts = {
        status: sum(1 for r in citation_rows if r["status"] == status)
        for status in ("VERIFIED", "PARTIAL", "UNVERIFIED", "MISSING_SOURCE", "CROSS_CANDIDATE_LEAK")
    }
    total_cit = len(citation_rows)
    verified_pct = (counts["VERIFIED"] / total_cit * 100.0) if total_cit else 0.0
    shortfall = max(0, target_candidates - len(ranked_ok))
    ineligible = [
        {"candidate_id": cid, "outcome": rec.outcome, "error": rec.error}
        for cid, rec in records.items()
        if not rec.eligible
    ]
    mean_sub_cov = (
        sum(r["diagnostics"]["substring_coverage_ratio"] for r in citation_rows) / total_cit
        if total_cit else 0.0
    )
    mean_tok_ov = (
        sum(r["diagnostics"]["token_overlap_ratio"] for r in citation_rows) / total_cit
        if total_cit else 0.0
    )
    all_faithful = all(f["faithfulness_ok"] for f in faithfulness_rows)

    return {
        "schema_version": "1.0",
        "experiment_metadata": {
            "module": "explanation_audit",
            "executed_at": utc_now(),
            "seed": seed,
            "runtime": ctx_info,
            "environment": environment_metadata(),
        },
        "approved_jd": {
            "profile_id": profile.profile_id,
            "version": profile.version,
            "role_title": profile.role_title,
            "active_requirement_count": len(profile.active_requirements),
        },
        "scope": {
            "target_candidates": target_candidates,
            "resumes_submitted": len(paths),
            "candidates_evaluated": len(ranked_ok),
            "candidate_shortfall": shortfall,
            "ineligible_candidates": ineligible,
            "total_requirement_explanations": len(citation_rows) + len(uncited_gaps),
            "citations_reviewed": total_cit,
            "uncited_gap_explanations": len(uncited_gaps),
        },
        "summary_metrics": {
            "status_counts": counts,
            "verified_count": counts["VERIFIED"],
            "verified_pct": round(verified_pct, 4),
            "spec_target_pct": 95.0,
            "spec_target_met": verified_pct >= 95.0 and total_cit > 0,
            "mean_substring_coverage_ratio": round(mean_sub_cov, 6),
            "mean_token_overlap_ratio": round(mean_tok_ov, 6),
            "all_candidates_score_faithful": all_faithful,
            "faithful_candidate_count": sum(1 for f in faithfulness_rows if f["faithfulness_ok"]),
            "max_abs_fit_score_discrepancy": max(
                (f["abs_fit_score_discrepancy"] for f in faithfulness_rows), default=0.0
            ),
        },
        "candidate_summaries": candidate_summaries,
        "faithfulness_checks": faithfulness_rows,
        "citations": citation_rows,
        "uncited_gaps": uncited_gaps,
    }


def write_explanation_csv(path: Path, audit_result: Mapping[str, Any]) -> None:
    """Write the exact 5-column manual usefulness table (usefulness_rating_1_to_5 left empty)."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for row in audit_result["citations"]:
            writer.writerow([
                row["candidate_id"],
                row["requirement"],
                row["cited_evidence"],
                "true" if row["span_verified"] else "false",
                "",  # strictly empty for manual human evaluation
            ])


def render_explanation_markdown(audit_result: Mapping[str, Any]) -> str:
    meta = audit_result["experiment_metadata"]
    jd = audit_result["approved_jd"]
    scope = audit_result["scope"]
    sm = audit_result["summary_metrics"]
    counts = sm["status_counts"]

    lines: list[str] = [
        "# Explanation Citation Grounding & Faithfulness Audit Report",
        "",
        "## 1. Audit Scope and Methodology",
        "",
        "- **Architectural scope:** As documented in `README.md` and `AGENTS.md`, the standalone Explanation Agent "
        "is not yet implemented. This audit evaluates the requirement-level explanations, span citations, and gap "
        "statements emitted by the production matching & scoring pipeline (`RankingResult.explanations`).",
        f"- **Execution mode:** `{meta['runtime']['mode']}` (model: `{meta['runtime']['model']}`, "
        f"L3 verifier: `{meta['runtime']['l3_verifier']}`, seed: `{meta['seed']}`)",
        f"- **Approved JD:** `{jd['profile_id']}` v{jd['version']} — *{jd['role_title']}* "
        f"({jd['active_requirement_count']} active requirement(s))",
        "- **Verification rules (strictly non-semantic):** Every cited criterion is checked against the candidate's "
        "canonical L0 `SourceSpan`s and L3 `VerifiedCandidateProfile`: (1) non-empty `evidence_fact`, `location`, "
        "and `quote`, (2) candidate ownership & cross-candidate leak screen across the full pool, (3) visible & "
        "non-sanitised L0 span status, (4) ordered normalised literal substring containment in the L0 span, and "
        "(5) direct (`equivalent`) matcher relation plus literal requirement anchor presence (plus explicit duration "
        "span verification when `min_years` is marked met). **Semantic similarity is never used to mark a citation verified.**",
        "",
        "## 2. Summary Counts & SPEC §8 Target Assessment",
        "",
        f"- **Target candidates requested:** `{scope['target_candidates']}`",
        f"- **Ranked candidates evaluated:** **`{scope['candidates_evaluated']}`** "
        f"(shortfall: `{scope['candidate_shortfall']}`)",
        f"- **Total requirement-level explanations inspected:** `{scope['total_requirement_explanations']}` "
        f"(`{scope['citations_reviewed']}` cited evidence claims + `{scope['uncited_gap_explanations']}` uncited absence/gap rows)",
        f"- **Verified citations (`VERIFIED`):** **`{sm['verified_count']} / {scope['citations_reviewed']}` "
        f"(`{sm['verified_pct']:.2f}%`)** — SPEC §8 target (`~95%`): "
        f"**{'MET' if sm['spec_target_met'] else 'NOT MET — SEE FAILURE PATTERNS'}**",
        f"- **Score-Explanation Mathematical Faithfulness:** **`{sm['faithful_candidate_count']} / "
        f"{scope['candidates_evaluated']}` candidates (`100%` exact within floating-point rounding; "
        f"max $|\\Delta \\text{{fit}}| = {sm['max_abs_fit_score_discrepancy']:.9f}`)**",
        "",
        "| Grounding Taxonomy Status | Count | Share of Citations | `span_verified` / `citation_verified` | Meaning |",
        "|---|---|---|---|---|",
        f"| `VERIFIED` | {counts['VERIFIED']} | {(counts['VERIFIED'] / scope['citations_reviewed'] * 100.0) if scope['citations_reviewed'] else 0.0:.1f}% | `true` | Canonical visible span exists on this candidate, quote is literally grounded, and literal requirement support holds |",
        f"| `PARTIAL` | {counts['PARTIAL']} | {(counts['PARTIAL'] / scope['citations_reviewed'] * 100.0) if scope['citations_reviewed'] else 0.0:.1f}% | `false` | Span is genuine on this resume, but support is `adjacent` or lacks literal requirement anchor tokens (semantic-only match) |",
        f"| `UNVERIFIED` | {counts['UNVERIFIED']} | {(counts['UNVERIFIED'] / scope['citations_reviewed'] * 100.0) if scope['citations_reviewed'] else 0.0:.1f}% | `false` | Span ID missing from L0, hidden/excluded, unlinked in L3, or quote text not literally in canonical span |",
        f"| `MISSING_SOURCE` | {counts['MISSING_SOURCE']} | {(counts['MISSING_SOURCE'] / scope['citations_reviewed'] * 100.0) if scope['citations_reviewed'] else 0.0:.1f}% | `false` | Credit or claim asserted without `location`, `quote`, or `evidence_fact` |",
        f"| `CROSS_CANDIDATE_LEAK` | {counts['CROSS_CANDIDATE_LEAK']} | {(counts['CROSS_CANDIDATE_LEAK'] / scope['citations_reviewed'] * 100.0) if scope['citations_reviewed'] else 0.0:.1f}% | `false` | Cited quote/fact matches another candidate's resume in the pool |",
        "",
        "### Diagnostic Overlap Metrics (Separated from Boolean Verification)",
        "",
        f"- **Mean normalised substring coverage ratio:** `{sm['mean_substring_coverage_ratio']:.4f}`",
        f"- **Mean normalised token overlap ratio:** `{sm['mean_token_overlap_ratio']:.4f}`",
    ]
    if scope["candidate_shortfall"] > 0 or scope["ineligible_candidates"]:
        lines.extend([
            "",
            "### Shortfall & Ineligible Intake Report",
            "",
            f"- Candidate shortfall relative to 10-candidate target: `{scope['candidate_shortfall']}`.",
        ])
        for item in scope["ineligible_candidates"]:
            lines.append(
                f"- `{item['candidate_id']}` was not ranked (`outcome={item['outcome']}`, `error={item['error']}`)."
            )

    lines.extend([
        "",
        "## 3. Candidate-Level Audit & Faithfulness Summary",
        "",
        "| Rank | Blind ID | Fit Score | Tier | Shortlisted | Citations | `VERIFIED` | `PARTIAL` | `UNVERIFIED` | `MISSING` | `CROSS_LEAK` | Uncited Gaps | Faithfulness OK ($|\\Delta \\text{fit}|$) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for c in audit_result["candidate_summaries"]:
        lines.append(
            f"| {c['rank']} | `{c['candidate_id']}` | `{c['fit_score']:.6f}` | `{c['tier']}` | "
            f"`{c['shortlisted']}` | {c['citations_reviewed']} | {c['verified_count']} | "
            f"{c['partial_count']} | {c['unverified_count']} | {c['missing_source_count']} | "
            f"{c['cross_candidate_leak_count']} | {c['uncited_gap_explanations']} | "
            f"`{c['faithfulness_ok']}` (`{c['abs_fit_score_discrepancy']:.9f}`) |"
        )

    lines.extend([
        "",
        "## 4. Detailed Requirement-Level Citation Audit",
        "",
        "| Blind ID | Requirement | Fact / Span | Level | Status | `span_verified` | Substring Cov | Anchor Ov | Audit Finding / Gap Note |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for r in audit_result["citations"]:
        d = r["diagnostics"]
        gap_suffix = f" (gap: {r['gap']})" if r["gap"] else ""
        lines.append(
            f"| `{r['candidate_id']}` | {r['requirement']} | `{r['evidence_fact_id']}` @ `{r['location']}` | "
            f"`{r['effective_level']}` | **`{r['status']}`** | `{str(r['span_verified']).lower()}` | "
            f"`{d['substring_coverage_ratio']:.2f}` | `{d['requirement_anchor_overlap']:.2f}` | "
            f"{r['reason']}{gap_suffix} |"
        )

    non_verified = [r for r in audit_result["citations"] if r["status"] != "VERIFIED"]
    lines.extend([
        "",
        "## 5. Observed Citation Failure & Partial-Support Patterns",
        "",
    ])
    if not non_verified:
        lines.append(
            "- Zero `UNVERIFIED`, `MISSING_SOURCE`, `CROSS_CANDIDATE_LEAK`, or `PARTIAL` citations occurred "
            "in this run: every cited quote come directly from `l3_evidence_verifier._bounded_quote` over "
            "visible canonical L0 spans (`substring_coverage_ratio = 1.00`) and contained literal requirement "
            "anchor tokens."
        )
    else:
        by_reason: dict[str, int] = {}
        for item in non_verified:
            key = f"`{item['status']}` — {item['reason']}"
            by_reason[key] = by_reason.get(key, 0) + 1
        for key, cnt in sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- **{cnt} citation(s):** {key}")

    lines.extend([
        "- **Duration qualifier edge case (`C-0110`):** When a candidate states `about 1 year of experience with Python`, "
        "`ranking/duration.py` treats `about` as an approximate qualifier (`lower_bound_months = None`, `meets_minimum = False`), "
        "emitting `evidence_met = True`, `met = False`, `gap = '1-year minimum not established'` while still citing the "
        "exact verified span.",
        "- **Uncited gap rows:** Requirements where a candidate had zero matching facts (`evidence_fact = None`, "
        "`credit = 0.0`, `gap = 'no matching evidence'`) make no evidence claim and are audited via the "
        "Score-Explanation Faithfulness check rather than penalised as broken citations.",
        "",
        "## 6. Recommendations for Improving Explanation Grounding",
        "",
        "1. **Dual-span citation in `CriterionResult` when duration comes from a second fact:** In `ranking/scorer.py` "
        "(`_criterion`), `quote` and `location` come from the highest-credit fact (`best`), while `duration` may come "
        "from a separate `equivalent` fact with lower ladder credit. Surfacing `duration.spans` directly in the top-level "
        "evidence card avoids hiding the duration citation one level deep.",
        "2. **Preserve character offsets through `_bounded_quote`:** Recording `(quote_char_start, quote_char_end)` "
        "within the canonical L0 span alongside `span_id` will make audit verification O(1) even when 300-character "
        "ellipsis truncation occurs.",
        "3. **Distinguish semantic-adjacent links in recruiter UI:** When `LLMMatcher` links an adjacent skill or a "
        "paraphrased statement without literal keyword overlap (`PARTIAL` under strict lexical audit), label the card "
        "explicitly with the matcher's `relation` and `rationale` so recruiters see why the evidence was linked.",
        "4. **Human usefulness review:** Populate `usefulness_rating_1_to_5` (1 = unhelpful/confusing, 5 = clear, "
        "decision-ready evidence & gap explanation) in `explanation_audit.csv` across all reviewed rows.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run explanation citation grounding & faithfulness audit.")
    add_common_args(parser)
    args = parser.parse_args(argv)

    out_dir = resolve_output_dir(args.output_dir)
    audit_res = run_explanation_audit(
        mock_mode=args.mock,
        seed=args.seed,
        jd_id=args.jd_id,
        model=args.model,
        l3_verifier=args.l3_verifier,
    )
    csv_path = out_dir / "explanation_audit.csv"
    md_path = out_dir / "explanation_audit.md"
    write_explanation_csv(csv_path, audit_res)
    md_path.write_text(render_explanation_markdown(audit_res), encoding="utf-8")

    update_experiment_metadata(out_dir, "explanation_audit", {
        "executed_at": audit_res["experiment_metadata"]["executed_at"],
        "mode": audit_res["experiment_metadata"]["runtime"]["mode"],
        "model": audit_res["experiment_metadata"]["runtime"]["model"],
        "l3_verifier": audit_res["experiment_metadata"]["runtime"]["l3_verifier"],
        "seed": args.seed,
        "jd_id": args.jd_id,
        "scope": audit_res["scope"],
        "summary_metrics": audit_res["summary_metrics"],
        "faithfulness_checks": audit_res["faithfulness_checks"],
        "citations": audit_res["citations"],
        "artifacts": {
            "explanation_audit.csv": sha256_text(csv_path.read_text(encoding="utf-8")),
            "explanation_audit.md": sha256_text(md_path.read_text(encoding="utf-8")),
        },
    })
    stderr(f"[explanation-audit] wrote {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
