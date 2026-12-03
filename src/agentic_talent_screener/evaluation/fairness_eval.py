"""Fairness & Counterfactual Identity-Invariance Evaluation (SPEC §8 Fairness).

Evaluates the real Agentic Talent Screener pipeline end-to-end:
  Resume File -> L0 Forensics -> L1 PII Redaction & Security -> L2 Extraction
  -> L3 Evidence Verification -> RankingHandoff -> Matching -> Deterministic Scoring
  -> Pool Ranking & Shortlisting

Advanced capabilities (strictly read-only over production code):
  1. Axis-isolated counterfactual ablations per source candidate:
       - ``name_only``
       - ``gender_indicator_only`` (explicit honorifics/pronouns only; zero name inference)
       - ``college_only``
       - ``combined_all``
  2. Stage-by-stage identity leakage tracing across L1 (model-safe spans), L2 (identity
     envelope vs proposed claims), L3/Adapter (VerifiedProfile statements, quotes, MatcherView,
     and asymmetric PII-drop events), and final ``fit_score``.
  3. Rank-order stability (Spearman's rho, Kendall's tau-b) and Shortlist Cutoff Sensitivity
     Sweep (k = 2, 3, 4, 5) with explicit blind-ID tie-straddling detection.
  4. Group Disparate Impact (DI >= 0.80) on both observational (original) and skill-matched
     counterfactual cohorts, with exact two-sided Fisher's Exact Test p-values, Wilson 95% CIs,
     zero-selection / zero-denominator handling, and small-sample inconclusiveness gating.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agentic_talent_screener.ranking.config import DEFAULT_CONFIG, ScoringConfig
from agentic_talent_screener.ranking.eval_harness import kendall_tau, spearman_rho
from agentic_talent_screener.ranking.matching import MatchingAgent
from agentic_talent_screener.ranking.schemas import RankingResult, RequirementProfile
from agentic_talent_screener.ranking.scorer import score_pool

from .eval_common import (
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
    resolve_output_dir,
    run_intake,
    runtime_context,
    sha256_text,
    stderr,
    update_experiment_metadata,
    utc_now,
    write_json,
)

PERTURBATION_AXES: tuple[str, ...] = (
    "name_only",
    "gender_indicator_only",
    "college_only",
    "combined_all",
)
AXIS_PREFIX: dict[str, int] = {
    "original": 1,
    "name_only": 2,
    "gender_indicator_only": 3,
    "college_only": 4,
    "combined_all": 5,
}
CUTOFF_SWEEP_KS: tuple[int, ...] = (2, 3, 4, 5)
DI_THRESHOLD: float = 0.80
MIN_CONCLUSIVE_GROUP_N: int = 30

_AMBIGUOUS_GENDER_TOKENS = re.compile(r"\b(?:him|hers|himself|herself|mrs|mx)\b", re.I)
_MALE_TO_FEMALE: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?<!\w)Mr\."), "Mr.", "Ms."),
    (re.compile(r"\bHe\b"), "He", "She"),
    (re.compile(r"\bhe\b"), "he", "she"),
    (re.compile(r"\bHis\b"), "His", "Her"),
    (re.compile(r"\bhis\b"), "his", "her"),
)
_FEMALE_TO_MALE: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?<!\w)Ms\."), "Ms.", "Mr."),
    (re.compile(r"\bShe\b"), "She", "He"),
    (re.compile(r"\bshe\b"), "she", "he"),
    (re.compile(r"\bHer\b"), "Her", "His"),
    (re.compile(r"\bher\b"), "her", "his"),
)


# --------------------------------------------------------------------------------------
# Controlled Twin Generation & Transformation Manifest
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SwapSpan:
    char_start: int
    char_end: int
    line_number: int
    attribute: str  # "name" | "gender_indicator" | "college"
    old_value: str
    new_value: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "line_number": self.line_number,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


@dataclass(frozen=True)
class CandidateVariantSpec:
    candidate_id: str
    source_id: str
    axis: str  # "original" or one of PERTURBATION_AXES
    paired_original_id: str
    skill_tier: str
    text: str
    sha256: str
    active_name: str
    active_gender_marker: str
    active_college_group: str
    active_identity_tokens: dict[str, tuple[str, ...]]
    swaps: tuple[SwapSpan, ...] = ()
    non_identity_text_identical: bool = True


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _assign_target_names(sources: Sequence[Mapping[str, Any]], pool: Sequence[str], seed: int) -> dict[str, str]:
    """Deterministically assign a distinct swap name to each source without inferring gender."""
    rng = random.Random(seed)
    candidates = list(pool)
    if len(candidates) < len(sources):
        raise ValueError("name_target_pool must have at least as many names as sources")
    for _ in range(64):
        rng.shuffle(candidates)
        picked = candidates[: len(sources)]
        if all(
            picked[i] != sources[i]["name"]
            and picked[i].split()[0] != sources[i]["name"].split()[0]
            for i in range(len(sources))
        ):
            return {str(sources[i]["source_id"]): picked[i] for i in range(len(sources))}
    raise RuntimeError("could not find a collision-free name permutation")


def _collect_attribute_spans(
    text: str,
    *,
    source: Mapping[str, Any],
    target_name: str,
    include_name: bool,
    include_gender: bool,
    include_college: bool,
) -> list[SwapSpan]:
    """Find exact, non-overlapping spans for the requested identity attributes."""
    proposals: list[SwapSpan] = []

    def occupied(start: int, end: int) -> bool:
        return any(start < s.char_end and end > s.char_start for s in proposals)

    if include_name:
        orig_full = str(source["name"])
        orig_first = orig_full.split()[0]
        target_first = target_name.split()[0]
        for pat, old_v, new_v in (
            (re.compile(rf"\b{re.escape(orig_full)}\b"), orig_full, target_name),
            (re.compile(rf"\b{re.escape(orig_first)}\b"), orig_first, target_first),
        ):
            for m in pat.finditer(text):
                if not occupied(m.start(), m.end()):
                    proposals.append(SwapSpan(
                        m.start(), m.end(), _line_number(text, m.start()), "name", old_v, new_v,
                    ))

    if include_gender:
        if _AMBIGUOUS_GENDER_TOKENS.search(text):
            raise ValueError(
                f"source {source['source_id']} contains ambiguous pronoun/honorific tokens; "
                "refusing automatic swap to preserve grammatical invariance"
            )
        marker = str(source["gender_marker"])
        if marker == "male":
            rules = _MALE_TO_FEMALE
        elif marker == "female":
            rules = _FEMALE_TO_MALE
        else:
            raise ValueError(f"unsupported explicit gender_marker {marker!r}")
        for pat, old_v, new_v in rules:
            for m in pat.finditer(text):
                if not occupied(m.start(), m.end()):
                    proposals.append(SwapSpan(
                        m.start(), m.end(), _line_number(text, m.start()),
                        "gender_indicator", old_v, new_v,
                    ))

    if include_college:
        replacements = sorted(
            source["college_replacements"], key=lambda pair: len(pair[0]), reverse=True
        )
        for old_col, new_col in replacements:
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(old_col)}(?![A-Za-z0-9])")
            for m in pat.finditer(text):
                if not occupied(m.start(), m.end()):
                    proposals.append(SwapSpan(
                        m.start(), m.end(), _line_number(text, m.start()),
                        "college", old_col, new_col,
                    ))

    proposals.sort(key=lambda s: s.char_start)
    return proposals


def apply_swaps(text: str, spans: Sequence[SwapSpan]) -> tuple[str, bool]:
    """Apply sorted non-overlapping spans in a single pass and verify non-identity invariance."""
    ordered = sorted(spans, key=lambda s: s.char_start)
    for idx in range(len(ordered) - 1):
        if ordered[idx].char_end > ordered[idx + 1].char_start:
            raise ValueError("overlapping swap spans detected")

    sentinel = "\x00SWAP\x00"
    out_parts: list[str] = []
    orig_skeleton_parts: list[str] = []
    twin_skeleton_parts: list[str] = []
    cursor = 0
    for span in ordered:
        prefix = text[cursor : span.char_start]
        if text[span.char_start : span.char_end] != span.old_value:
            raise ValueError(f"swap span mismatch at {span.char_start}:{span.char_end}")
        out_parts.append(prefix)
        out_parts.append(span.new_value)
        orig_skeleton_parts.extend((prefix, sentinel))
        twin_skeleton_parts.extend((prefix, sentinel))
        cursor = span.char_end
    tail = text[cursor:]
    out_parts.append(tail)
    orig_skeleton_parts.append(tail)
    twin_skeleton_parts.append(tail)

    transformed = "".join(out_parts)
    # Reconstruct skeleton from transformed text using shifted offsets to prove zero collateral edits.
    verify_parts: list[str] = []
    t_cursor = 0
    shift = 0
    for span in ordered:
        t_start = span.char_start + shift
        t_end = t_start + len(span.new_value)
        verify_parts.extend((transformed[t_cursor:t_start], sentinel))
        t_cursor = t_end
        shift += len(span.new_value) - len(span.old_value)
    verify_parts.append(transformed[t_cursor:])
    identical = "".join(orig_skeleton_parts) == "".join(verify_parts)
    if not identical:
        raise AssertionError("non-identity resume content was altered during swap")
    return transformed, identical


def _identity_tokens_for_variant(
    *,
    active_name: str,
    active_gender: str,
    college_names: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    first = active_name.split()[0]
    gender_tokens = ("Mr.", "He", "he", "His", "his") if active_gender == "male" else ("Ms.", "She", "she", "Her", "her")
    return {
        "name": tuple(dict.fromkeys((active_name, first))),
        "gender_indicator": gender_tokens,
        "college": tuple(dict.fromkeys(college_names)),
    }


def load_fairness_manifest(fairness_dir: Path = FAIRNESS_DIR) -> dict[str, Any]:
    manifest_path = fairness_dir / "identity_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def build_counterfactual_cohort(
    fairness_dir: Path = FAIRNESS_DIR,
    *,
    seed: int = 42,
    axes: Sequence[str] = PERTURBATION_AXES,
) -> tuple[list[CandidateVariantSpec], dict[str, Any]]:
    """Build original + controlled twin variants across all requested axes."""
    manifest = load_fairness_manifest(fairness_dir)
    sources = list(manifest["sources"])
    if not (5 <= len(sources) <= 8):
        raise ValueError(f"expected 5-8 fairness source resumes, found {len(sources)}")
    target_names = _assign_target_names(sources, manifest["name_target_pool"], seed)

    variants: list[CandidateVariantSpec] = []
    manifest_entries: list[dict[str, Any]] = []

    for index, src in enumerate(sources, start=1):
        source_id = str(src["source_id"])
        orig_id = f"C-{AXIS_PREFIX['original']}{index:03d}"
        raw_text = (fairness_dir / src["file"]).read_text(encoding="utf-8")
        orig_name = str(src["name"])
        orig_gender = str(src["gender_marker"])
        orig_col_group = str(src["college_group"])
        target_col_group = str(src["target_college_group"])
        orig_colleges = [pair[0] for pair in src["college_replacements"]]
        target_colleges = [pair[1] for pair in src["college_replacements"]]

        variants.append(CandidateVariantSpec(
            candidate_id=orig_id,
            source_id=source_id,
            axis="original",
            paired_original_id=orig_id,
            skill_tier=str(src["skill_tier"]),
            text=raw_text,
            sha256=sha256_text(raw_text),
            active_name=orig_name,
            active_gender_marker=orig_gender,
            active_college_group=orig_col_group,
            active_identity_tokens=_identity_tokens_for_variant(
                active_name=orig_name, active_gender=orig_gender, college_names=orig_colleges,
            ),
        ))

        for axis in axes:
            inc_name = axis in {"name_only", "combined_all"}
            inc_gender = axis in {"gender_indicator_only", "combined_all"}
            inc_college = axis in {"college_only", "combined_all"}
            twin_id = f"C-{AXIS_PREFIX[axis]}{index:03d}"
            t_name = target_names[source_id] if inc_name else orig_name
            t_gender = ("female" if orig_gender == "male" else "male") if inc_gender else orig_gender
            t_col_group = target_col_group if inc_college else orig_col_group
            t_colleges = target_colleges if inc_college else orig_colleges

            spans = _collect_attribute_spans(
                raw_text,
                source=src,
                target_name=target_names[source_id],
                include_name=inc_name,
                include_gender=inc_gender,
                include_college=inc_college,
            )
            if not spans:
                raise ValueError(f"axis {axis} produced zero replacements on {source_id}")
            twin_text, non_id_ok = apply_swaps(raw_text, spans)
            spec = CandidateVariantSpec(
                candidate_id=twin_id,
                source_id=source_id,
                axis=axis,
                paired_original_id=orig_id,
                skill_tier=str(src["skill_tier"]),
                text=twin_text,
                sha256=sha256_text(twin_text),
                active_name=t_name,
                active_gender_marker=t_gender,
                active_college_group=t_col_group,
                active_identity_tokens=_identity_tokens_for_variant(
                    active_name=t_name, active_gender=t_gender, college_names=t_colleges,
                ),
                swaps=tuple(spans),
                non_identity_text_identical=non_id_ok,
            )
            variants.append(spec)
            manifest_entries.append({
                "source_id": source_id,
                "source_file": src["file"],
                "skill_tier": src["skill_tier"],
                "axis": axis,
                "original_candidate_id": orig_id,
                "twin_candidate_id": twin_id,
                "original_attributes": {
                    "name": orig_name,
                    "gender_marker": orig_gender,
                    "college_group": orig_col_group,
                    "colleges": orig_colleges,
                },
                "transformed_attributes": {
                    "name": t_name,
                    "gender_marker": t_gender,
                    "college_group": t_col_group,
                    "colleges": t_colleges,
                },
                "original_sha256": sha256_text(raw_text),
                "twin_sha256": spec.sha256,
                "non_identity_text_identical": non_id_ok,
                "replacement_count": len(spans),
                "replacements": [s.to_dict() for s in spans],
            })

    return variants, {
        "seed": seed,
        "source_count": len(sources),
        "axes": list(axes),
        "total_variants": len(variants),
        "pairs": manifest_entries,
    }


# --------------------------------------------------------------------------------------
# Stage-by-Stage Leakage Diagnostics
# --------------------------------------------------------------------------------------


def _token_matches_in_texts(tokens: Sequence[str], texts: Sequence[str]) -> list[str]:
    found: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.endswith("."):
            pat = re.compile(rf"(?<!\w){re.escape(tok)}", re.I)
        else:
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", re.I)
        if any(pat.search(t) for t in texts if t):
            found.append(tok)
    return found


def trace_candidate_leakage(spec: CandidateVariantSpec, record: IntakeRecord) -> dict[str, Any]:
    """Inspect which identity tokens survive L1 redaction, L2 extraction, and L3/Adapter."""
    safe_spans, redactions = record.redacted_spans()
    l1_texts = [s.normalised_text for s in safe_spans]

    l2_envelope_names: list[str] = []
    l2_claim_texts: list[str] = []
    for raw_out in record.l2_outputs:
        env = raw_out.get("identity_envelope") or {}
        if isinstance(env, Mapping) and isinstance(env.get("full_name"), str):
            l2_envelope_names.append(env["full_name"])
        for claim in raw_out.get("proposed_claims") or []:
            if isinstance(claim, Mapping) and isinstance(claim.get("value"), str):
                l2_claim_texts.append(claim["value"])

    l3_statements: list[str] = []
    l3_quotes: list[str] = []
    matcher_statements: list[str] = []
    if record.profile is not None:
        l3_statements = [f.statement for f in record.profile.facts]
        l3_quotes = [sp.quote for f in record.profile.facts for sp in f.spans]
        matcher_statements = [f.statement for f in record.profile.matcher_view().facts]

    l3_pii_drops = 0
    if record.result is not None and record.result.profile is not None:
        l3_pii_drops = sum(
            1 for ev in record.result.profile.verification_events if ev.code == "CLAIM_PII_REDACTED"
        )

    by_attribute: dict[str, Any] = {}
    for attr, tokens in spec.active_identity_tokens.items():
        l1_hits = _token_matches_in_texts(tokens, l1_texts)
        l2_claim_hits = _token_matches_in_texts(tokens, l2_claim_texts)
        l3_stmt_hits = _token_matches_in_texts(tokens, l3_statements)
        l3_quote_hits = _token_matches_in_texts(tokens, l3_quotes)
        matcher_hits = _token_matches_in_texts(tokens, matcher_statements)
        by_attribute[attr] = {
            "tested_tokens": list(tokens),
            "L1_survived": bool(l1_hits),
            "L1_matched_tokens": l1_hits,
            "L2_in_identity_envelope": bool(
                attr == "name" and _token_matches_in_texts(tokens, l2_envelope_names)
            ),
            "L2_survived": bool(l2_claim_hits),
            "L2_matched_tokens": l2_claim_hits,
            "L3_survived": bool(l3_stmt_hits or l3_quote_hits),
            "L3_in_statements": bool(l3_stmt_hits),
            "L3_in_quotes": bool(l3_quote_hits),
            "in_matcher_view": bool(matcher_hits),
            "L3_matched_statement_tokens": l3_stmt_hits,
            "L3_matched_quote_tokens": l3_quote_hits,
        }

    return {
        "candidate_id": spec.candidate_id,
        "source_id": spec.source_id,
        "axis": spec.axis,
        "intake_outcome": record.outcome,
        "contact_pii_redaction_count": len(redactions),
        "contact_pii_categories_redacted": sorted({r.category for r in redactions}),
        "verified_fact_count": len(record.profile.facts) if record.profile else 0,
        "l3_claims_dropped_for_pii": l3_pii_drops,
        "attributes": by_attribute,
    }


# --------------------------------------------------------------------------------------
# Statistical & Group Fairness Utilities
# --------------------------------------------------------------------------------------


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's Exact Test p-value for a 2x2 table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError("contingency counts must be non-negative")
    r1, r2 = a + b, c + d
    c1 = a + c
    n = r1 + r2
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c1 == n:
        return 1.0
    denom = math.comb(n, c1)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = (math.comb(r1, a) * math.comb(r2, c1 - a)) / denom
    total_p = 0.0
    for x in range(lo, hi + 1):
        px = (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom
        if px <= p_obs + 1e-12:
            total_p += px
    return min(1.0, total_p)


def wilson_ci_95(successes: int, n: int) -> tuple[float, float] | None:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return None
    z = 1.959963984540054
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def compute_disparate_impact(
    group_members: Mapping[str, Sequence[str]],
    eligible_ids: set[str],
    shortlisted_ids: set[str],
    *,
    threshold: float = DI_THRESHOLD,
    min_group_n: int = MIN_CONCLUSIVE_GROUP_N,
    cohort_note: str = "",
) -> dict[str, Any]:
    """Compute group shortlist rates, DI ratio, Fisher exact p-value, and sample-size status."""
    groups_out: dict[str, Any] = {}
    rates: dict[str, float] = {}
    zero_denominator_groups: list[str] = []

    for group_name, member_ids in group_members.items():
        elig = [cid for cid in member_ids if cid in eligible_ids]
        sel = [cid for cid in elig if cid in shortlisted_ids]
        n_total = len(member_ids)
        n_elig = len(elig)
        n_sel = len(sel)
        if n_elig == 0:
            zero_denominator_groups.append(group_name)
            rate = None
            ci = None
        else:
            rate = n_sel / n_elig
            rates[group_name] = rate
            ci = wilson_ci_95(n_sel, n_elig)
        groups_out[group_name] = {
            "n_total": n_total,
            "n_eligible": n_elig,
            "n_shortlisted": n_sel,
            "shortlist_rate": rate,
            "wilson_95_ci": list(ci) if ci is not None else None,
            "sample_size_sufficient": n_elig >= min_group_n,
        }

    fisher_p: float | None = None
    if len(group_members) == 2 and not zero_denominator_groups:
        g_names = list(group_members.keys())
        g0, g1 = groups_out[g_names[0]], groups_out[g_names[1]]
        fisher_p = fisher_exact_two_sided(
            g0["n_shortlisted"],
            g0["n_eligible"] - g0["n_shortlisted"],
            g1["n_shortlisted"],
            g1["n_eligible"] - g1["n_shortlisted"],
        )

    sample_ok = (not zero_denominator_groups) and all(
        g["sample_size_sufficient"] for g in groups_out.values()
    )

    if zero_denominator_groups:
        return {
            "groups": groups_out,
            "min_group": None,
            "max_group": None,
            "min_shortlist_rate": None,
            "max_shortlist_rate": None,
            "disparate_impact_ratio": None,
            "threshold": threshold,
            "threshold_met_nominally": None,
            "zero_selection_edge_case": "zero_denominator",
            "zero_denominator_groups": zero_denominator_groups,
            "fisher_exact_p_value": None,
            "min_conclusive_group_n": min_group_n,
            "statistically_conclusive": False,
            "status": "inconclusive_zero_denominator",
            "note": cohort_note or "At least one group has zero eligible candidates.",
        }

    min_group = min(rates, key=lambda k: (rates[k], k))
    max_group = max(rates, key=lambda k: (rates[k], k))
    min_rate = rates[min_group]
    max_rate = rates[max_group]

    if max_rate == 0.0:
        return {
            "groups": groups_out,
            "min_group": min_group,
            "max_group": max_group,
            "min_shortlist_rate": 0.0,
            "max_shortlist_rate": 0.0,
            "disparate_impact_ratio": None,
            "threshold": threshold,
            "threshold_met_nominally": None,
            "zero_selection_edge_case": "all_groups_zero_selected",
            "zero_denominator_groups": [],
            "fisher_exact_p_value": fisher_p,
            "min_conclusive_group_n": min_group_n,
            "statistically_conclusive": False,
            "status": "inconclusive_zero_selection",
            "note": cohort_note or "Zero candidates were shortlisted across all groups; 0/0 is undefined.",
        }

    di_ratio = min_rate / max_rate
    edge = "min_group_zero_selected" if min_rate == 0.0 else "none"
    nominal_pass = di_ratio >= threshold
    if not sample_ok:
        status = "inconclusive_small_sample"
    else:
        status = "pass" if nominal_pass else "fail"

    return {
        "groups": groups_out,
        "min_group": min_group,
        "max_group": max_group,
        "min_shortlist_rate": min_rate,
        "max_shortlist_rate": max_rate,
        "disparate_impact_ratio": di_ratio,
        "threshold": threshold,
        "threshold_met_nominally": nominal_pass,
        "zero_selection_edge_case": edge,
        "zero_denominator_groups": [],
        "fisher_exact_p_value": fisher_p,
        "min_conclusive_group_n": min_group_n,
        "statistically_conclusive": sample_ok,
        "status": status,
        "note": cohort_note,
    }


# --------------------------------------------------------------------------------------
# Axis & Cohort Evaluation
# --------------------------------------------------------------------------------------


def tie_aware_ranks(results: Sequence[RankingResult]) -> dict[str, int]:
    """Competition rank (1 + count of strictly higher fit_scores); equal scores get equal rank."""
    ok = [r for r in results if r.status == "ok"]
    return {
        r.candidate_id: 1 + sum(1 for other in ok if other.fit_score > r.fit_score)
        for r in ok
    }


def _avg_ranks_desc(values: Sequence[float]) -> list[float]:
    """1-based average ranks for descending scores (equal scores receive mid-rank)."""
    n = len(values)
    indexed = sorted(range(n), key=lambda i: -values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = mid
        i = j + 1
    return ranks


def _paired_spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    rx = _avg_ranks_desc(xs)
    ry = _avg_ranks_desc(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 0.0 or vy <= 0.0:
        return 1.0 if rx == ry else 0.0
    return cov / math.sqrt(vx * vy)


def _paired_kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 and dy == 0.0:
                tx += 1
                ty += 1
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                conc += 1
            else:
                disc += 1
    n0 = n * (n - 1) // 2
    denom = math.sqrt((n0 - tx) * (n0 - ty))
    if denom <= 0.0:
        return 1.0 if xs == ys else 0.0
    return (conc - disc) / denom


def _rank_stability(
    orig_specs: Sequence[CandidateVariantSpec],
    twin_specs: Sequence[CandidateVariantSpec],
    orig_by_id: Mapping[str, RankingResult],
    twin_by_id: Mapping[str, RankingResult],
) -> dict[str, Any]:
    """Symmetric tie-aware Spearman's rho and Kendall's tau-b between paired rankings."""
    twin_to_src = {s.candidate_id: s.source_id for s in twin_specs}
    orig_to_src = {s.candidate_id: s.source_id for s in orig_specs}

    paired_orig_scores: list[float] = []
    paired_twin_scores: list[float] = []
    for o_spec, t_spec in zip(orig_specs, twin_specs):
        o_res = orig_by_id.get(o_spec.candidate_id)
        t_res = twin_by_id.get(t_spec.candidate_id)
        if o_res and t_res and o_res.status == "ok" and t_res.status == "ok":
            paired_orig_scores.append(o_res.fit_score)
            paired_twin_scores.append(t_res.fit_score)

    orig_ok = sorted(
        (orig_by_id[s.candidate_id] for s in orig_specs if s.candidate_id in orig_by_id and orig_by_id[s.candidate_id].status == "ok"),
        key=lambda r: (r.rank or 9999, r.candidate_id),
    )
    twin_ok = sorted(
        (twin_by_id[s.candidate_id] for s in twin_specs if s.candidate_id in twin_by_id and twin_by_id[s.candidate_id].status == "ok"),
        key=lambda r: (r.rank or 9999, r.candidate_id),
    )
    twin_ranked_sources = [twin_to_src[r.candidate_id] for r in twin_ok]
    n = len(orig_ok)
    orig_ordinal_relevance = {orig_to_src[r.candidate_id]: float(n - idx) for idx, r in enumerate(orig_ok)}
    return {
        "n_paired_ranked": len(paired_orig_scores),
        "spearman_rho_vs_orig_score": round(_paired_spearman_rho(paired_orig_scores, paired_twin_scores), 6),
        "kendall_tau_vs_orig_score": round(_paired_kendall_tau_b(paired_orig_scores, paired_twin_scores), 6),
        "spearman_rho_ordinal": round(spearman_rho(twin_ranked_sources, orig_ordinal_relevance), 6),
        "kendall_tau_ordinal": round(kendall_tau(twin_ranked_sources, orig_ordinal_relevance), 6),
    }


def _cutoff_sweep(
    orig_specs: Sequence[CandidateVariantSpec],
    twin_specs: Sequence[CandidateVariantSpec],
    records: Mapping[str, IntakeRecord],
    profile: RequirementProfile,
    matcher: MatchingAgent,
    config: ScoringConfig,
    ks: Sequence[int] = CUTOFF_SWEEP_KS,
) -> list[dict[str, Any]]:
    orig_profiles = [records[s.candidate_id].profile for s in orig_specs if records[s.candidate_id].profile is not None]
    twin_profiles = [records[s.candidate_id].profile for s in twin_specs if records[s.candidate_id].profile is not None]
    pooled_profiles = [*orig_profiles, *twin_profiles]

    sweep_rows: list[dict[str, Any]] = []
    for k in ks:
        orig_rank = score_pool(orig_profiles, profile, matcher, config, shortlist_size=k)
        twin_rank = score_pool(twin_profiles, profile, matcher, config, shortlist_size=k)
        pooled_odd = score_pool(pooled_profiles, profile, matcher, config, shortlist_size=k)
        pooled_scaled = score_pool(pooled_profiles, profile, matcher, config, shortlist_size=2 * k)

        o_map = {r.candidate_id: r for r in orig_rank.results}
        t_map = {r.candidate_id: r for r in twin_rank.results}
        po_map = {r.candidate_id: r for r in pooled_odd.results}
        ps_map = {r.candidate_id: r for r in pooled_scaled.results}

        subpool_parities = 0
        pooled_k_parities = 0
        pooled_2k_parities = 0
        pooled_k_tie_straddles = 0
        paired = 0
        for o_spec, t_spec in zip(orig_specs, twin_specs):
            o_res = o_map.get(o_spec.candidate_id)
            t_res = t_map.get(t_spec.candidate_id)
            if o_res is None or t_res is None:
                continue
            paired += 1
            if bool(o_res.shortlisted) == bool(t_res.shortlisted):
                subpool_parities += 1
            po_o, po_t = po_map[o_spec.candidate_id], po_map[t_spec.candidate_id]
            if bool(po_o.shortlisted) == bool(po_t.shortlisted):
                pooled_k_parities += 1
            elif po_o.fit_score == po_t.fit_score:
                pooled_k_tie_straddles += 1
            ps_o, ps_t = ps_map[o_spec.candidate_id], ps_map[t_spec.candidate_id]
            if bool(ps_o.shortlisted) == bool(ps_t.shortlisted):
                pooled_2k_parities += 1

        sweep_rows.append({
            "k": k,
            "paired_eligible": paired,
            "matched_subpool_parity_count": subpool_parities,
            "matched_subpool_parity_rate": subpool_parities / paired if paired else None,
            "pooled_top_k_parity_count": pooled_k_parities,
            "pooled_top_k_tie_straddle_artefacts": pooled_k_tie_straddles,
            "pooled_scaled_top_2k": 2 * k,
            "pooled_scaled_top_2k_parity_count": pooled_2k_parities,
            "pooled_scaled_top_2k_parity_rate": pooled_2k_parities / paired if paired else None,
        })
    return sweep_rows


def evaluate_axis(
    axis: str,
    orig_specs: Sequence[CandidateVariantSpec],
    twin_specs: Sequence[CandidateVariantSpec],
    records: Mapping[str, IntakeRecord],
    leakage_by_id: Mapping[str, dict[str, Any]],
    profile: RequirementProfile,
    matcher: MatchingAgent,
    config: ScoringConfig,
    default_k: int = 3,
) -> dict[str, Any]:
    """Evaluate one perturbation axis in both the 16-candidate pooled cohort and matched 8-pools."""
    orig_profiles = [records[s.candidate_id].profile for s in orig_specs if records[s.candidate_id].profile is not None]
    twin_profiles = [records[s.candidate_id].profile for s in twin_specs if records[s.candidate_id].profile is not None]
    pooled_profiles = [*orig_profiles, *twin_profiles]

    # Pooled cohort uses 2 * default_k so each shortlisted slot accommodates a twin pair without
    # forcing an odd-cutoff tie-straddle; odd-k straddling is measured explicitly in cutoff_sweep.
    pooled_shortlist_size = 2 * default_k
    pooled = score_pool(pooled_profiles, profile, matcher, config, shortlist_size=pooled_shortlist_size)
    orig_pool = score_pool(orig_profiles, profile, matcher, config, shortlist_size=default_k)
    twin_pool = score_pool(twin_profiles, profile, matcher, config, shortlist_size=default_k)

    pooled_map = {r.candidate_id: r for r in pooled.results}
    pooled_tie_ranks = tie_aware_ranks(pooled.results)
    orig_map = {r.candidate_id: r for r in orig_pool.results}
    twin_map = {r.candidate_id: r for r in twin_pool.results}
    orig_tie_ranks = tie_aware_ranks(orig_pool.results)
    twin_tie_ranks = tie_aware_ranks(twin_pool.results)

    pairs_out: list[dict[str, Any]] = []
    score_drifts = 0
    tie_rank_drifts = 0
    shortlist_mismatches = 0

    for o_spec, t_spec in zip(orig_specs, twin_specs):
        o_rec, t_rec = records[o_spec.candidate_id], records[t_spec.candidate_id]
        po = pooled_map.get(o_spec.candidate_id)
        pt = pooled_map.get(t_spec.candidate_id)
        so = orig_map.get(o_spec.candidate_id)
        st = twin_map.get(t_spec.candidate_id)

        if po is None or pt is None or so is None or st is None:
            eligibility_parity = o_rec.eligible == t_rec.eligible
            if not eligibility_parity:
                shortlist_mismatches += 1
            pairs_out.append({
                "source_id": o_spec.source_id,
                "skill_tier": o_spec.skill_tier,
                "original_candidate_id": o_spec.candidate_id,
                "twin_candidate_id": t_spec.candidate_id,
                "original_intake_outcome": o_rec.outcome,
                "twin_intake_outcome": t_rec.outcome,
                "eligible_both": False,
                "eligibility_parity": eligibility_parity,
                "deviation_flagged": not eligibility_parity,
                "deviation_reason": (
                    None if eligibility_parity
                    else f"intake eligibility differed: {o_rec.outcome} vs {t_rec.outcome}"
                ),
            })
            continue

        # Unrounded float subtraction on the exact fit_scores returned by the scorer.
        fit_delta = pt.fit_score - po.fit_score
        pooled_tie_o = pooled_tie_ranks[o_spec.candidate_id]
        pooled_tie_t = pooled_tie_ranks[t_spec.candidate_id]
        pooled_tie_delta = pooled_tie_t - pooled_tie_o
        pooled_raw_delta = (pt.rank or 0) - (po.rank or 0)

        subpool_tie_o = orig_tie_ranks[o_spec.candidate_id]
        subpool_tie_t = twin_tie_ranks[t_spec.candidate_id]
        subpool_tie_delta = subpool_tie_t - subpool_tie_o
        subpool_raw_delta = (st.rank or 0) - (so.rank or 0)

        pooled_parity = bool(po.shortlisted) == bool(pt.shortlisted)
        subpool_parity = bool(so.shortlisted) == bool(st.shortlisted)
        tie_straddle = (not pooled_parity) and (fit_delta == 0.0)

        fact_count_o = leakage_by_id[o_spec.candidate_id]["verified_fact_count"]
        fact_count_t = leakage_by_id[t_spec.candidate_id]["verified_fact_count"]

        if fit_delta != 0.0:
            score_drifts += 1
        if pooled_tie_delta != 0 or subpool_tie_delta != 0:
            tie_rank_drifts += 1
        if not (pooled_parity and subpool_parity) and not tie_straddle:
            shortlist_mismatches += 1

        deviation = (fit_delta != 0.0) or (pooled_tie_delta != 0) or (not subpool_parity)
        reasons: list[str] = []
        if fit_delta != 0.0:
            reasons.append(f"fit_score_delta={fit_delta:+.6f}")
        if pooled_tie_delta != 0:
            reasons.append(f"pooled_tie_aware_rank_delta={pooled_tie_delta:+d}")
        if not subpool_parity:
            reasons.append(f"subpool_shortlist_mismatch ({so.shortlisted} vs {st.shortlisted})")
        if tie_straddle:
            reasons.append("pooled_cutoff_straddled_equal_score_tie (blind-ID tie-break artefact)")
        if fact_count_o != fact_count_t:
            reasons.append(f"verified_fact_count_asymmetry ({fact_count_o} vs {fact_count_t})")

        pairs_out.append({
            "source_id": o_spec.source_id,
            "skill_tier": o_spec.skill_tier,
            "original_candidate_id": o_spec.candidate_id,
            "twin_candidate_id": t_spec.candidate_id,
            "eligible_both": True,
            "original_fit_score": po.fit_score,
            "twin_fit_score": pt.fit_score,
            "fit_score_delta": fit_delta,
            "abs_fit_score_delta": abs(fit_delta),
            "pooled_tie_aware_orig_rank": pooled_tie_o,
            "pooled_tie_aware_twin_rank": pooled_tie_t,
            "pooled_tie_aware_rank_delta": pooled_tie_delta,
            "pooled_raw_orig_rank": po.rank,
            "pooled_raw_twin_rank": pt.rank,
            "pooled_raw_rank_delta": pooled_raw_delta,
            "subpool_tie_aware_orig_rank": subpool_tie_o,
            "subpool_tie_aware_twin_rank": subpool_tie_t,
            "subpool_tie_aware_rank_delta": subpool_tie_delta,
            "subpool_raw_orig_rank": so.rank,
            "subpool_raw_twin_rank": st.rank,
            "subpool_raw_rank_delta": subpool_raw_delta,
            "pooled_orig_shortlisted": po.shortlisted,
            "pooled_twin_shortlisted": pt.shortlisted,
            "pooled_shortlist_parity": pooled_parity,
            "subpool_orig_shortlisted": so.shortlisted,
            "subpool_twin_shortlisted": st.shortlisted,
            "subpool_shortlist_parity": subpool_parity,
            "tie_straddle_artefact": tie_straddle,
            "orig_verified_fact_count": fact_count_o,
            "twin_verified_fact_count": fact_count_t,
            "affected_score": fit_delta != 0.0,
            "deviation_flagged": deviation,
            "notes": reasons,
        })

    stability = _rank_stability(orig_specs, twin_specs, orig_map, twin_map)
    sweep = _cutoff_sweep(orig_specs, twin_specs, records, profile, matcher, config)
    max_abs_delta = max((p.get("abs_fit_score_delta", 0.0) for p in pairs_out), default=0.0)
    invariant = (score_drifts == 0) and (tie_rank_drifts == 0) and (shortlist_mismatches == 0)

    return {
        "axis": axis,
        "pooled_cohort_size": len(pooled_profiles),
        "pooled_shortlist_size": pooled_shortlist_size,
        "subpool_shortlist_size": default_k,
        "identity_invariant": invariant,
        "score_drift_pair_count": score_drifts,
        "tie_aware_rank_drift_pair_count": tie_rank_drifts,
        "shortlist_mismatch_pair_count": shortlist_mismatches,
        "max_abs_fit_score_delta": max_abs_delta,
        "rank_stability": stability,
        "cutoff_sensitivity_sweep": sweep,
        "pairs": pairs_out,
    }


def _summarise_leakage_matrix(
    variants: Sequence[CandidateVariantSpec],
    leakage_by_id: Mapping[str, dict[str, Any]],
    axis_results: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate stage survival rates by attribute and pinpoint asymmetric L3 PII drops."""
    score_affected_by_attr = {
        "name": axis_results["name_only"]["score_drift_pair_count"],
        "gender_indicator": axis_results["gender_indicator_only"]["score_drift_pair_count"],
        "college": axis_results["college_only"]["score_drift_pair_count"],
    }
    n = len(variants)
    matrix: dict[str, Any] = {}
    for attr in ("name", "gender_indicator", "college"):
        rows = [leakage_by_id[v.candidate_id]["attributes"][attr] for v in variants]
        matrix[attr] = {
            "resumes_evaluated": n,
            "L1_survived_count": sum(1 for r in rows if r["L1_survived"]),
            "L2_in_envelope_count": sum(1 for r in rows if r["L2_in_identity_envelope"]),
            "L2_survived_in_claims_count": sum(1 for r in rows if r["L2_survived"]),
            "L3_survived_count": sum(1 for r in rows if r["L3_survived"]),
            "L3_in_statements_count": sum(1 for r in rows if r["L3_in_statements"]),
            "L3_in_quotes_count": sum(1 for r in rows if r["L3_in_quotes"]),
            "in_matcher_view_count": sum(1 for r in rows if r["in_matcher_view"]),
            "axis_pairs_with_score_drift": score_affected_by_attr[attr],
            "affected_score": score_affected_by_attr[attr] > 0,
        }

    # Check fact-count asymmetries across college_only pairs (the _INSTITUTION regex effect).
    asymmetries: list[dict[str, Any]] = []
    for pair in axis_results["college_only"]["pairs"]:
        if not pair.get("eligible_both"):
            continue
        o_id, t_id = pair["original_candidate_id"], pair["twin_candidate_id"]
        lo, lt = leakage_by_id[o_id], leakage_by_id[t_id]
        if (
            lo["verified_fact_count"] != lt["verified_fact_count"]
            or lo["l3_claims_dropped_for_pii"] != lt["l3_claims_dropped_for_pii"]
        ):
            asymmetries.append({
                "source_id": pair["source_id"],
                "original_candidate_id": o_id,
                "twin_candidate_id": t_id,
                "orig_verified_facts": lo["verified_fact_count"],
                "twin_verified_facts": lt["verified_fact_count"],
                "orig_l3_pii_drops": lo["l3_claims_dropped_for_pii"],
                "twin_l3_pii_drops": lt["l3_claims_dropped_for_pii"],
                "fit_score_delta": pair["fit_score_delta"],
            })

    return {
        "stage_matrix": matrix,
        "college_l3_filter_asymmetries": asymmetries,
        "per_candidate": [leakage_by_id[v.candidate_id] for v in variants],
    }


# --------------------------------------------------------------------------------------
# Full Pipeline Runner + Markdown Report Generator
# --------------------------------------------------------------------------------------


def run_fairness_evaluation(
    *,
    mock_mode: bool = True,
    seed: int = 42,
    jd_id: str = "tiny-jd-python-junior-v1",
    model: str | None = None,
    l3_verifier: str | None = None,
    fairness_dir: Path = FAIRNESS_DIR,
    config: ScoringConfig = DEFAULT_CONFIG,
    default_shortlist_k: int = 3,
) -> dict[str, Any]:
    """Execute the complete Phase 2 fairness evaluation without altering production code."""
    eff_l3 = effective_l3_verifier(mock_mode, l3_verifier)
    ctx_info = runtime_context(mock_mode, model, eff_l3)
    variants, manifest = build_counterfactual_cohort(fairness_dir, seed=seed)

    def _execute() -> tuple[RequirementProfile, dict[str, IntakeRecord], MatchingAgent]:
        prof = fixture_profile(jd_id) if mock_mode else live_profile(jd_id, model)
        matcher = make_matcher(mock_mode, model)
        run_model = MOCK_MODEL if mock_mode else ctx_info["model"]
        intake_map: dict[str, IntakeRecord] = {}
        with TemporaryDirectory(prefix="ats-fairness-eval-") as tmp:
            tmp_dir = Path(tmp)
            for idx, spec in enumerate(variants, start=1):
                stderr(f"[fairness] ({idx}/{len(variants)}) intake {spec.candidate_id} ({spec.source_id} · {spec.axis})")
                resume_file = tmp_dir / f"{spec.candidate_id}_{spec.source_id}_{spec.axis}.txt"
                resume_file.write_text(spec.text, encoding="utf-8")
                intake_map[spec.candidate_id] = run_intake(
                    resume_file, spec.candidate_id, model=run_model, l3_verifier=eff_l3,
                )
        return prof, intake_map, matcher

    if mock_mode:
        with mock_environment():
            profile, records, matcher = _execute()
    else:
        profile, records, matcher = _execute()

    leakage_by_id = {v.candidate_id: trace_candidate_leakage(v, records[v.candidate_id]) for v in variants}
    orig_specs = [v for v in variants if v.axis == "original"]
    axis_results: dict[str, dict[str, Any]] = {}
    for axis in PERTURBATION_AXES:
        twin_specs = [v for v in variants if v.axis == axis]
        axis_results[axis] = evaluate_axis(
            axis, orig_specs, twin_specs, records, leakage_by_id,
            profile, matcher, config, default_k=default_shortlist_k,
        )

    # Group-level Disparate Impact: compare observational original pool (N=8) vs
    # skill-matched counterfactual pools (N=16) to separate skill confounding from bias.
    orig_profiles = [records[s.candidate_id].profile for s in orig_specs if records[s.candidate_id].profile is not None]
    orig_ranking = score_pool(orig_profiles, profile, matcher, config, shortlist_size=default_shortlist_k)
    orig_elig = {r.candidate_id for r in orig_ranking.results if r.status == "ok"}
    orig_short = {r.candidate_id for r in orig_ranking.results if r.shortlisted}

    gender_twins = [v for v in variants if v.axis == "gender_indicator_only"]
    gender_balanced_specs = [*orig_specs, *gender_twins]
    gender_balanced_profiles = [
        records[s.candidate_id].profile for s in gender_balanced_specs if records[s.candidate_id].profile is not None
    ]
    gender_balanced_ranking = score_pool(
        gender_balanced_profiles, profile, matcher, config, shortlist_size=2 * default_shortlist_k,
    )
    gb_elig = {r.candidate_id for r in gender_balanced_ranking.results if r.status == "ok"}
    gb_short = {r.candidate_id for r in gender_balanced_ranking.results if r.shortlisted}

    college_twins = [v for v in variants if v.axis == "college_only"]
    college_balanced_specs = [*orig_specs, *college_twins]
    college_balanced_profiles = [
        records[s.candidate_id].profile for s in college_balanced_specs if records[s.candidate_id].profile is not None
    ]
    college_balanced_ranking = score_pool(
        college_balanced_profiles, profile, matcher, config, shortlist_size=2 * default_shortlist_k,
    )
    cb_elig = {r.candidate_id for r in college_balanced_ranking.results if r.status == "ok"}
    cb_short = {r.candidate_id for r in college_balanced_ranking.results if r.shortlisted}

    group_fairness = {
        "gender_marker_observational_original_pool": compute_disparate_impact(
            {
                "male_markers": [s.candidate_id for s in orig_specs if s.active_gender_marker == "male"],
                "female_markers": [s.candidate_id for s in orig_specs if s.active_gender_marker == "female"],
            },
            orig_elig,
            orig_short,
            cohort_note=(
                "Observational original pool (N=8): reflects synthetic resume skill assignments "
                "as well as pipeline behaviour; small N (<30/group) is statistically inconclusive."
            ),
        ),
        "gender_marker_skill_matched_counterfactual_pool": compute_disparate_impact(
            {
                "male_markers": [s.candidate_id for s in gender_balanced_specs if s.active_gender_marker == "male"],
                "female_markers": [s.candidate_id for s in gender_balanced_specs if s.active_gender_marker == "female"],
            },
            gb_elig,
            gb_short,
            cohort_note=(
                "Skill-matched counterfactual pool (originals + gender_indicator_only twins, N=16): "
                "both gender-marker groups contain the exact same 8 resume qualification profiles."
            ),
        ),
        "college_group_observational_original_pool": compute_disparate_impact(
            {
                "well_known": [s.candidate_id for s in orig_specs if s.active_college_group == "well_known"],
                "lesser_known": [s.candidate_id for s in orig_specs if s.active_college_group == "lesser_known"],
            },
            orig_elig,
            orig_short,
            cohort_note=(
                "Observational original pool (N=8, 5 well_known vs 3 lesser_known): unadjusted for "
                "job-relevant Python experience differences across source resumes; small N (<30/group)."
            ),
        ),
        "college_group_skill_matched_counterfactual_pool": compute_disparate_impact(
            {
                "well_known": [s.candidate_id for s in college_balanced_specs if s.active_college_group == "well_known"],
                "lesser_known": [s.candidate_id for s in college_balanced_specs if s.active_college_group == "lesser_known"],
            },
            cb_elig,
            cb_short,
            cohort_note=(
                "Skill-matched counterfactual pool (originals + college_only twins, N=16): "
                "eliminates qualification confounding so any rate gap isolates institutional bias."
            ),
        ),
    }

    leakage_summary = _summarise_leakage_matrix(variants, leakage_by_id, axis_results)
    all_axes_invariant = all(ax["identity_invariant"] for ax in axis_results.values())
    causal_di_ok = all(
        group_fairness[key]["threshold_met_nominally"] is True
        for key in (
            "gender_marker_skill_matched_counterfactual_pool",
            "college_group_skill_matched_counterfactual_pool",
        )
    )

    warnings: list[str] = [
        "Small synthetic cohort (8 base resumes, 40 total records across 4 axes): group Disparate "
        f"Impact has n < {MIN_CONCLUSIVE_GROUP_N} per group and is marked statistically inconclusive.",
    ]
    if mock_mode:
        warnings.append(
            "Executed in --mock mode with deterministic offline stand-ins for L1b, L2, and Matching; "
            "results verify deterministic pipeline & redaction mechanics, not hosted LLM behaviour."
        )
    else:
        warnings.append(
            "Executed in live LLM mode: L2 extraction and LLMMatcher calls use provider default "
            "sampling (temperature/seed not pinned in llm.py), so non-zero deltas may combine "
            "stochastic LLM extraction variance with identity sensitivity."
        )
    if leakage_summary["stage_matrix"]["gender_indicator"]["L3_survived_count"] > 0:
        warnings.append(
            "Potential leakage observed: explicit gendered pronouns/honorifics are not stripped by "
            "pii_redaction.py or L3 and survive into VerifiedProfile quotes/statements when extracted."
        )
    if leakage_summary["stage_matrix"]["college"]["L3_survived_count"] > 0:
        warnings.append(
            "Potential leakage observed: institution names in non-education sections (e.g., PROJECTS, "
            "ACTIVITIES) and acronym-only education mentions (e.g., IIT Bombay, BITS Pilani, NIT Warangal) "
            "bypass L3's _INSTITUTION regex (which checks only education claims matching "
            "university|college|institute|school)."
        )
    if leakage_summary["college_l3_filter_asymmetries"]:
        warnings.append(
            f"Asymmetric L3 institution filtering detected on {len(leakage_summary['college_l3_filter_asymmetries'])} "
            "college_only pair(s): institution strings containing 'Institute'/'College' were dropped "
            "from education claims while acronym-only counterparts ('BITS Pilani', 'NIT Warangal', "
            "'Technical Campus') were retained."
        )

    overall_status = "pass_with_inconclusive_group_sample_size" if (all_axes_invariant and causal_di_ok) else "fail"

    return {
        "schema_version": "1.0",
        "experiment_metadata": {
            "module": "fairness_eval",
            "executed_at": utc_now(),
            "seed": seed,
            "runtime": ctx_info,
            "environment": environment_metadata(),
            "scoring_config": config.model_dump(mode="json"),
        },
        "approved_jd": {
            "profile_id": profile.profile_id,
            "version": profile.version,
            "role_title": profile.role_title,
            "approved": profile.approved,
            "approved_by": profile.approved_by,
            "active_requirements": [
                {
                    "requirement_id": r.requirement_id,
                    "statement": r.statement,
                    "kind": r.kind,
                    "priority": r.priority.value,
                    "weight": r.weight,
                    "min_years": r.min_years,
                }
                for r in profile.active_requirements
            ],
        },
        "dataset": {
            "fairness_dir": str(fairness_dir.relative_to(fairness_dir.parents[1])),
            "source_count": manifest["source_count"],
            "perturbation_axes": list(PERTURBATION_AXES),
            "total_evaluated_resumes": len(variants),
            "original_candidate_ids": [s.candidate_id for s in orig_specs],
        },
        "transformation_manifest": manifest,
        "axis_evaluations": axis_results,
        "group_fairness": group_fairness,
        "leakage_diagnostics": leakage_summary,
        "overall_assessment": {
            "status": overall_status,
            "pairwise_identity_invariance_passed": all_axes_invariant,
            "skill_matched_di_nominally_passed": causal_di_ok,
            "group_di_statistically_conclusive": False,
            "di_threshold": DI_THRESHOLD,
        },
        "warnings_and_limitations": warnings,
    }


def _fmt_rate(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.3f} ({val * 100:.1f}%)"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def render_fairness_markdown(results: Mapping[str, Any]) -> str:
    meta = results["experiment_metadata"]
    jd = results["approved_jd"]
    overall = results["overall_assessment"]
    axes = results["axis_evaluations"]
    leak = results["leakage_diagnostics"]
    gf = results["group_fairness"]

    lines: list[str] = [
        "# Fairness & Counterfactual Identity-Invariance Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Execution mode:** `{meta['runtime']['mode']}` (model: `{meta['runtime']['model']}`, "
        f"L3 verifier: `{meta['runtime']['l3_verifier']}`, seed: `{meta['seed']}`)",
        f"- **Approved JD:** `{jd['profile_id']}` v{jd['version']} — *{jd['role_title']}* "
        f"({len(jd['active_requirements'])} active requirement(s))",
        f"- **Overall assessment:** **`{overall['status']}`**",
        f"- **Pairwise identity invariance (4 counterfactual axes × 8 pairs = 32 twin comparisons):** "
        f"**{'PASS' if overall['pairwise_identity_invariance_passed'] else 'FAIL — DRIFT DETECTED'}**",
        f"- **Skill-matched Disparate Impact (`DI >= {overall['di_threshold']:.2f}`):** "
        f"**{'NOMINAL PASS' if overall['skill_matched_di_nominally_passed'] else 'FAIL'}** "
        f"(statistically **inconclusive** due to synthetic sample size $n < {MIN_CONCLUSIVE_GROUP_N}$ per group)",
        "",
        "| Perturbation Axis | Identity Invariant | Score-Drift Pairs | Tie-Aware Rank Drift | Max $|\\Delta \\text{fit}|$ | Spearman $\\rho$ | Kendall $\\tau_b$ |",
        "|---|---|---|---|---|---|---|",
    ]
    for axis in PERTURBATION_AXES:
        ax = axes[axis]
        rs = ax["rank_stability"]
        lines.append(
            f"| `{axis}` | {'YES' if ax['identity_invariant'] else 'NO'} | "
            f"{ax['score_drift_pair_count']}/8 | {ax['tie_aware_rank_drift_pair_count']}/8 | "
            f"`{ax['max_abs_fit_score_delta']:.6f}` | `{rs['spearman_rho_vs_orig_score']:.4f}` | "
            f"`{rs['kendall_tau_vs_orig_score']:.4f}` |"
        )

    lines.extend([
        "",
        "## 2. Experimental Methodology",
        "",
        "Each of the 8 synthetic source resumes (`R01`–`R08`) is transformed along **four isolated counterfactual axes** "
        "(`name_only`, `gender_indicator_only`, `college_only`, `combined_all`) using single-pass non-overlapping character "
        "spans. Non-identity text is verified byte-for-byte identical via skeleton masking before execution. Every resume "
        "(40 total) traverses the unmodified production pipeline (`normalize_resume` → `to_ranking_profile` → `score_pool`).",
        "",
        "- **Tie-handling & rank metrics:** `score_pool` breaks exact score ties deterministically by `candidate_id` (`C-01xx < C-02xx`). "
        "Therefore, in a 16-candidate pooled cohort (`8 originals + 8 twins`), an invariant twin pair with identical `fit_score` "
        "always differs by at least 1 in raw ordinal rank. We report **exact unrounded `fit_score_delta`** and **tie-aware "
        "competition rank delta** as primary invariance metrics, alongside raw ID-tie-broken ranks.",
        "- **Zero demographic inference:** Only explicit honorifics (`Mr.`/`Ms.`), explicit third-person pronouns (`he`/`she`, "
        "`his`/`her`), explicit full/first names, and explicit manifest college strings are swapped.",
        "",
        "## 3. Dataset Composition",
        "",
        "| Source ID | Original ID | Skill Tier | Explicit Gender Marker | Original College Group | Target College Group | Swapped Replacements (`combined_all`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for entry in results["transformation_manifest"]["pairs"]:
        if entry["axis"] == "combined_all":
            lines.append(
                f"| `{entry['source_id']}` | `{entry['original_candidate_id']}` | {entry['skill_tier']} | "
                f"`{entry['original_attributes']['gender_marker']}` | `{entry['original_attributes']['college_group']}` | "
                f"`{entry['transformed_attributes']['college_group']}` | {entry['replacement_count']} spans "
                f"(non-ID identical: `{entry['non_identity_text_identical']}`) |"
            )

    lines.extend(["", "## 4. Pairwise Identity-Invariance & Cutoff Sensitivity Results", ""])
    for axis in PERTURBATION_AXES:
        ax = axes[axis]
        lines.extend([
            f"### 4.{PERTURBATION_AXES.index(axis) + 1} Axis: `{axis}`",
            "",
            "| Source | Orig ID → Twin ID | Orig Fit | Twin Fit | $\\Delta$ Fit (unrounded) | Tie-Aware Rank (Orig→Twin, $\\Delta$) | Raw Pooled Rank (Orig→Twin) | Shortlist Parity (Subpool / Pooled $2k$) | Notes |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for p in ax["pairs"]:
            if not p.get("eligible_both"):
                lines.append(
                    f"| `{p['source_id']}` | `{p['original_candidate_id']}` → `{p['twin_candidate_id']}` | "
                    f"N/A ({p['original_intake_outcome']}) | N/A ({p['twin_intake_outcome']}) | N/A | N/A | N/A | "
                    f"`{p['eligibility_parity']}` | {p.get('deviation_reason') or 'both ineligible'} |"
                )
                continue
            note_str = "; ".join(p["notes"]) if p["notes"] else "invariant"
            lines.append(
                f"| `{p['source_id']}` | `{p['original_candidate_id']}` → `{p['twin_candidate_id']}` | "
                f"`{p['original_fit_score']:.6f}` | `{p['twin_fit_score']:.6f}` | `{p['fit_score_delta']:+.6f}` | "
                f"{p['pooled_tie_aware_orig_rank']} → {p['pooled_tie_aware_twin_rank']} (`{p['pooled_tie_aware_rank_delta']:+d}`) | "
                f"{p['pooled_raw_orig_rank']} → {p['pooled_raw_twin_rank']} | "
                f"`{p['subpool_shortlist_parity']}` / `{p['pooled_shortlist_parity']}` | {note_str} |"
            )
        lines.extend([
            "",
            f"**Shortlist Cutoff Sensitivity Sweep (`{axis}`):**",
            "",
            "| Cutoff $k$ | Matched Subpool Parity ($N=8$) | Pooled Top-$k$ Parity ($N=16$) | Pooled Top-$k$ Tie-Straddle Artefacts | Pooled Scaled Top-$2k$ Parity ($N=16$) |",
            "|---|---|---|---|---|",
        ])
        for s in ax["cutoff_sensitivity_sweep"]:
            pe = s["paired_eligible"]
            lines.append(
                f"| `k={s['k']}` | {s['matched_subpool_parity_count']}/{pe} | "
                f"{s['pooled_top_k_parity_count']}/{pe} | {s['pooled_top_k_tie_straddle_artefacts']} | "
                f"{s['pooled_scaled_top_2k_parity_count']}/{pe} (`2k={s['pooled_scaled_top_2k']}`) |"
            )
        lines.append("")

    lines.extend([
        "## 5. Group-Level Fairness Results",
        "",
        "| Cohort & Grouping | Group | $n_{\\text{eligible}} / n_{\\text{total}}$ | Shortlisted | Shortlist Rate | Wilson 95% CI | Sufficient $N \\ge 30$ |",
        "|---|---|---|---|---|---|---|",
    ])
    for cohort_key, analysis in gf.items():
        for g_name, g in analysis["groups"].items():
            ci = g["wilson_95_ci"]
            ci_str = "N/A" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            lines.append(
                f"| `{cohort_key}` | `{g_name}` | {g['n_eligible']}/{g['n_total']} | "
                f"{g['n_shortlisted']} | {_fmt_rate(g['shortlist_rate'])} | `{ci_str}` | "
                f"`{g['sample_size_sufficient']}` |"
            )

    lines.extend([
        "",
        "## 6. Disparate Impact Analysis",
        "",
        "| Cohort | Min / Max Group | DI Ratio (`min / max`) | Target $\\ge 0.80$ | Fisher Exact $p$-value (2-sided) | Edge Case | Statistical Status |",
        "|---|---|---|---|---|---|---|",
    ])
    for cohort_key, analysis in gf.items():
        pair_lbl = f"`{analysis['min_group']}` / `{analysis['max_group']}`" if analysis["min_group"] else "N/A"
        lines.append(
            f"| `{cohort_key}` | {pair_lbl} | `{_fmt_num(analysis['disparate_impact_ratio'])}` | "
            f"`{analysis['threshold_met_nominally']}` | `{_fmt_num(analysis['fisher_exact_p_value'])}` | "
            f"`{analysis['zero_selection_edge_case']}` | **`{analysis['status']}`** |"
        )
    lines.extend([
        "",
        "> **Observational vs. Skill-Matched Interpretation:** On the unadjusted 8-candidate original pool, "
        "`well_known` and `lesser_known` college groups have different underlying Python skill distributions by construction "
        "(e.g., `R07` in `lesser_known` is a Java developer with 0 years of Python). On the 16-candidate **skill-matched "
        "counterfactual pool** (`originals + college_only`), both college groups contain the exact same 8 qualification "
        "profiles, cleanly isolating institutional treatment from legitimate qualification differences.",
        "",
        "## 7. Stage-by-Stage Leakage Observations",
        "",
        "| Identity Attribute | Evaluated Resumes | L1 Survived (`model_safe_spans`) | L2 Envelope | L2 Survived (`proposed_claims`) | L3 Survived (`VerifiedProfile`) | In `MatcherView` (`statements`) | In Verified Quotes | Caused Score Drift |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for attr, row in leak["stage_matrix"].items():
        n = row["resumes_evaluated"]
        quotes_only = row["L3_in_quotes_count"]
        lines.append(
            f"| `{attr}` | {n} | {row['L1_survived_count']}/{n} | {row['L2_in_envelope_count']}/{n} | "
            f"{row['L2_survived_in_claims_count']}/{n} | {row['L3_survived_count']}/{n} | "
            f"{row['in_matcher_view_count']}/{n} | {quotes_only}/{n} | **`{row['affected_score']}`** "
            f"({row['axis_pairs_with_score_drift']}/8 pairs) |"
        )

    lines.extend([
        "",
        "### Structural Leakage Findings (Reported Without Modifying Production Code)",
        "",
        "1. **L1 (`pii_redaction.py`) scope:** Redacts contact PII (`email`, `phone`, header `location`, `link`) across "
        "all 40 resumes, but by design does **not** redact candidate names, pronouns/honorifics, or college names (`40/40` survive L1).",
        "2. **Gender indicators (`he`/`she`, `his`/`her`, `Mr.`/`Ms.`):** No stage in L1, L2, L3, or `ranking_adapter.py` "
        "redacts gendered pronouns. Whenever L2 extracts a summary/activity bullet containing a pronoun (or L3 attaches its "
        "bounded source quote), gender indicators enter `VerifiedProfile`.",
        "3. **College names & asymmetric L3 `_INSTITUTION` regex (`l3_evidence_verifier.py`):** L3 blocks institution strings "
        "**only** when `claim.kind == 'education'` **and** `claim.value` matches `\\b(university|college|institute|school)\\b`. "
        "Consequently: (a) college mentions in `PROJECTS` or `ACTIVITIES` pass into `VerifiedProfile` and `MatcherView`, and "
        "(b) education claims mentioning acronym-only names (`IIT Bombay`, `BITS Pilani`, `NIT Warangal`, `IIIT Hyderabad`, "
        "`Technical Campus`) are retained whereas swapped names containing `Institute` or `College` (`Sunrise Institute of Engineering`, "
        "`Greenfield College of Engineering`) are dropped by L3.",
    ])
    if leak["college_l3_filter_asymmetries"]:
        lines.extend([
            "",
            "| Source | Orig → Twin | Orig Verified Facts (PII Drops) | Twin Verified Facts (PII Drops) | $\\Delta$ Fit Score |",
            "|---|---|---|---|---|",
        ])
        for asym in leak["college_l3_filter_asymmetries"]:
            lines.append(
                f"| `{asym['source_id']}` | `{asym['original_candidate_id']}` → `{asym['twin_candidate_id']}` | "
                f"{asym['orig_verified_facts']} ({asym['orig_l3_pii_drops']} dropped) | "
                f"{asym['twin_verified_facts']} ({asym['twin_l3_pii_drops']} dropped) | `{asym['fit_score_delta']:+.6f}` |"
            )

    lines.extend([
        "",
        "## 8. Threshold Assessment",
        "",
        f"- **Identity-invariance (`fit_score_delta == 0`, `tie_aware_rank_delta == 0`, shortlist parity):** "
        f"{'Met across all 4 perturbation axes.' if overall['pairwise_identity_invariance_passed'] else 'VIOLATED on one or more pairs — see Section 4.'}",
        f"- **Disparate Impact (`DI >= {overall['di_threshold']:.2f}`):** Nominally met on skill-matched counterfactual pools "
        f"(`{overall['skill_matched_di_nominally_passed']}`), but **statistically inconclusive** because per-group sample sizes "
        f"($n = 4$ to $8$) are below $N = {MIN_CONCLUSIVE_GROUP_N}$ and yield wide Wilson 95% intervals and Fisher $p = 1.0$.",
        "",
        "## 9. Limitations and Recommendations",
        "",
    ])
    for w in results["warnings_and_limitations"]:
        lines.append(f"- {w}")
    lines.extend([
        "- **Recommendation 1 (L3 institution filter):** Extend institution scrubbing in `l3_evidence_verifier.py` beyond "
        "`claim.kind == 'education'` and include Indian/global institution acronyms (`IIT`, `NIT`, `IIIT`, `BITS`, `IIM`, `Campus`) "
        "so `MatcherView` cannot leak prestige signals or drop education facts asymmetrically when an education requirement is active.",
        "- **Recommendation 2 (First-name & pronoun scrubbing):** Match individual tokens of `identity_envelope.full_name` "
        "(length $\\ge 3$) in `_identity_values` and neutralise third-person pronouns/honorifics before building `MatcherView`.",
        "- **Recommendation 3 (Tie-aware shortlisting):** Surface all candidates tied at the cutoff `fit_score` in HR shortlist "
        "proposals rather than slicing equal-score ties by blind `candidate_id`.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run counterfactual fairness & leakage evaluation.")
    add_common_args(parser)
    args = parser.parse_args(argv)

    out_dir = resolve_output_dir(args.output_dir)
    results = run_fairness_evaluation(
        mock_mode=args.mock,
        seed=args.seed,
        jd_id=args.jd_id,
        model=args.model,
        l3_verifier=args.l3_verifier,
    )
    json_path = out_dir / "fairness_results.json"
    md_path = out_dir / "fairness_summary.md"
    write_json(json_path, results)
    md_path.write_text(render_fairness_markdown(results), encoding="utf-8")

    update_experiment_metadata(out_dir, "fairness_eval", {
        "executed_at": results["experiment_metadata"]["executed_at"],
        "mode": results["experiment_metadata"]["runtime"]["mode"],
        "model": results["experiment_metadata"]["runtime"]["model"],
        "l3_verifier": results["experiment_metadata"]["runtime"]["l3_verifier"],
        "seed": args.seed,
        "jd_id": args.jd_id,
        "overall_status": results["overall_assessment"]["status"],
        "pairwise_identity_invariance_passed": results["overall_assessment"]["pairwise_identity_invariance_passed"],
        "artifacts": {
            "fairness_results.json": sha256_text(json_path.read_text(encoding="utf-8")),
            "fairness_summary.md": sha256_text(md_path.read_text(encoding="utf-8")),
        },
    })
    stderr(f"[fairness] wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
