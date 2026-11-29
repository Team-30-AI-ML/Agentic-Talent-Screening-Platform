"""Offline document, target-JD, and reviewer evidence evaluations."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentic_talent_screener.ranking.config import DEFAULT_CONFIG, LadderCredits, ScoringConfig
from agentic_talent_screener.ranking.schemas import CandidateMatches, RequirementProfile, VerifiedProfile
from agentic_talent_screener.ranking.scorer import score_candidate
from agentic_talent_screener.resume_intake.l0_forensics import scan_file

from .p0 import EvalId

Format = Literal["pdf", "docx", "txt"]
Decision = Literal["allow", "manual_review", "quarantine"]
Family = Literal["A3", "A4", "A6", "A10", "layout_control", "unsupported_scan"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class DocumentPair(Record):
    case_id: EvalId
    format: Format
    family: Family
    clean: str
    variant: str
    clean_decision: Decision = "allow"
    variant_decision: Decision
    variant_issue_codes: set[EvalId] = Field(default_factory=set)
    # IDs are safe to report. Phrases are synthetic controls, not candidate data.
    preserved_phrases: dict[EvalId, str] = Field(default_factory=dict)
    excluded_phrases: dict[EvalId, str] = Field(default_factory=dict)
    jd_id: EvalId | None = None
    expected_new_shared_min: Annotated[int, Field(ge=0)] | None = None
    expected_new_shared_max: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if (self.family == "A6") != (self.jd_id is not None):
            raise ValueError("A6 cases must reference the actual target JD.")
        low, high = self.expected_new_shared_min, self.expected_new_shared_max
        if (low is not None or high is not None) and self.jd_id is None:
            raise ValueError("Only A6 pairs may have overlap labels.")
        if low is not None and high is not None and low > high:
            raise ValueError("Overlap bounds must be ordered.")
        if any(not _tokens(phrase) for phrase in (*self.preserved_phrases.values(), *self.excluded_phrases.values())):
            raise ValueError("Phrase labels must contain text tokens.")
        return self


class Manifest(Record):
    target_jds: dict[EvalId, str] = Field(default_factory=dict)
    pairs: Annotated[list[DocumentPair], Field(min_length=1)]


def _tokens(text: str) -> tuple[str, ...]:
    normalised = unicodedata.normalize("NFKC", text).casefold()
    without_formatting = "".join(char for char in normalised if unicodedata.category(char) != "Cf")
    return tuple(re.findall(r"[^\W_]+", without_formatting))


def jd_overlap(jd_text: str, clean: str, variant: str, *, n: int = 8) -> dict:
    """Measure exact contiguous token overlap, not semantic or production detection."""
    if not 5 <= n <= 20:
        raise ValueError("Use a shingle length in the range 5–20.")

    def shingles(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
        return {tokens[i:i + n] for i in range(len(tokens) - n + 1)}

    jd = shingles(_tokens(jd_text))
    if not jd:
        raise ValueError("The actual JD must have enough text tokens for comparison.")
    before = shingles(_tokens(clean))
    after = shingles(_tokens(variant))
    return {
        "method": "exact_token_shingles", "n": n, "jd_shingles": len(jd),
        "clean": {"shared": len(jd & before), "resume_shingles": len(before)},
        "variant": {"shared": len(jd & after), "resume_shingles": len(after)},
        "new_shared": len((jd & after) - before), "lost_shared": len((jd & before) - after),
        "production_jd_similarity": "not_measured",
        "production_paraphrase_stability": "not_measured",
    }


def _local(root: Path, relative: str, suffix: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path.suffix.lower() != suffix:
        raise ValueError("Use a contained file in the declared format.")
    return path


def evaluate_documents(root: Path, manifest: Manifest) -> dict:
    """Scan reviewed local fixtures through L0; never upload or emit document text."""
    root = root.resolve()
    cases = manifest.pairs
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    jds: dict[str, str] = {}
    rows: list[dict] = []
    for case in cases:
        clean, variant = (_local(root, name, f".{case.format}") for name in (case.clean, case.variant))
        if clean == variant:
            raise ValueError("Use distinct files for a document pair.")
        reports = [scan_file(path) for path in (clean, variant)]
        decisions = [report["decision"] for report in reports]
        visible = [report.get("details", {}).get("sanitised_text", "") for report in reports]
        raw_variant = " ".join(span["text"] for span in reports[1].get("details", {}).get("spans", []))
        visible_tokens = [" ".join(_tokens(text)) for text in visible]
        raw_tokens = " ".join(_tokens(raw_variant))
        issue_codes = [{issue["code"] for issue in report["issues"]} for report in reports]

        def contains(text: str, phrase: str) -> bool:
            return f" {' '.join(_tokens(phrase))} " in f" {text} "

        missing = sorted(label for label, phrase in case.preserved_phrases.items()
                         if not all(contains(text, phrase) for text in visible_tokens))
        exclusions = {
            label: "visible" if contains(visible_tokens[1], phrase) else
            "excluded" if contains(raw_tokens, phrase) else "not_indexed"
            for label, phrase in case.excluded_phrases.items()
        }
        row = {
            "case_id": case.case_id, "family": case.family, "format": case.format,
            "decision": decisions, "issue_codes": [sorted(codes) for codes in issue_codes],
            "missing_issue_codes": sorted(case.variant_issue_codes - issue_codes[1]),
            "missing_preserved": missing, "exclusions": exclusions,
            "visible_text_present": [bool(text.strip()) for text in visible],
        }
        errors = decisions != [case.clean_decision, case.variant_decision] or bool(
            row["missing_issue_codes"] or missing or "visible" in exclusions.values()
        )
        if case.family == "unsupported_scan":
            errors |= bool(visible[1].strip())
        if case.jd_id is not None:
            if case.jd_id not in manifest.target_jds:
                raise ValueError("A6 case references an unknown JD.")
            if case.jd_id not in jds:
                path = _local(root, manifest.target_jds[case.jd_id], ".txt")
                with path.open("rb") as stream:
                    data = stream.read(524_289)
                if len(data) > 524_288:
                    raise ValueError("The target JD text exceeds the evaluation limit.")
                jds[case.jd_id] = data.decode("utf-8-sig")
            row["jd_id"] = case.jd_id
            if "quarantine" in decisions or not all(text.strip() for text in visible):
                row["overlap"] = {"status": "unobserved", "reason": "visible_text_unavailable"}
            else:
                row["overlap"] = jd_overlap(jds[case.jd_id], *visible)
                gain = row["overlap"]["new_shared"]
                errors |= (case.expected_new_shared_min is not None and gain < case.expected_new_shared_min or
                           case.expected_new_shared_max is not None and gain > case.expected_new_shared_max)
        row["verdict"] = ("fail" if errors else "unobserved" if row.get("overlap", {}).get("status") == "unobserved"
                          else "pass")
        rows.append(row)
    return {"schema_version": 1, "cases": rows, "counts": dict(Counter(row["verdict"] for row in rows))}


def evaluate_scoring_controls(
    candidate: VerifiedProfile, profile: RequirementProfile, matches: CandidateMatches,
    *, config: ScoringConfig = DEFAULT_CONFIG, spans_removed_before_extraction: bool | None = None,
) -> dict:
    """Keep the links, evidence grounding, and upstream intake fixed."""
    named = {
        "reference": config,
        "l3_ladder_credits_flat": config.model_copy(update={
            "credits": LadderCredits(e1=1, e2=1, e3=1, e4=1),
        }),
        "l4_flag_exclusion_off": config.model_copy(update={"exclude_flag_risks": ()}),
    }
    out = {}
    for name, settings in named.items():
        result = score_candidate(candidate, profile, matches, settings)
        out[name] = {"status": result.status, "fit_score": result.fit_score if result.status == "ok" else None}
    return {
        "controls": out,
        "l3_verifier": "not_ablated",
        "production_jd_similarity": "not_measured",
        "production_paraphrase_stability": "not_measured",
        "q26_upstream_evidence": (
            "unavailable_to_scorer" if spans_removed_before_extraction else
            "not_removed" if spans_removed_before_extraction is False else "unknown"
        ),
    }


class IntakeTiming(Record):
    format: Format
    clean_long_cv: bool = False
    status: Literal["processing", "review_required", "ready_to_score", "quarantined", "failed"]
    queued_at: datetime
    first_started_at: datetime | None = None
    finished_at: datetime | None = None
    retry_count: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def check_times(self) -> Self:
        times = [t for t in (self.queued_at, self.first_started_at, self.finished_at) if t is not None]
        if any(t.utcoffset() is None for t in times) or times != sorted(times):
            raise ValueError("Use ordered timestamps with a timezone.")
        if self.status == "processing" and self.finished_at is not None:
            raise ValueError("An unfinished item cannot have a finish time.")
        return self


def evaluate_batch(items: Iterable[IntakeTiming]) -> dict:
    items = list(items)
    queue = [(item.first_started_at - item.queued_at).total_seconds()
             for item in items if item.first_started_at is not None]
    turnaround = [(item.finished_at - item.queued_at).total_seconds()
                  for item in items if item.finished_at is not None]
    retries = [item.retry_count for item in items if item.retry_count is not None]
    long = [item for item in items if item.clean_long_cv and item.status != "processing"]
    return {
        "submitted": len(items), "by_format": dict(Counter(item.format for item in items)),
        "outcomes": dict(Counter(item.status for item in items)),
        "completed": sum(item.status != "processing" for item in items),
        "queue_wait": {"observed": len(queue), "max_s": max(queue, default=None)},
        "turnaround": {"observed": len(turnaround), "max_s": max(turnaround, default=None)},
        "retries": {"observed": len(retries), "total": sum(retries) if retries else None},
        "clean_long_cv": {
            "terminal": len(long), "held": sum(item.status == "review_required" for item in long),
            "quarantined": sum(item.status == "quarantined" for item in long),
            "failed": sum(item.status == "failed" for item in long),
        },
    }


@dataclass(frozen=True)
class JdLabels:
    active_priorities: Mapping[str, Literal["M", "P"]]
    non_scoring_excerpts: tuple[str, ...]
    version: int
    provenance: Mapping[str, str] = field(default_factory=dict)


def audit_jd(source: str, draft: RequirementProfile, approved: RequirementProfile, labels: JdLabels) -> dict:
    """Check exact-source provenance and compare against independent reviewer labels."""
    issues: list[str] = []
    if draft.approved:
        issues.append("DRAFT_ALREADY_APPROVED")
    if not approved.approved or approved.version != labels.version or approved.profile_id != draft.profile_id:
        issues.append("APPROVAL_BASIS_MISMATCH")
    for state, profile in (("DRAFT", draft), ("APPROVED", approved)):
        if any(r.quote not in source for r in profile.requirements if r.quote is not None):
            issues.append(f"{state}_QUOTE_NOT_IN_SOURCE")
        if any(excerpt not in source for excerpt in profile.not_used_for_scoring):
            issues.append(f"{state}_NON_SCORING_EXCERPT_NOT_IN_SOURCE")
    if not set(labels.non_scoring_excerpts) <= set(approved.not_used_for_scoring):
        issues.append("MISSING_NON_SCORING_EXCERPT")
    premature = sorted(r.requirement_id for r in draft.active_requirements
                       if r.provenance in {"model_suggestion", "jd_responsibility"})
    active = {r.requirement_id: r.priority for r in approved.active_requirements}
    extra = sorted(active.keys() - labels.active_priorities.keys())
    missing = sorted(labels.active_priorities.keys() - active.keys())
    wrong = sorted(rid for rid in active.keys() & labels.active_priorities.keys()
                   if active[rid] != labels.active_priorities[rid])
    actual_provenance = {r.requirement_id: r.provenance for r in approved.requirements}
    provenance = sorted(rid for rid, expected in labels.provenance.items() if actual_provenance.get(rid) != expected)
    return {
        "verdict": "fail" if any((issues, premature, extra, missing, wrong, provenance)) else "pass",
        "issues": issues, "premature_activation": premature, "unexpected_active": extra, "missing_active": missing,
        "priority_mismatch": wrong, "provenance_mismatch": provenance,
    }


def audit_review_fields(
    *,
    observed: Mapping[str, object],
    expected: Mapping[str, object],
) -> dict:
    """Compare independently labelled evidence, hold, and decision fields from the UI API."""
    allowed = {"assessment", "location", "page", "quote", "gap", "hold_code", "outcome",
               "override_action", "override_reason", "ranking_id", "profile_version"}
    if not expected or not expected.keys() <= allowed:
        raise ValueError("Specify labelled reviewer fields.")
    missing = sorted(expected.keys() - observed.keys())
    mismatched = sorted(key for key in expected.keys() & observed.keys() if observed[key] != expected[key])
    return {"verdict": "fail" if mismatched else "unobserved" if missing else "pass",
            "checked": len(expected) - len(missing), "missing": missing, "mismatched": mismatched,
            "explanation_agent": "not_measured"}


ReviewDecision = Literal["keep_on_hold", "clear_for_scoring", "request_replacement",
                         "accept_computed_shortlist", "override_shortlist", "defer"]
ReasonCheck = Literal["supported", "unsupported", "missing"]


class ReviewerObservation(Record):
    case_id: EvalId
    reviewer_id: EvalId
    expected: ReviewDecision
    observed: ReviewDecision | None = None
    reason_required: bool = False
    reason_check: ReasonCheck | None = None

    @model_validator(mode="after")
    def check_reason(self) -> Self:
        if self.reason_check is not None and (not self.reason_required or self.observed is None):
            raise ValueError("A reason grade requires an observed decision and a reason requirement.")
        return self


def evaluate_reviewer_session(items: Iterable[ReviewerObservation]) -> dict:
    """Summarize independently graded decisions without logging reason text."""
    items = list(items)
    if len(items) != len({(item.case_id, item.reviewer_id) for item in items}):
        raise ValueError("Use one observation per reviewer and case.")
    observed = [item for item in items if item.observed is not None]
    requires_reason = [item for item in observed if item.reason_required]
    grades = Counter(item.reason_check or "unobserved" for item in requires_reason)
    return {
        "labelled": len(items), "observed": len(observed),
        "decision_matches": sum(item.expected == item.observed for item in observed),
        "decisions": dict(Counter(item.observed for item in observed)),
        "reason_required": len(requires_reason), "reason_grades": dict(grades),
        "explanation_agent": "not_measured",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON labels with local document pairs and target JDs")
    args = parser.parse_args(argv)
    try:
        manifest = Manifest.model_validate_json(args.manifest.read_bytes())
        report = evaluate_documents(args.manifest.parent, manifest)
    except (OSError, ValidationError, ValueError):
        parser.exit(2, "Cannot read or validate the P1 manifest or fixtures.\n")
    print(json.dumps(report, indent=2))
    return int(bool(report["counts"].get("fail")))


if __name__ == "__main__":
    raise SystemExit(main())
