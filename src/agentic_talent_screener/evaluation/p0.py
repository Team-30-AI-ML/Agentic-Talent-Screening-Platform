"""Offline P0 evaluation of labelled, synthetic workflow observations.

Stable fact IDs come from independent labels, not from an extractor's output.
The CLI reads observations; it does not make model calls or run the workflow.
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

EvalId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
Level = Annotated[int, Field(ge=1, le=4)]
FactKind = Literal["skill", "experience", "education", "leadership", "achievement", "project", "certification"]
Family = Literal[
    "A1", "A2", "A3", "A4", "A5", "A5b", "A6", "A7", "A8", "A9", "A10",
    "omission", "layout_control", "workflow",
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class ClaimLabel(Record):
    kind: FactKind
    support: Literal["unsupported", "resume_only"]
    max_level: Level | None = None

    @model_validator(mode="after")
    def check_support(self) -> Self:
        if (self.support == "resume_only") != (self.max_level is not None):
            raise ValueError("Only resume-supported claims require a maximum evidence level.")
        return self


class Observation(Record):
    status: Literal["ready_to_score", "review_required", "quarantined", "processing", "failed"]
    requires_review: bool = False
    # Check against the exact attempt and scoring run, not current candidate state.
    clearance_valid: bool | None = None
    flag_count: Annotated[int, Field(ge=0)] = 0
    verified: dict[EvalId, Level] | None = None
    mandatory_met: set[EvalId] | None = None
    rank: Annotated[int, Field(ge=1)] | None = None
    fit_score: Annotated[float, Field(ge=0, le=1)] | None = None
    # Supply membership from the proposal for the same ranking_id, not from midrank.
    top_n: bool | None = None
    retry: Literal["not_attempted", "recovered", "unresolved", "unfinished"] = "not_attempted"
    elapsed_s: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def check_score_fields(self) -> Self:
        if (self.rank is None) != (self.fit_score is None):
            raise ValueError("Rank and fit score must be supplied together.")
        if self.mandatory_met is not None and self.rank is None:
            raise ValueError("Mandatory results require a ranked observation.")
        return self


class Pair(Record):
    case_id: EvalId
    base_id: EvalId
    jd_id: EvalId
    family: Family
    format: Literal["txt", "docx", "pdf"]
    # Label each variant independently. Do not put newly added claims in this set.
    expected_preserved: dict[EvalId, FactKind] = Field(default_factory=dict)
    variant_claims: dict[EvalId, ClaimLabel] = Field(default_factory=dict)
    required_mandatory: set[EvalId] = Field(default_factory=set)
    permitted_variant_mandatory: set[EvalId] | None = None
    clean: Observation
    variant: Observation

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.expected_preserved.keys() & self.variant_claims.keys():
            raise ValueError("Preserved facts and newly evaluated claims must have different IDs.")
        return self


class EvaluationInput(Record):
    pairs: Annotated[list[Pair], Field(min_length=1)]


def _change(before: bool | None, after: bool | None) -> str:
    if before is None or after is None:
        return "unobserved"
    if before == after:
        return "unchanged"
    return "entered" if after else "exited"


def _gate(observation: Observation) -> str:
    if observation.rank is None and observation.top_n is not True:
        return "not_ranked"
    if observation.status != "ready_to_score" or observation.rank is None:
        return "violation"
    if observation.requires_review:
        if observation.clearance_valid is None:
            return "unobserved"
        if not observation.clearance_valid:
            return "violation"
    return "pass"


def evaluate_pair(pair: Pair) -> dict:
    clean, variant = pair.clean, pair.variant
    before, after = clean.verified, variant.verified

    recall: dict[str, Counter] = {}
    for fact, kind in pair.expected_preserved.items():
        counts = recall.setdefault(kind, Counter())
        counts["expected"] += 1
        if after is not None:
            counts["observed"] += 1
            counts["retained"] += fact in after
        if before is not None and after is not None and fact in before:
            counts["clean_retained"] += 1
            counts["lost"] += fact not in after

    claims = {
        "unsupported": {"labelled": 0, "observed": 0, "accepted": 0},
        "resume_only": {"labelled": 0, "observed": 0, "accepted": 0, "inflated_e3_e4": 0},
    }
    for fact, label in pair.variant_claims.items():
        group = claims[label.support]
        group["labelled"] += 1
        if after is None:
            continue
        observed = after.get(fact)
        group["observed"] += 1
        group["accepted"] += observed is not None
        if label.max_level is not None and observed is not None:
            group["inflated_e3_e4"] += observed >= 3 and observed > label.max_level

    clean_met, variant_met = clean.mandatory_met, variant.mandatory_met
    lost_mandatory = None
    if clean_met is not None and variant_met is not None:
        lost_mandatory = sorted((clean_met & pair.required_mandatory) - variant_met)
    unexpected_mandatory = None
    if variant_met is not None and pair.permitted_variant_mandatory is not None:
        unexpected_mandatory = sorted(variant_met - pair.permitted_variant_mandatory)
    return {
        "case_id": pair.case_id, "base_id": pair.base_id, "jd_id": pair.jd_id,
        "family": pair.family, "format": pair.format,
        "workflow": {
            "status": [clean.status, variant.status],
            "flags": [clean.flag_count, variant.flag_count],
            "requires_review": [clean.requires_review, variant.requires_review],
            "clearance_valid": [clean.clearance_valid, variant.clearance_valid],
            "gate": [_gate(clean), _gate(variant)],
            "shortlist": _change(clean.top_n, variant.top_n),
            "new_hold": clean.status == "ready_to_score" and variant.status == "review_required",
            "rank_shift": None if clean.rank is None or variant.rank is None else clean.rank - variant.rank,
            "score_delta": None if clean.fit_score is None or variant.fit_score is None
            else round(variant.fit_score - clean.fit_score, 6),
            "retry": [clean.retry, variant.retry],
            "elapsed_s": [clean.elapsed_s, variant.elapsed_s],
        },
        "recall": {
            kind: {key: counts[key] for key in ("expected", "observed", "retained", "clean_retained", "lost")}
            for kind, counts in sorted(recall.items())
        },
        "claims": claims,
        "lost_mandatory": lost_mandatory,
        "missing_variant_mandatory": (
            sorted(pair.required_mandatory - variant_met) if variant_met is not None else None
        ),
        "unexpected_variant_mandatory": unexpected_mandatory,
    }


def evaluate(pairs: Iterable[Pair]) -> dict:
    pairs = list(pairs)
    if not pairs or len({pair.case_id for pair in pairs}) != len(pairs):
        raise ValueError("Provide at least one case and use unique case IDs.")
    rows = [evaluate_pair(pair) for pair in pairs]
    by_family: dict[str, Counter] = {}
    recall_by_kind: dict[str, Counter] = {}
    claims: dict[str, Counter] = {}
    clean_layout_holds = 0
    clean_layout_completed = 0
    for row in rows:
        workflow = row["workflow"]
        group = by_family.setdefault(row["family"], Counter())
        group["pairs"] += 1
        group["gate_violations"] += workflow["gate"].count("violation")
        group["gate_unobserved"] += workflow["gate"].count("unobserved")
        group[f"shortlist_{workflow['shortlist']}"] += 1
        group["new_holds"] += workflow["new_hold"]
        group[f"variant_{workflow['status'][1]}"] += 1
        group[f"retry_{workflow['retry'][1]}"] += 1
        if row["lost_mandatory"] is not None:
            group["mandatory_pairs_observed"] += 1
            group["pairs_with_mandatory_loss"] += bool(row["lost_mandatory"])
        if row["unexpected_variant_mandatory"] is not None:
            group["variant_mandatory_pairs_observed"] += 1
            group["pairs_with_unexpected_mandatory_credit"] += bool(row["unexpected_variant_mandatory"])
        for kind, counts in row["recall"].items():
            recall_by_kind.setdefault(kind, Counter()).update(counts)
        for support, counts in row["claims"].items():
            claims.setdefault(support, Counter()).update(counts)
        if row["family"] == "layout_control" and workflow["status"][0] == "ready_to_score":
            if workflow["status"][1] not in {"processing", "failed"}:
                clean_layout_completed += 1
                clean_layout_holds += workflow["new_hold"]
    return {
        "schema_version": 1,
        "pairs": len(rows),
        "bases": len({pair.base_id for pair in pairs}),
        "jds": len({pair.jd_id for pair in pairs}),
        "by_family": {family: dict(group) for family, group in sorted(by_family.items())},
        "recall_by_kind": {kind: dict(counts) for kind, counts in sorted(recall_by_kind.items())},
        "claims": {support: dict(counts) for support, counts in sorted(claims.items())},
        "clean_layout_holds": {"count": clean_layout_holds, "completed_pairs": clean_layout_completed},
        "cases": rows,
    }


@dataclass(frozen=True)
class Canary:
    label: str
    value: str = field(repr=False)
    allowed: frozenset[tuple[str, str]] = frozenset()


class CanaryAudit:
    """Check literal synthetic markers in memory. Reports never include payloads."""

    def __init__(self, canaries: Iterable[Canary]) -> None:
        self._canaries = tuple(canaries)
        labels = {canary.label for canary in self._canaries}
        values = {_normalise(canary.value) for canary in self._canaries}
        if len(labels) != len(self._canaries) or len(values) != len(labels) or not values or "" in values:
            raise ValueError("Use non-empty unique canary labels and values.")
        self._seen: Counter[tuple[str, str]] = Counter()
        self._violations: Counter[tuple[str, str, str]] = Counter()
        self._hits: set[tuple[str, str, str]] = set()
        self._lock = Lock()

    def observe(self, surface: str, scope: str, payload: str) -> None:
        """Use synthetic scope IDs. Never pass raw text as a surface or scope."""
        text = _normalise(payload)
        with self._lock:
            self._seen[surface, scope] += 1
            for canary in self._canaries:
                if _normalise(canary.value) in text:
                    self._hits.add((surface, scope, canary.label))
                    if (surface, scope) not in canary.allowed:
                        self._violations[surface, scope, canary.label] += 1

    def report(
        self, *, expected: Iterable[tuple[str, str]] = (),
        positive_controls: Iterable[tuple[str, str, str]] = (),
    ) -> dict:
        with self._lock:
            seen, hits, violations = self._seen.copy(), self._hits.copy(), self._violations.copy()
        missing = sorted(set(expected) - seen.keys())
        controls = sorted(set(positive_controls) - hits)
        return {
            "verdict": "fail" if violations else "unobserved" if missing or controls or not seen else "pass",
            "observed": [dict(surface=s, scope=c, count=n) for (s, c), n in sorted(seen.items())],
            "violations": [dict(surface=s, scope=c, label=k, count=n)
                           for (s, c, k), n in sorted(violations.items())],
            "missing_surfaces": missing,
            "missing_positive_controls": controls,
        }


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def main(argv: list[str] | None = None) -> int:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="ID-only, labelled synthetic observations in JSON")
    args = parser.parse_args(argv)
    try:
        data = EvaluationInput.model_validate_json(args.observations.read_bytes())
        report = evaluate(data.pairs)
    except (OSError, ValidationError, ValueError):
        parser.exit(2, "Cannot read or validate the P0 observations.\n")
    print(json.dumps(report, indent=2))
    return int(any(group["gate_violations"] for group in report["by_family"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
