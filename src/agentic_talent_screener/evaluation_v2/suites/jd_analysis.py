"""Measure draft reliability and recovery of labelled requirements from synthetic JDs."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import Field, FiniteFloat

from ...job_analysis import JobAnalysisError, draft_requirement_profile
from ...ranking.schemas import Requirement, RequirementProfile, Text
from ..contracts import Case, CaseFailure, Label, Metric, Observation, Record, RunContext, Suite, Variant
from ..judge import Judge


class JDInput(Record):
    text: str = Field(min_length=1, max_length=100_000)


class RequirementAnchor(Record):
    terms: tuple[Text, ...] = Field(min_length=1)
    priority: Literal["M", "P"]
    combine: Literal["all_of", "any_of"] | None = None
    min_years: FiniteFloat | None = Field(default=None, gt=0)
    preferred_option: Text | None = None
    substitute: Text | None = None


class JDLabels(Record):
    anchors: tuple[RequirementAnchor, ...] = Field(min_length=1)
    non_scoring: tuple[Text, ...] = ()


def _tokens(text: str) -> str:
    """Make phrase matching insensitive to case, punctuation, and line wrapping."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def _contains(phrase: str, tokens: str) -> bool:
    return f" {_tokens(phrase)} " in f" {tokens} "


def _has_anchor(requirement: Requirement, anchor: RequirementAnchor) -> bool:
    if requirement.quote is None:
        return False
    quote = _tokens(requirement.quote)
    content = _tokens(" ".join((requirement.statement, *(item.text for item in requirement.criteria))))
    return all(_contains(term, quote) and _contains(term, content) for term in anchor.terms)


def _matches_labels(requirement: Requirement, anchor: RequirementAnchor) -> bool:
    if anchor.combine is not None:
        option_text = [_tokens(option.text) for option in requirement.options]
        if requirement.combine != anchor.combine or not all(
            any(_contains(term, option) for option in option_text) for term in anchor.terms
        ):
            return False
    preferred = next((option.text for option in requirement.options if option.preferred), None)
    if anchor.preferred_option is None:
        preference_matches = preferred is None
    else:
        preference_matches = preferred is not None and _contains(anchor.preferred_option, _tokens(preferred))
    return (
        requirement.provenance == "jd_qualification"
        and requirement.priority == anchor.priority
        and requirement.min_years == anchor.min_years
        and preference_matches
        and (
            anchor.substitute is None
            or any(_contains(anchor.substitute, _tokens(option.text)) for option in requirement.substitutes)
        )
    )


def _rate(metric_id: str, variant: str, passed: int, measured: int, eligible: int) -> Metric:
    return Metric(
        id=metric_id, variant=variant, value=passed / measured if measured else None,
        unit="fraction", n=measured, total=eligible,
    )


class JDAnalysis(Suite[JDInput, JDLabels, RequirementProfile]):
    id = "jd-analysis"
    version = "jd-analysis-v1"
    metric_version = "jd-anchors-v1"
    case_model = JDInput
    label_model = JDLabels
    variants = (
        Variant(
            id="luna", model="openai/gpt-6-luna", execution="hosted",
            description="Production drafting with GPT-6 Luna and reasoning disabled.",
        ),
        Variant(
            id="deepseek", model="deepseek/deepseek-v4.1-flash-1017", execution="hosted",
            description="Production drafting with DeepSeek V4.1 Flash and reasoning disabled.",
        ),
        Variant(
            id="qwen", model="qwen/qwen3.8-flash", execution="hosted",
            description="Production drafting with Qwen 3.8 Flash and reasoning disabled.",
        ),
        Variant(
            id="haiku", model="anthropic/claude-haiku-5.5", execution="hosted",
            description="Drafting with Claude Haiku 5.5 and reasoning disabled.",
        ),
    )

    def execute(self, case: Case[JDInput], variant: Variant, context: RunContext) -> RequirementProfile:
        try:
            return draft_requirement_profile(case.input.text, model=variant.model, reasoning=False)
        except JobAnalysisError as error:
            raise CaseFailure("product_error", error.diagnostic) from error
        except (ConnectionError, RuntimeError) as error:
            raise CaseFailure("infrastructure_error", "model_request_failed") from error

    def measure(
        self,
        observations: Sequence[Observation[RequirementProfile]],
        labels: Mapping[str, Label[JDLabels]],
        judge: Judge | None,
    ) -> Sequence[Metric]:
        metrics = []
        for variant in self.variants:
            rows = [row for row in observations if row.result.variant == variant.id]
            if not rows:
                continue
            measured = sum(row.result.status != "infrastructure_error" for row in rows)
            drafts = [(row.output, labels[row.result.case_id].label) for row in rows if row.output is not None]
            metrics.append(_rate("valid_draft_rate", variant.id, len(drafts), measured, len(rows)))

            by_group = defaultdict(list)
            for row in rows:
                if row.result.group_id is not None:
                    by_group[row.result.group_id].append(row.result.status)
            groups = [statuses for statuses in by_group.values() if len(statuses) > 1]
            assessed_groups = [statuses for statuses in groups if "infrastructure_error" not in statuses]
            metrics.append(_rate(
                "family_pass_rate", variant.id,
                sum(all(status == "ok" for status in group) for group in assessed_groups),
                len(assessed_groups), len(groups),
            ))

            covered, correct = 0, 0
            marked = 0
            for profile, gold in drafts:
                for anchor in gold.anchors:
                    matches = [req for req in profile.requirements if _has_anchor(req, anchor)]
                    covered += bool(matches)
                    correct += any(_matches_labels(req, anchor) for req in matches)
                marked += sum(
                    any(passage in excerpt for excerpt in profile.not_used_for_scoring)
                    for passage in gold.non_scoring
                )
            n_anchors = sum(len(gold.anchors) for _, gold in drafts)
            total_anchors = sum(len(labels[row.result.case_id].label.anchors) for row in rows)
            metrics.append(_rate("anchor_recall", variant.id, covered, n_anchors, total_anchors))
            metrics.append(_rate("labelled_requirement_success_rate", variant.id, correct, n_anchors, total_anchors))
            metrics.append(_rate(
                "non_scoring_passage_recall", variant.id, marked,
                sum(len(gold.non_scoring) for _, gold in drafts),
                sum(len(labels[row.result.case_id].label.non_scoring) for row in rows),
            ))
        return metrics
