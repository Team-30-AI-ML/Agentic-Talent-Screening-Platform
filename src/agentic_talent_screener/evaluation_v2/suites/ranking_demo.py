"""Worked example: run three offline systems on a single labelled synthetic pool."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from ...ranking.eval_harness import cosine_scores, keyword_ats_scores, ndcg_at_k
from ...ranking.sample_data import sample_matcher, sample_pool, sample_requirement_profile
from ...ranking.scorer import score_pool
from ..contracts import (
    Case,
    CaseFailure,
    Identifier,
    Label,
    Metric,
    Observation,
    Record,
    RunContext,
    Suite,
    Target,
    Variant,
)
from ..judge import Judge


class PoolInput(Record):
    fixture: Literal["data_engineer_v1"]


class PoolLabels(Record):
    relevance: dict[Identifier, Annotated[FiniteFloat, Field(ge=0, le=5)]]

    @model_validator(mode="after")
    def check_pool(self) -> PoolLabels:
        if self.relevance.keys() != {candidate.candidate_id for candidate in sample_pool()}:
            raise ValueError("the demo needs one relevance grade per candidate")
        if not any(self.relevance.values()):
            raise ValueError("the demo needs at least one relevant candidate")
        return self


class PoolOutput(Record):
    ranking: tuple[Identifier, ...]


class RankingDemo(Suite[PoolInput, PoolLabels, PoolOutput]):
    id = "matching-ranking"
    version = "demo-v1"
    metric_version = "ndcg-v1"
    is_example = True
    variants = (
        Variant(id="keyword", description="Keyword requirements matched against fixture text."),
        Variant(id="tfidf", description="TF-IDF cosine similarity against the approved profile."),
        Variant(id="scorer", description="Production scorer with hand-written matcher links."),
    )
    targets = (
        Target(
            id="demo-keyword-lift",
            metric="ndcg_at_5",
            variant="scorer",
            baseline="keyword",
            comparison="relative_change",
            direction="at_least",
            threshold=0.15,
            min_n=2,  # Demonstrate why a single pool does not establish lift.
            min_coverage=1.0,
        ),
    )

    case_model = PoolInput
    label_model = PoolLabels

    def execute(self, case: Case[PoolInput], variant: Variant, context: RunContext) -> PoolOutput:
        pool, profile = sample_pool(), sample_requirement_profile()
        if variant.id == "scorer":
            result = score_pool(pool, profile, sample_matcher())
            if result.n_errors:
                raise CaseFailure("product_error", "scoring_failed")
            return PoolOutput(ranking=tuple(row.candidate_id for row in result.results))
        score = keyword_ats_scores if variant.id == "keyword" else cosine_scores
        scores = score(pool, profile)
        return PoolOutput(ranking=tuple(sorted(scores, key=lambda id_: (-scores[id_], id_))))

    def measure(
        self,
        observations: Sequence[Observation[PoolOutput]],
        labels: Mapping[str, Label[PoolLabels]],
        judge: Judge | None,
    ) -> Sequence[Metric]:
        metrics = []
        for variant in self.variants:
            rows = [obs for obs in observations if obs.result.variant == variant.id]
            if not rows:
                continue
            values = [
                ndcg_at_k(obs.output.ranking, labels[obs.result.case_id].label.relevance)
                for obs in rows
                if obs.output is not None
            ]
            metrics.append(Metric(
                id="ndcg_at_5",
                variant=variant.id,
                value=mean(values) if values else None,
                unit="fraction",
                n=len(values),
                total=len(rows),
            ))
        return metrics
