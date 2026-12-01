"""Execute identical cases across variants, then measure against held-out labels."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from time import perf_counter
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, FiniteFloat, ValidationError

from .contracts import (
    CaseFailure,
    CaseResult,
    Identifier,
    LabelOrigin,
    Metric,
    Observation,
    Record,
    RunContext,
    Split,
    Suite,
    Target,
    Variant,
)
from .datasets import Dataset, Sha256
from .judge import ChatClient, Judge, JudgeConfig, JudgeError, JudgeSummary


class RunError(ValueError):
    pass


class TargetResult(Record):
    target: Target
    status: Literal["met", "not_met", "inconclusive"]
    actual: FiniteFloat | None = None
    reason: Identifier | None = None


class RunReport(Record):
    schema_version: Literal[1] = 1
    suite: Identifier
    suite_version: Identifier
    metric_version: Identifier
    is_example: bool
    revision: str | None
    dataset: Identifier
    dataset_version: Identifier
    dataset_sha256: Sha256
    annotation_version: Identifier | None
    split: Split
    label_origins: dict[LabelOrigin, int]
    seed: int
    status: Literal["complete", "partial"]
    measurement_error: Identifier | None
    variants: tuple[Variant, ...]
    cases: tuple[CaseResult, ...]
    metrics: tuple[Metric, ...]
    targets: tuple[TargetResult, ...]
    judge: JudgeSummary | None


def _check_target(
    target: Target, metrics: Mapping[tuple[str, str | None], Metric], blocked: str | None
) -> TargetResult:
    if blocked is not None:
        return TargetResult(target=target, status="inconclusive", reason=blocked)
    keys = [(target.metric, target.variant)]
    if target.baseline is not None:
        keys.append((target.metric, target.baseline))

    measured: list[tuple[Metric, float]] = []
    for key in keys:
        metric = metrics.get(key)
        if metric is None or metric.value is None:
            return TargetResult(target=target, status="inconclusive", reason="missing_value")
        if metric.n < target.min_n:
            return TargetResult(target=target, status="inconclusive", reason="insufficient_sample")
        if target.min_coverage is not None and (
            not metric.total or metric.n / metric.total < target.min_coverage
        ):
            return TargetResult(target=target, status="inconclusive", reason="insufficient_coverage")
        measured.append((metric, metric.value))

    primary, actual = measured[0]
    if len(measured) == 2:
        baseline, baseline_value = measured[1]
        if baseline.unit != primary.unit:
            return TargetResult(target=target, status="inconclusive", reason="incompatible_units")
        actual -= baseline_value
        if target.comparison == "relative_change":
            if baseline_value <= 0:
                return TargetResult(target=target, status="inconclusive", reason="nonpositive_baseline")
            actual /= baseline_value
    if not math.isfinite(actual):
        return TargetResult(target=target, status="inconclusive", reason="nonfinite_comparison")

    met = actual >= target.threshold if target.direction == "at_least" else actual <= target.threshold
    return TargetResult(target=target, status="met" if met else "not_met", actual=actual)


def _select_variants(suite: Suite, variant_ids: tuple[str, ...]) -> tuple[Variant, ...]:
    variants = {variant.id: variant for variant in suite.variants}
    if not variants or len(variants) != len(suite.variants):
        raise RunError("Suite variants must be nonempty and have unique IDs.")
    if len(set(variant_ids)) != len(variant_ids) or not set(variant_ids) <= variants.keys():
        raise RunError("Select each known variant at most once.")
    if len({target.id for target in suite.targets}) != len(suite.targets):
        raise RunError("Suite target IDs must be unique.")
    for target in suite.targets:
        if any(id_ is not None and id_ not in variants for id_ in (target.variant, target.baseline)):
            raise RunError("Targets must refer to declared variants.")
    return tuple(variant for variant in suite.variants if not variant_ids or variant.id in variant_ids)


def run_suite[InputT: BaseModel, GoldT: BaseModel, OutputT: BaseModel](
    suite: Suite[InputT, GoldT, OutputT],
    dataset: Dataset[InputT, GoldT],
    *,
    split: Split = "test",
    variant_ids: tuple[str, ...] = (),
    allow_live: bool = False,
    judge_config: JudgeConfig | None = None,
    judge_client: ChatClient | None = None,
    seed: int = 0,
    revision: str | None = None,
) -> RunReport:
    if dataset.manifest.suite != suite.id:
        raise RunError("Dataset suite does not match the selected suite.")
    variants = _select_variants(suite, variant_ids)
    cases = dataset.select(split)
    if suite.judge_required and judge_config is None:
        raise RunError("This suite requires a judge model.")
    if (judge_config is not None or any(v.execution != "offline" for v in variants)) and not allow_live:
        raise RunError("Live variants and hosted judging require --live.")
    if (judge_config is not None or any(v.execution == "hosted" for v in variants)) and not dataset.manifest.allow_hosted:
        raise RunError("Dataset manifest does not approve hosted processing.")
    judge = Judge(judge_config, judge_client) if judge_config is not None else None
    context = RunContext(assets=dataset.assets, seed=seed)

    observations: list[Observation[OutputT]] = []
    for variant in variants:
        for case in cases:
            started = perf_counter()
            status, code, output = "ok", None, None
            try:
                output = suite.execute(case, variant, context)
                if not isinstance(output, BaseModel):
                    raise RunError("Suite execution must return a Pydantic model.")
            except CaseFailure as error:
                status, code = error.kind, error.code
            try:
                result = CaseResult(
                    case_id=case.id,
                    group_id=case.group_id,
                    condition=case.condition,
                    variant=variant.id,
                    seconds=perf_counter() - started,
                    status=status,
                    error_code=code,
                )
            except ValidationError:
                raise RunError("Invalid execution status or failure code from suite.") from None
            observations.append(Observation(result, output))

    selected_ids = {case.id for case in cases}
    labels = MappingProxyType({label.case_id: label for label in dataset.labels if label.case_id in selected_ids})
    measurement_error = None
    try:
        metrics = tuple(suite.measure(tuple(observations), labels, judge))
    except JudgeError:
        # A suite can catch individual judge errors to retain other measurements.
        measurement_error = "judge_interrupted_measurement"
        metrics = ()
    summary = judge.summary() if judge is not None else None
    judge_failed = summary is not None and bool(summary.failures)
    results = tuple(observation.result for observation in observations)
    partial = bool(measurement_error) or judge_failed or any(result.status != "ok" for result in results)
    observed_variants = {variant.id for variant in variants}
    index = {(metric.id, metric.variant): metric for metric in metrics}
    if len(index) != len(metrics) or any(
        metric.variant is not None and metric.variant not in observed_variants for metric in metrics
    ):
        raise RunError("Metric keys must be unique and refer only to executed variants.")

    blocked = "partial_run" if partial else ("calibration_split" if split == "calibration" else None)
    return RunReport(
        suite=suite.id,
        suite_version=suite.version,
        metric_version=suite.metric_version,
        is_example=suite.is_example,
        revision=revision,
        dataset=dataset.manifest.id,
        dataset_version=dataset.manifest.version,
        dataset_sha256=dataset.sha256,
        annotation_version=dataset.manifest.annotation_version,
        split=split,
        label_origins=dict(Counter(label.origin for label in labels.values())),
        seed=seed,
        status="partial" if partial else "complete",
        measurement_error=measurement_error,
        variants=variants,
        cases=results,
        metrics=metrics,
        targets=tuple(_check_target(target, index, blocked) for target in suite.targets),
        judge=summary,
    )
