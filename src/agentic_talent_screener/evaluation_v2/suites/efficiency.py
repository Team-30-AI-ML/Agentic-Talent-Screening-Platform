"""Time per-resume intake, with early stops separate from full processing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from statistics import median
from typing import Literal

from pydantic import Field

from ...llm import openrouter_configured
from ...resume_intake.nli import DEFAULT_L3_DECISIONS_MODEL, DEFAULT_L3_FALLBACK_MODEL
from ...resume_intake.pipeline import normalize_resume
from ..contracts import Case, CaseFailure, Label, Metric, Observation, Record, RunContext, Suite, Variant
from ..judge import Judge

Workload = Literal["short", "typical", "long_dense", "early_stop"]
LATENCY_REFERENCE_SECONDS = 20


class ResumeInput(Record):
    asset: str = Field(pattern=r"^assets/[a-zA-Z0-9_-]+\.(?:pdf|docx|txt)$")
    workload: Workload


class IntakeObservation(Record):
    workload: Workload
    status: Literal["normalized", "normalized_with_flag", "l2_extracted", "quarantined", "manual_review"]
    stopped_at: Literal["L0_DOC_FORENSICS", "L1_SECURITY_AGENT", "L2_RESUME_AGENT", "L3_EVIDENCE_VERIFIER"]
    has_verified_facts: bool
    degraded: bool = False

    @property
    def completed(self) -> bool:
        return self.status in {"normalized", "normalized_with_flag"} and self.has_verified_facts and not self.degraded


class Efficiency(Suite[ResumeInput, Record, IntakeObservation]):
    id = "efficiency"
    version = "intake-pilot-v2"
    metric_version = "intake-latency-v1"
    case_model = ResumeInput
    label_model = Record
    labels_required = False
    variants = tuple(
        Variant(
            id=variant_id,
            execution="hosted",
            model=model,
            description=(
                "Production intake with the selected model for both L1b and L2. "
                f"L3 uses OpenRouter Decisions ({DEFAULT_L3_DECISIONS_MODEL}) "
                f"with the production chat fallback ({DEFAULT_L3_FALLBACK_MODEL})."
            ),
        )
        for variant_id, model in (
            ("luna", "openai/gpt-6-luna"),
            ("deepseek", "deepseek/deepseek-v4.1-flash-1017"),
            ("qwen", "qwen/qwen3.8-flash"),
            ("haiku", "anthropic/claude-haiku-5.5"),
        )
    )

    def execute(self, case: Case[ResumeInput], variant: Variant, context: RunContext) -> IntakeObservation:
        path = context.assets.get(case.input.asset)
        if path is None:
            raise CaseFailure("infrastructure_error", "resume_asset_not_declared")
        if not openrouter_configured():
            raise CaseFailure("infrastructure_error", "openrouter_not_configured")
        try:
            result = normalize_resume(
                path, model=variant.model, l1b_model=variant.model, l3_verifier="openrouter",
                l3_model=DEFAULT_L3_DECISIONS_MODEL, show_progress=False,
            )
        except OSError:
            raise CaseFailure("infrastructure_error", "resume_asset_unreadable") from None
        return IntakeObservation(
            workload=case.input.workload,
            status=result.status,
            stopped_at=result.stopped_at,
            has_verified_facts=bool(result.profile and result.profile.facts),
            degraded=(
                bool(result.profile and result.profile.l3_fallback_used)
                or "L2_RETRY_FAILED_FIRST_PASS_PRESERVED" in result.events
            ),
        )

    def measure(
        self, observations: Sequence[Observation[IntakeObservation]],
        labels: Mapping[str, Label[Record]], judge: Judge | None,
    ) -> Sequence[Metric]:
        metrics = []
        for variant in self.variants:
            rows = [row for row in observations if row.result.variant == variant.id]
            if not rows:
                continue
            normal, early = [], []
            for row in rows:
                if row.output is not None:
                    cohort = early if row.output.workload == "early_stop" else normal
                    cohort.append((row.result.seconds, row.output))
            completed = sorted(seconds for seconds, output in normal if output.completed)
            early_stops = [
                seconds for seconds, output in early
                if output.status in {"manual_review", "quarantined"}
                and output.stopped_at in {"L0_DOC_FORENSICS", "L1_SECURITY_AGENT"}
            ]
            n = len(completed)
            metrics.extend(
                Metric(id=name, variant=variant.id, value=value, unit="seconds", n=count, total=total)
                for name, value, count, total in (
                    ("intake_median_seconds", median(completed) if n else None, n, len(normal)),
                    ("intake_p95_seconds", completed[ceil(0.95 * n) - 1] if n else None, n, len(normal)),
                    ("intake_max_seconds", completed[-1] if n else None, n, len(normal)),
                    (
                        "early_stop_median_seconds", median(early_stops) if early_stops else None,
                        len(early_stops), len(early),
                    ),
                )
            )
            counts = (
                ("normal_completed_rate", n, len(normal), len(normal)),
                ("intake_under_20_seconds_rate", sum(t < LATENCY_REFERENCE_SECONDS for t in completed), n, len(normal)),
                ("normal_review_rate", sum(o.status == "manual_review" for _, o in normal), len(normal), len(normal)),
                ("normal_quarantine_rate", sum(o.status == "quarantined" for _, o in normal), len(normal), len(normal)),
                ("normal_degraded_rate", sum(o.degraded for _, o in normal), len(normal), len(normal)),
                ("expected_early_stop_rate", len(early_stops), len(early), len(early)),
                ("observed_case_rate", len(normal) + len(early), len(rows), len(rows)),
            )
            metrics.extend(
                Metric(
                    id=name, variant=variant.id, value=count / measured if measured else None,
                    unit="fraction", n=measured, total=total,
                )
                for name, count, measured, total in counts
            )
        return metrics
