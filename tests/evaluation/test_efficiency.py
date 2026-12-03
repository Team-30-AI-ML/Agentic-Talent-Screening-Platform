from pathlib import Path

from agentic_talent_screener.evaluation_v2.contracts import Case, CaseResult, Observation, RunContext
from agentic_talent_screener.evaluation_v2.suites import efficiency
from agentic_talent_screener.resume_intake.pipeline import PipelineResult


def test_efficiency_passes_selected_model_to_intake(monkeypatch):
    suite = efficiency.Efficiency()
    haiku = next(variant for variant in suite.variants if variant.id == "haiku")
    monkeypatch.setattr(efficiency, "openrouter_configured", lambda: True)

    def normalize(path, *, model, l1b_model, l3_verifier, l3_model, show_progress):
        assert path == Path("fixture.txt")
        assert model == l1b_model == "anthropic/claude-haiku-5.5"
        assert l3_verifier == "openrouter"
        assert l3_model == efficiency.DEFAULT_L3_DECISIONS_MODEL
        assert not show_progress
        return PipelineResult(status="manual_review", stopped_at="L1_SECURITY_AGENT", resume_sha256="unused")

    monkeypatch.setattr(efficiency, "normalize_resume", normalize)
    case = Case[efficiency.ResumeInput](
        id="fixture", split="test", input=efficiency.ResumeInput(asset="assets/fixture.txt", workload="typical"),
    )
    outcome = suite.execute(case, haiku, RunContext({"assets/fixture.txt": Path("fixture.txt")}, seed=0))
    assert outcome.status == "manual_review"


def test_efficiency_measures_only_completed_normal_intake():
    suite = efficiency.Efficiency()
    complete = efficiency.IntakeObservation(
        workload="typical", status="normalized", stopped_at="L3_EVIDENCE_VERIFIER", has_verified_facts=True,
    )
    hold = efficiency.IntakeObservation(
        workload="typical", status="manual_review", stopped_at="L1_SECURITY_AGENT", has_verified_facts=False,
    )
    sample = [(1.0, complete), (20.0, complete), (0.2, hold)]
    rows = [
        Observation(
            CaseResult(case_id=f"r-{i}", group_id=None, condition=None, variant="haiku", seconds=seconds, status="ok"),
            output,
        )
        for i, (seconds, output) in enumerate(sample)
    ]
    metrics = {metric.id: metric for metric in suite.measure(rows, {}, None)}
    assert metrics["intake_median_seconds"].value == 10.5
    assert metrics["intake_max_seconds"].value == 20
    assert metrics["intake_under_20_seconds_rate"].value == 0.5
    assert metrics["intake_under_20_seconds_rate"].n == 2
    assert metrics["intake_under_20_seconds_rate"].total == 3
    assert metrics["early_stop_median_seconds"].value is None
