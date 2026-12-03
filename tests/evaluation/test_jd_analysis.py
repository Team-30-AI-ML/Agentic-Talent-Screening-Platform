import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentic_talent_screener import job_analysis
from agentic_talent_screener.evaluation_v2.datasets import load_dataset
from agentic_talent_screener.evaluation_v2.registry import LAYERS
from agentic_talent_screener.evaluation_v2.runner import RunError, run_suite

DATASET = Path(__file__).resolve().parents[2] / "src/agentic_talent_screener/evaluation_v2/datasets/jd_analysis"


def test_jd_analysis_registers_haiku_variant():
    variants = {variant.id: variant for variant in LAYERS["jd-analysis"].suite.variants}

    assert variants["haiku"].model == "anthropic/claude-haiku-5.5"
    assert variants["haiku"].execution == "hosted"


def test_synthetic_jd_dataset_has_four_variations_per_role():
    suite = LAYERS["jd-analysis"].suite
    dataset = load_dataset(DATASET, suite)
    test_cases = dataset.select("test")
    assert len(test_cases) == len(dataset.labels) == 12
    for group in {"family-01", "family-02", "family-03"}:
        assert {case.condition for case in test_cases if case.group_id == group} == {
            "control", "reflowed", "noisy", "paraphrased",
        }
    assert all(label.origin == "synthetic" for label in dataset.labels)
    with pytest.raises(RunError, match="require --live"):
        run_suite(suite, dataset, variant_ids=("luna",))


def test_jd_eval_counts_product_failures_and_checks_labels_on_valid_drafts(monkeypatch):
    suite = LAYERS["jd-analysis"].suite
    dataset = load_dataset(DATASET, suite)
    dataset = replace(dataset, cases=tuple(
        case for case in dataset.cases if case.id in {"jd-01", "jd-02", "jd-05", "jd-06", "jd-07"}
    ))
    languages = {
        "statement": "Production experience in Python, Go or Java",
        "kind": "experience", "combine": "any_of", "min_years": 8,
        "options": [{"text": "Python", "preferred": True}, {"text": "Go"}, {"text": "Java"}],
        "source_lines": {"start": 10, "end": 10},
        "priority": "M", "provenance": "jd_qualification", "weight": 8,
    }
    cloud = {
        "statement": "Kubernetes and Terraform experience",
        "kind": "skill", "combine": "all_of", "options": [{"text": "Kubernetes", "preferred": True}],
        "source_lines": {"start": 14, "end": 14},
        "priority": "P", "provenance": "jd_qualification", "weight": 5,
    }
    rust = {
        **languages, "statement": "Experience with Rust or Kotlin",
        "options": [{"text": "Rust"}, {"text": "Kotlin"}], "min_years": 5,
        "source_lines": {"start": 7, "end": 7},
    }
    chat = Mock(side_effect=[
        {
            "role_title": "AI Product Engineer",
            "requirements": [languages, cloud],
            "not_used_for_scoring": [{"start": 17, "end": 17}],
        },
        {
            "role_title": "AI Product Engineer",
            "requirements": [{**languages, "source_lines": {"start": 1, "end": 999}}],
        },
        {"requirements": []},  # The citation repair also fails.
        {"role_title": "Applied ML Engineer", "requirements": [rust]},
        ValueError("invalid JSON"),
        ConnectionError("provider unavailable"),
    ])
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    report = run_suite(suite, dataset, variant_ids=("luna",), allow_live=True)

    assert report.status == "partial"
    assert {row.case_id: (row.status, row.error_code) for row in report.cases} == {
        "jd-01": ("ok", None),
        "jd-02": ("product_error", "invalid_requirement_source_lines"),
        "jd-05": ("ok", None),
        "jd-06": ("product_error", "invalid_completion_json"),
        "jd-07": ("infrastructure_error", "model_request_failed"),
    }
    assert {metric.id: (metric.value, metric.n, metric.total) for metric in report.metrics} == {
        "valid_draft_rate": (0.5, 4, 5),
        "family_pass_rate": (0, 1, 2),
        "anchor_recall": (0.5, 6, 15),
        "labelled_requirement_success_rate": (1 / 6, 6, 15),
        "non_scoring_passage_recall": (0.5, 2, 5),
    }
    repair_calls = [call for call in chat.call_args_list if call.kwargs["schema_name"] == "job_analysis_citation_repair"]
    assert len(repair_calls) == 1
    draft_calls = [call for call in chat.call_args_list if call.kwargs["schema_name"] == "job_analysis_draft"]
    for call, case in zip(draft_calls, dataset.cases, strict=True):
        assert call.kwargs["model"] == "openai/gpt-6-luna"
        assert call.kwargs["reasoning"] is False
        assert json.loads(call.args[0][1]["content"]) == {"job_description": "\n".join(
            f"{i}: {line}" for i, line in enumerate(case.input.text.splitlines(), start=1)
        )}
