import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

from agentic_talent_screener.evaluation_v2.__main__ import main
from agentic_talent_screener.evaluation_v2.contracts import CaseFailure, Metric, Record, Suite, Target, Variant
from agentic_talent_screener.evaluation_v2.datasets import DatasetError, load_dataset
from agentic_talent_screener.evaluation_v2.judge import Evidence, JudgeConfig, JudgeError, JudgePacket, Rubric
from agentic_talent_screener.evaluation_v2.runner import RunError, run_suite

DEMO = (
    Path(__file__).resolve().parents[2]
    / "src/agentic_talent_screener/evaluation_v2/datasets/ranking_demo"
)


def test_cli_lists_layers_and_runs_the_offline_example(tmp_path, capsys):
    assert main(["list"]) == 0
    layers = [line.split(maxsplit=2)[:2] for line in capsys.readouterr().out.splitlines()]
    assert len(layers) == 9
    assert ["matching-ranking", "example"] in layers
    assert sum(status == "planned" for _, status in layers) == 8

    args = ["--layer", "matching-ranking", "--dataset", str(DEMO)]
    assert main(["validate", *args]) == 0
    out = tmp_path / "demo"
    assert main(["run", *args, "--out", str(out)]) == 0
    raw = (out / "results.json").read_text()
    report = json.loads(raw)
    assert report["status"] == "complete"
    assert report["label_origins"] == {"synthetic": 1}
    assert {row["variant"]: row["value"] for row in report["metrics"]} == pytest.approx(
        {"keyword": 0.557, "tfidf": 0.577, "scorer": 1.0}, abs=0.001
    )
    assert report["targets"][0]["reason"] == "insufficient_sample"
    assert "C-0932" not in raw
    assert "Framework example only" in (out / "report.md").read_text()
    with pytest.raises(SystemExit) as error:
        main(["run", *args, "--out", str(out)])
    assert error.value.code == 2
    assert (out / "results.json").read_text() == raw


class Rank(Record):
    rank: int


class PairedSuite(Suite[Rank, Record, Rank]):
    id = "fairness"
    version = "suite-1"
    metric_version = "metric-1"
    case_model = Rank
    label_model = Record
    labels_required = False
    variants = (
        Variant(id="baseline", description="Baseline ranks"),
        Variant(id="candidate", description="Comparison ranks"),
    )
    targets = (
        Target(
            id="no-extra-shift",
            metric="shift",
            variant="candidate",
            baseline="baseline",
            comparison="difference",
            direction="at_most",
            threshold=0,
            min_n=2,
            min_coverage=1.0,
        ),
    )

    def __init__(self, fail_case=None):
        self.fail_case = fail_case
        self.executions = []

    def execute(self, case, variant, context):
        self.executions.append((variant.id, case.id))
        if case.id == self.fail_case and variant.id == "candidate":
            raise CaseFailure("infrastructure_error", "sample_unavailable")
        shift = 2 if variant.id == "candidate" and case.condition == "swapped" else 0
        return Rank(rank=case.input.rank + shift)

    def measure(self, observations, labels, judge):
        assert not labels
        grouped = defaultdict(dict)
        for obs in observations:
            row = obs.result
            grouped[row.variant, row.group_id][row.condition] = obs.output
        metrics = []
        for variant in sorted({variant for variant, _ in grouped}):
            units = [pair for key, pair in grouped.items() if key[0] == variant]
            shifts = [
                pair["swapped"].rank - pair["control"].rank
                for pair in units
                if pair.get("swapped") is not None and pair.get("control") is not None
            ]
            metrics.append(Metric(
                id="shift", variant=variant, value=mean(shifts) if shifts else None,
                unit="ranks", n=len(shifts), total=len(units),
            ))
        return metrics


def pair_cases():
    return [
        {"id": f"{group}-{condition}", "group_id": group, "condition": condition,
         "split": split, "input": {"rank": rank}}
        for group, split in (("a", "test"), ("b", "test"), ("c", "calibration"))
        for condition, rank in (("control", 1), ("swapped", 2))
    ]


def write_dataset(path, *, cases=None, hosted=False):
    entries = pair_cases() if cases is None else cases
    data = "".join(json.dumps(case) + "\n" for case in entries).encode("utf-8")
    (path / "cases.jsonl").write_bytes(data)
    manifest = {
        "schema_version": 1,
        "id": "test-pairs",
        "version": "1",
        "suite": "fairness",
        "sources": [{"name": "Synthetic pairs", "license": "Test fixture"}],
        "allow_hosted": hosted,
        "cases": {"path": "cases.jsonl", "sha256": hashlib.sha256(data).hexdigest()},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_runs_paired_comparisons_and_does_not_grade_calibration(tmp_path):
    suite = PairedSuite()
    data = load_dataset(write_dataset(tmp_path), suite)
    report = run_suite(suite, data)
    assert report.status == "complete"
    assert report.label_origins == {}
    assert suite.executions == [
        (variant, f"{group}-{condition}")
        for variant in ("baseline", "candidate")
        for group in ("a", "b")
        for condition in ("control", "swapped")
    ]
    assert [(metric.variant, metric.value, metric.n) for metric in report.metrics] == [
        ("baseline", 1.0, 2), ("candidate", 3.0, 2)
    ]
    assert report.targets[0].status == "not_met"
    assert report.targets[0].actual == 2.0
    assert run_suite(suite, data, split="calibration").targets[0].reason == "calibration_split"
    assert run_suite(suite, data, variant_ids=("candidate",)).targets[0].reason == "missing_value"


def test_case_failure_preserves_other_results_but_blocks_targets(tmp_path):
    suite = PairedSuite(fail_case="b-swapped")
    report = run_suite(suite, load_dataset(write_dataset(tmp_path), suite))
    assert report.status == "partial"
    failed, = (row for row in report.cases if row.status != "ok")
    assert (failed.case_id, failed.status, failed.error_code) == (
        "b-swapped", "infrastructure_error", "sample_unavailable"
    )
    candidate, = (metric for metric in report.metrics if metric.variant == "candidate")
    assert (candidate.n, candidate.total) == (1, 2)
    assert report.targets[0].status == "inconclusive"
    assert report.targets[0].reason == "partial_run"


def test_rejects_tampered_files_and_groups_across_splits(tmp_path):
    suite = PairedSuite()
    write_dataset(tmp_path)
    with (tmp_path / "cases.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(DatasetError, match="SHA-256 mismatch"):
        load_dataset(tmp_path, suite)

    cases = pair_cases()
    cases[0]["split"] = "calibration"
    with pytest.raises(DatasetError, match="within one split"):
        load_dataset(write_dataset(tmp_path, cases=cases), suite)


def test_does_not_read_manifest_assets_through_symlinks(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    write_dataset(root)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"external fixture")
    try:
        (root / "inside.txt").symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("This environment does not allow creating symbolic links.")

    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["assets"] = [{
        "path": "inside.txt", "sha256": hashlib.sha256(b"external fixture").hexdigest()
    }]
    path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="symbolic link"):
        load_dataset(root, PairedSuite())


class Verdict(Record):
    supported: bool
    evidence_ids: tuple[str, ...]


class JudgedSuite(PairedSuite):
    judge_required = True

    def measure(self, observations, labels, judge):
        assert judge is not None
        rubric = Rubric(id="test-rubric", version="1", instructions="Check for textual support.")
        packet = JudgePacket(
            answer="Synthetic answer", evidence=(Evidence(id="e1", text="Screened sample evidence"),)
        )
        self.verdicts = []
        for _ in range(3):
            try:
                self.verdicts.append(judge.review(rubric, packet, Verdict))
            except JudgeError:
                pass
        return super().measure(observations, labels, judge)


def test_judge_requires_opt_in_and_dataset_approval_before_execution(tmp_path):
    suite = JudgedSuite()
    data = load_dataset(write_dataset(tmp_path), suite)
    config = JudgeConfig(model="vendor/test-judge")
    with pytest.raises(RunError, match="requires a judge model"):
        run_suite(suite, data)
    with pytest.raises(RunError, match="require --live"):
        run_suite(suite, data, judge_config=config)
    with pytest.raises(RunError, match="does not approve hosted processing"):
        run_suite(suite, data, judge_config=config, allow_live=True)
    assert not suite.executions


def test_judge_validates_verdicts_caps_calls_and_reports_failures(tmp_path):
    suite = JudgedSuite()
    data = load_dataset(write_dataset(tmp_path, hosted=True), suite)
    responses = iter([
        {"supported": True, "evidence_ids": ["e1"]},
        {"supported": "yes", "evidence_ids": ["e1"]},
    ])
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(kwargs)
        assert json.loads(messages[1]["content"])["evidence"][0]["text"] == "Screened sample evidence"
        return next(responses)

    report = run_suite(
        suite, data, allow_live=True, judge_config=JudgeConfig(model="vendor/test-judge", max_calls=2),
        judge_client=fake_chat,
    )
    assert report.status == "partial"
    assert report.metrics
    assert report.targets[0].reason == "partial_run"
    assert len(calls) == 2
    assert calls[0]["strict"] and calls[0]["model"] == "vendor/test-judge"
    assert suite.verdicts == [Verdict(supported=True, evidence_ids=("e1",))]
    assert report.judge is not None
    assert report.judge.calls == 2
    assert report.judge.failures == {"judge_invalid_verdict": 1, "judge_call_limit": 1}
    assert list(report.judge.rubrics) == ["test-rubric:1"]
    assert "Screened sample evidence" not in report.model_dump_json()
