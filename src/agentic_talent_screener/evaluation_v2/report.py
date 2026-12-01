"""Write a report from safe observations, never from product or judge payloads."""

from collections import Counter
from pathlib import Path

from .runner import RunReport


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.5g}"


def format_markdown(report: RunReport) -> str:
    counts = Counter(case.status for case in report.cases)
    lines = [
        f"# Evaluation: {report.suite}",
        "",
        f"- **Run:** {report.status}; suite `{report.suite_version}`, metrics `{report.metric_version}`",
        f"- **Dataset:** `{report.dataset}` `{report.dataset_version}`; split `{report.split}`",
        f"- **Label origins:** {', '.join(f'{key}: {value}' for key, value in sorted(report.label_origins.items())) or 'unlabelled'}",
        f"- **Case executions:** {', '.join(f'{key}: {count}' for key, count in sorted(counts.items()))}",
    ]
    if report.is_example:
        lines += ["", "**Framework example only. This run does not establish benchmark performance.**"]
    if report.judge is not None:
        judge = report.judge
        lines.append(
            f"- **Judge:** `{judge.config.model}`; "
            f"{judge.calls}/{judge.config.max_calls} reviews requested; "
            f"{sum(judge.failures.values())} failures"
        )
    if report.measurement_error is not None:
        lines.append(f"- **Measurement:** `{report.measurement_error}`")

    lines += [
        "",
        "| Metric | Variant | Value | Unit | Measured / total | 95% interval |",
        "|---|---|---:|---|---:|---|",
    ]
    for metric in report.metrics:
        interval = "—"
        if metric.interval is not None:
            interval = f"[{_number(metric.interval[0])}, {_number(metric.interval[1])}]"
        total = "—" if metric.total is None else str(metric.total)
        lines.append(
            f"| {metric.id} | {metric.variant or 'all'} | {_number(metric.value)} | "
            f"{metric.unit} | {metric.n} / {total} | {interval} |"
        )
    if report.targets:
        lines += [
            "",
            "| Target | Requirement | Actual | Result |",
            "|---|---|---:|---|",
        ]
    for result in report.targets:
        target = result.target
        operator = "≥" if target.direction == "at_least" else "≤"
        status = result.status if result.reason is None else f"{result.status} ({result.reason})"
        lines.append(
            f"| {target.id} | {operator} {_number(target.threshold)} | "
            f"{_number(result.actual)} | {status} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: RunReport, directory: Path) -> None:
    """Write into a directory already reserved for this run."""
    for name, body in (
        ("results.json", report.model_dump_json(indent=2) + "\n"),
        ("report.md", format_markdown(report)),
    ):
        with (directory / name).open("x", encoding="utf-8") as stream:
            stream.write(body)
