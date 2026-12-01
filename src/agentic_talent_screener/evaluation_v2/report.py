"""Write a report from safe observations, never from product or judge payloads."""

from collections import Counter
from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path

from .contracts import Metric
from .runner import RunReport

HTML_REPORT = "report.html"

_HTML_STYLE = """
  :root { color-scheme: light; font-family: system-ui, sans-serif;
    color: #152534; background: #f3f6fa; }
  body { margin: 0; }
  main { max-width: 76rem; margin: auto; padding: 1.5rem; }
  header, section, details { background: white; border: 1px solid #d5dee7; border-radius: .6rem;
    margin-bottom: 1rem; padding: 1.25rem; }
  header { border-top: 4px solid #1d5b79; }
  h1, h2 { margin: 0 0 .75rem; line-height: 1.2; overflow-wrap: anywhere; }
  p { margin: .6rem 0; }
  a { color: #165477; }
  nav { display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 1rem; }
  .muted { color: #45596a; }
  .status { display: inline-block; font-weight: bold; border-radius: .3rem; padding: .2rem .55rem;
    background: #daefe2; color: #194429; }
  .status.partial { background: #fff0cf; color: #683d06; }
  .notice { border-left: 3px solid #9a5a18; padding-left: .75rem; }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; text-align: left; }
  th, td { padding: .6rem; border-bottom: 1px solid #d5dee7; vertical-align: top; white-space: pre-line; }
  thead th { background: #e9f0f6; }
  dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: .35rem 1rem; }
  dt, summary { font-weight: bold; }
  dd { margin: 0; overflow-wrap: anywhere; }
  summary { cursor: pointer; }
"""


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.5g}"


def _interval(interval: tuple[float, float] | None) -> str:
    if interval is None:
        return "—"
    return f"[{_number(interval[0])}, {_number(interval[1])}]"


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
        total = "—" if metric.total is None else str(metric.total)
        lines.append(
            f"| {metric.id} | {metric.variant or 'all'} | {_number(metric.value)} | "
            f"{metric.unit} | {metric.n} / {total} | {_interval(metric.interval)} |"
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


def _table(headings: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Render a table from plain text. All values are escaped here."""
    header = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        body.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return (
        f'<div class="table-scroll"><table><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _fields(items: Iterable[tuple[str, str]]) -> str:
    entries = "".join(f"<dt>{escape(key)}</dt><dd>{escape(value)}</dd>" for key, value in items)
    return f"<dl>{entries}</dl>"


def _metric_cell(metric: Metric | None) -> str:
    if metric is None:
        return "—"
    value = "Not measured" if metric.value is None else f"{_number(metric.value)} {metric.unit}"
    sample = f"n = {metric.n}" if metric.total is None else f"{metric.n} / {metric.total} measured"
    interval = "" if metric.interval is None else f"\n95% CI: {_interval(metric.interval)}"
    return f"{value}\n{sample}{interval}"


def _html_metrics(report: RunReport) -> str:
    if not report.metrics:
        return '<p class="muted">No metrics recorded.</p>'
    by_metric: dict[str, dict[str | None, Metric]] = {}
    for metric in report.metrics:
        by_metric.setdefault(metric.id, {})[metric.variant] = metric
    columns: list[str | None] = [variant.id for variant in report.variants]
    if any(None in values for values in by_metric.values()):
        columns.insert(0, None)
    rows = (
        [metric_id, *(_metric_cell(values.get(column)) for column in columns)]
        for metric_id, values in by_metric.items()
    )
    return _table(["Metric", *(column or "Overall" for column in columns)], rows)


def _html_targets(report: RunReport) -> str:
    if not report.targets:
        return '<p class="muted">No targets defined.</p>'
    rows = []
    for result in report.targets:
        target = result.target
        operator = "≥" if target.direction == "at_least" else "≤"
        required = f"{operator} {_number(target.threshold)}"
        status = result.status.replace("_", " ")
        if result.reason is not None:
            status += f"\nReason: {result.reason.replace('_', ' ')}"
        system = target.variant or "Overall"
        if target.baseline is not None:
            system += f" vs {target.baseline}"
            comparison = "fractional change" if target.comparison == "relative_change" else "difference"
            required += f" ({comparison})"
        rows.append((target.id, target.metric, system, required, _number(result.actual), status))
    return _table(("Target", "Metric", "Variant", "Required", "Actual", "Result"), rows)


def format_html(report: RunReport) -> str:
    counts = Counter(case.status for case in report.cases)
    outcomes = ", ".join(f"{key.replace('_', ' ')}: {count}" for key, count in sorted(counts.items()))
    label_origins = ", ".join(f"{key}: {count}" for key, count in sorted(report.label_origins.items()))
    provenance = _fields((
        ("Suite version", report.suite_version),
        ("Metric version", report.metric_version),
        ("Dataset SHA-256", report.dataset_sha256),
        ("Annotation version", report.annotation_version or "—"),
        ("Label origins", label_origins or "Unlabelled"),
        ("Code revision", report.revision or "—"),
        ("Seed", str(report.seed)),
    ))
    variants = _table(
        ("Variant", "Description", "Execution", "Model"),
        ((variant.id, variant.description, variant.execution, variant.model or "—")
         for variant in report.variants),
    )
    cases_by_outcome = sorted(report.cases, key=lambda case: case.status == "ok")
    case_rows = (
        (
            case.case_id, case.group_id or "—", case.condition or "—", case.variant,
            case.status.replace("_", " "), _number(case.seconds), case.error_code or "—",
        )
        for case in cases_by_outcome
    )
    cases = _table(
        ("Case", "Group", "Condition", "Variant", "Status", "Seconds", "Failure code"),
        case_rows,
    )
    case_details = " open" if len(report.cases) > counts["ok"] else ""
    notices = []
    if report.is_example:
        notices.append("Framework example only. This run does not establish benchmark performance.")
    if report.measurement_error is not None:
        notices.append(f"Measurement interrupted: {report.measurement_error}")
    notice_html = "".join(f'<p class="notice">{escape(notice)}</p>' for notice in notices)
    judge_html = ""
    if report.judge is not None:
        judge = report.judge
        failures = ", ".join(f"{code}: {count}" for code, count in sorted(judge.failures.items()))
        diagnostics = _fields((
            ("Model", judge.config.model),
            ("Reviews requested", f"{judge.calls} / {judge.config.max_calls}"),
            ("Failures", failures or "None"),
            ("Rubrics", ", ".join(sorted(judge.rubrics)) or "None"),
        ))
        judge_html = f"<section><h2>Judge diagnostics</h2>{diagnostics}</section>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Evaluation report: {escape(report.suite)}</title>
  <style>{_HTML_STYLE}</style>
</head>
<body>
<main>
  <header>
    <p class="muted">Evaluation report</p>
    <h1>{escape(report.suite)}</h1>
    <p><span class="status {escape(report.status)}">{escape(report.status.title())}</span></p>
    <p>Dataset <strong>{escape(report.dataset)}</strong> · Version {escape(report.dataset_version)}
      · Split {escape(report.split)}</p>
    <p>Case executions: {escape(outcomes or "none")}</p>
    {notice_html}
    <nav aria-label="Other report formats"><a href="results.json">JSON results</a>
      <a href="report.md">Markdown report</a></nav>
  </header>
  <section><h2>Metrics by variant</h2>{_html_metrics(report)}</section>
  <section><h2>Targets</h2>{_html_targets(report)}</section>
  {judge_html}
  <details{case_details}><summary>Case details ({len(report.cases)} executions)</summary>{cases}</details>
  <details><summary>Variants</summary>{variants}</details>
  <details><summary>Run provenance</summary>{provenance}</details>
</main>
</body>
</html>
"""


def write_report(report: RunReport, directory: Path) -> None:
    """Write into a directory already reserved for this run."""
    for name, body in (
        ("results.json", report.model_dump_json(indent=2) + "\n"),
        ("report.md", format_markdown(report)),
        (HTML_REPORT, format_html(report)),
    ):
        with (directory / name).open("x", encoding="utf-8") as stream:
            stream.write(body)
