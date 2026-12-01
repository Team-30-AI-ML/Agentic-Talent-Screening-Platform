"""Command line entry point for evaluation v2."""

from __future__ import annotations

import argparse
import subprocess
import sys
import webbrowser
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp

from pydantic import TypeAdapter, ValidationError

from .contracts import Identifier
from .datasets import DatasetError, load_dataset
from .judge import JudgeConfig
from .registry import LAYERS
from .report import HTML_REPORT, write_report
from .runner import RunError, run_suite


def _project_root() -> Path:
    source_checkout = Path(__file__).resolve().parents[3]
    cwd = Path.cwd().resolve()
    for candidate in (source_checkout, cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src/agentic_talent_screener/evaluation_v2"
        ).is_dir():
            return candidate
    raise RunError("Run from an Agentic Talent Screener checkout to write to eval_outputs/.")


def _reserve_output(suite_id: str, name: str | None) -> Path:
    if name is not None:
        try:
            TypeAdapter(Identifier).validate_python(name)
        except ValidationError:
            raise RunError("--out must be a run name, not a path (for example: ranking-demo).") from None

    root = _project_root() / "eval_outputs"
    if root.is_symlink():
        raise RunError("eval_outputs/ must be a directory in the project, not a symbolic link.")
    root.mkdir(exist_ok=True)
    if name is None:
        return Path(mkdtemp(prefix=f"{suite_id}-", dir=root))

    directory = root / name
    try:
        directory.mkdir()
    except FileExistsError:
        raise RunError(f"eval_outputs/{name} already exists. Choose a different run name.") from None
    return directory


def _revision() -> str | None:
    source = Path(__file__).resolve().parents[2]
    if source.name != "src":
        return None
    git = ["git", "-C", str(source.parent)]
    try:
        revision = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
        changes = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=normal", "--", "src/"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{revision}-dirty" if changes else revision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list all nine layers and their implementation status")
    validate = commands.add_parser("validate", help="validate a dataset against a suite")
    run = commands.add_parser("run", help="evaluate a suite and write reports under eval_outputs/")
    for command in (validate, run):
        command.add_argument("--layer", required=True, choices=LAYERS)
        command.add_argument("--dataset", required=True, type=Path, help="directory with manifest.json")
    run.add_argument("--out", metavar="NAME", help="name under eval_outputs/ (default: unique run name)")
    run.add_argument("--open", action="store_true", help="open the HTML report in your browser when the run finishes")
    run.add_argument("--split", choices=("calibration", "test"), default="test")
    run.add_argument("--variant", action="append", default=[], help="select a variant (repeatable)")
    run.add_argument("--seed", type=int, default=0, help="seed supplied to suite code")
    run.add_argument("--live", action="store_true", help="allow live models in selected variants")
    run.add_argument("--judge-model", help="enable hosted judging with this OpenRouter model")
    run.add_argument("--judge-max-calls", type=int, default=10, help="maximum judge reviews")
    args = parser.parse_args(argv)

    if args.command == "list":
        for id_, layer in LAYERS.items():
            print(f"{id_:<19} {layer.status:<8} {layer.title}")
        return 0

    suite = LAYERS[args.layer].suite
    if suite is None:
        parser.error(f"{args.layer} is planned and has no runnable suite.")
    try:
        dataset = load_dataset(args.dataset, suite)
        if args.command == "validate":
            print(f"{dataset.manifest.id} {dataset.manifest.version}: "
                  f"{len(dataset.cases)} cases, {len(dataset.labels)} labels; valid")
            return 0

        config = (
            JudgeConfig(model=args.judge_model, max_calls=args.judge_max_calls)
            if args.judge_model is not None else None
        )
        directory = _reserve_output(suite.id, args.out)
        try:
            report = run_suite(
                suite, dataset, split=args.split, variant_ids=tuple(args.variant),
                allow_live=args.live, judge_config=config, seed=args.seed, revision=_revision()
            )
            write_report(report, directory)
        except BaseException:
            with suppress(OSError):
                directory.rmdir()
            raise
    except (DatasetError, RunError) as error:
        parser.error(str(error))
    except ValidationError:
        parser.error("Invalid evaluation configuration or a suite returned an invalid result.")
    except OSError:
        parser.error("Could not read the dataset or write to the requested report directory.")

    viewer = directory / HTML_REPORT
    print(f"{report.suite}: {report.status}; reports in {directory}")
    print(f"Browser report: {viewer}")
    if args.open:
        try:
            opened = webbrowser.open(viewer.as_uri())
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            print("Could not open a browser. Open the report file above.", file=sys.stderr)
    return 0 if report.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
