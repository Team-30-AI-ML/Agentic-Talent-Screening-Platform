"""Command line entry point for evaluation v2."""

from __future__ import annotations

import argparse
import subprocess
from contextlib import suppress
from pathlib import Path

from pydantic import ValidationError

from .datasets import DatasetError, load_dataset
from .judge import JudgeConfig
from .registry import LAYERS
from .report import write_report
from .runner import RunError, run_suite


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
    run = commands.add_parser("run", help="evaluate a suite and write reports to a new directory")
    for command in (validate, run):
        command.add_argument("--layer", required=True, choices=LAYERS)
        command.add_argument("--dataset", required=True, type=Path, help="directory with manifest.json")
    run.add_argument("--out", required=True, type=Path)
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
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--out must be a new directory.")
        try:
            report = run_suite(
                suite, dataset, split=args.split, variant_ids=tuple(args.variant),
                allow_live=args.live, judge_config=config, seed=args.seed, revision=_revision()
            )
            write_report(report, args.out)
        except BaseException:
            with suppress(OSError):
                args.out.rmdir()
            raise
    except (DatasetError, RunError) as error:
        parser.error(str(error))
    except ValidationError:
        parser.error("Invalid evaluation configuration or a suite returned an invalid result.")
    except OSError:
        parser.error("Could not read the dataset or write to the requested report directory.")

    print(f"{report.suite}: {report.status}; reports in {args.out}")
    return 0 if report.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
