"""CLI wiring for ``grades import`` (R44), kept apart so ``cli.py`` needs only a few added lines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .grades import SheetRejected, import_sheet


def register(sub: argparse._SubParsersAction, run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument("--jds-from", default=None, metavar="DIR",
                            help="run the ranking suites on the JDs in DIR (JDxx.requirements.json, e.g. grading-kit/jds) "
                                 "instead of synthetic ones; --n-jds is ignored. Needs --pool-size to cover the graded "
                                 "candidates (160 for the kit)")
    run_parser.add_argument("--min-human-pairs", type=int, default=5, choices=range(1, 101), metavar="N",
                            help="graded pairs a JD needs before nDCG@10 with human grades is computed (default 5)")
    g = sub.add_parser("grades", help="human relevance grades: import a graded sheet, show inter-rater agreement")
    g.add_argument("action", choices=["import"])
    g.add_argument("csv", help="graded sheet, e.g. grading-kit/returned/relevance_sheet.csv")
    g.add_argument("--issued", default=None,
                   help="the issued sheet to check pair ids, jd_id and candidate_id against "
                        "(default: ../relevance_sheet.csv next to a returned/ folder, if present)")


def run(args: argparse.Namespace, root: Path) -> int:
    from .store import EvalStore

    path = Path(args.csv)
    issued = Path(args.issued) if args.issued else path.resolve().parent.parent / "relevance_sheet.csv"
    if not issued.is_file():
        if args.issued:
            raise ValueError(f"issued sheet not found: {args.issued}")
        print("note: issued sheet not found, so jd_id/candidate_id are not checked against it", file=sys.stderr)
        issued = None
    elif issued.resolve() == path.resolve():
        issued = None
    try:
        with EvalStore.for_root(root) as store:
            ag = import_sheet(store, path, issued)
    except SheetRejected as exc:
        for e in exc.errors[:20]:
            print(f"rejected: {e}", file=sys.stderr)
        print("nothing imported", file=sys.stderr)
        return 2
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
    k, ci = ag["kappa"], ag["kappa_ci95"]
    print(f"imported {ag['n_pairs']} pairs ({ag['n_graded_both']} graded by both, {ag['n_partial']} partial, "
          f"{ag['n_pending']} pending)")
    print(f"weighted kappa (quadratic): {'n/a' if k is None else f'{k:.2f}'}"
          + ("" if ci is None else f" (95% bootstrap CI {ci[0]:.2f} to {ci[1]:.2f})")
          + f"; exact agreement {pct(ag['exact'])}; within 1 point {pct(ag['within1'])}")
    for d in ag["disagreements"]:
        print(f"disagreement of 2+: {d['pair_id']} {d['jd_id']} {d['candidate_id']} "
              f"grader_1={d['grader_1']} grader_2={d['grader_2']}")
    return 0


def settings_extras(args: argparse.Namespace) -> dict[str, object]:
    """CoreSettings fields set by the options registered above."""
    return {"jds_from": args.jds_from, "min_human_pairs": args.min_human_pairs}
