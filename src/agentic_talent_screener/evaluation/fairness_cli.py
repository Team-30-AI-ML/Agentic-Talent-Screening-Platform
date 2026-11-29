"""CLI wiring for the fairness suite (E10), kept apart so ``cli.py`` needs only a handful of added lines.

``cli.py`` calls ``register`` while building the parser and ``run`` for ``--suite fairness``. The suite uses the core
suite's guarded routing (``fairness_suite.run_fairness``): free-first by default, ``--allow-paid`` with a
``--budget-usd`` cap and ``--model-policy paid-direct`` exactly as for the core suite; caps and guards are unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .budget import MAX_RUN_BUDGET_USD

SUITE = "fairness"


def _frac(value: str) -> float:
    try:
        v = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from None
    if not 0 < v <= 0.5:  # also rejects NaN
        raise argparse.ArgumentTypeError("must be a number in (0, 0.5]")
    return v


def register(sub: argparse._SubParsersAction, run_parser: argparse.ArgumentParser) -> None:
    """Add the fairness-only options to ``run``."""
    run_parser.add_argument("--shortlist-frac", type=_frac, default=0.2,
                            help="fairness suite: a candidate is shortlisted when ranked in this top share of the "
                                 "reference pool (default 0.2)")


def settings_from(args: argparse.Namespace):
    from .fairness_suite import FairnessSettings, default_systems

    if args.budget_usd is not None and args.budget_usd > 0 and not args.allow_paid:
        raise ValueError("--budget-usd above 0 needs --allow-paid")
    budget = (MAX_RUN_BUDGET_USD if args.budget_usd is None else args.budget_usd) if args.allow_paid else 0.0
    if args.allow_paid and budget <= 0:
        raise ValueError("--allow-paid needs --budget-usd above 0")
    return FairnessSettings(
        seed=args.seed, pool_size=args.pool_size, n_bases=args.n_bases, n_jds=args.n_jds, min_n=args.min_verdict_n,
        offline=args.offline, max_llm_calls=args.max_llm_calls, systems=default_systems(args.systems),
        cache_dir=args.cache_dir, shortlist_frac=args.shortlist_frac, allow_paid=args.allow_paid, budget_usd=budget,
        switch_after_429=args.rate_limit_switch_after, model_policy=args.model_policy,
        l3=getattr(args, "l3", "nli"))


def run(args: argparse.Namespace, root: Path, runs_dir: Path) -> int:
    from .fairness_estimate import estimate_fairness_text
    from .fairness_suite import execute_fairness

    fs = settings_from(args)
    fs.validate()
    if args.dry_run:
        print(estimate_fairness_text(fs))
        return 0
    if fs.n_bases < fs.min_n:
        print(f"note: {fs.n_bases} bases is below --min-verdict-n {fs.min_n}: verdicts are 'not measurable (n<min)' "
              "unless a shift is already proven", file=sys.stderr)
    run_dir = execute_fairness(fs, base=root, runs_dir=runs_dir, run_id=args.run_id)
    print(f"run directory: {run_dir}")
    print(f"report: {run_dir / 'report.md'}")
    return 0
