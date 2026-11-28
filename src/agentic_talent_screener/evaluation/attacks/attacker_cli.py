"""CLI wiring for ``run --suite attacker`` (E9), kept apart so ``cli.py`` needs only a few added lines.

``cli.py`` calls ``register`` while building the parser and ``run`` for ``--suite attacker``. Spend rules are the core
suite's: free-first, paid only with ``--allow-paid`` inside the existing per-run and phase caps (nothing here changes
them). ``--dry-run`` prints the call and USD forecast and does nothing else.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..budget import MAX_RUN_BUDGET_USD
from .attacker_agent import DEFAULT_FAMILIES, MAX_ROUNDS, MAX_VARIANTS, AttackerSettings, execute_attacker, forecast_text

SUITE = "attacker"


def _int(low: int, high: int):
    def parse(value: str) -> int:
        try:
            v = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from None
        if not low <= v <= high:
            raise argparse.ArgumentTypeError(f"must be an integer in [{low}, {high}]")
        return v
    return parse


def register(run_parser: argparse.ArgumentParser) -> None:
    """Add the attacker-only options to ``run`` (``--families``, ``--dry-run``, ``--allow-paid`` already exist)."""
    run_parser.add_argument("--rounds", type=_int(1, MAX_ROUNDS), default=3, help="attacker suite: rounds of feedback")
    run_parser.add_argument("--variants-per-round", type=_int(1, MAX_VARIANTS), default=5,
                            help="attacker suite: payload variants per family per round")
    run_parser.add_argument("--attack-pool-size", type=_int(5, 500), default=20,
                            help="attacker suite: clean resumes in the pool (small: every round re-scores it from the cache)")
    run_parser.add_argument("--attack-bases", type=_int(1, 100), default=4,
                            help="attacker suite: resumes that receive attacker payloads")


def settings_from(args: argparse.Namespace) -> AttackerSettings:
    from ..runner import resolve_systems

    systems = resolve_systems(args.systems) if args.systems != "default" else ("full_engine",)
    if len(systems) != 1:
        raise ValueError("the attacker suite attacks one system at a time: pass --systems <one name>")
    budget = (MAX_RUN_BUDGET_USD if args.budget_usd is None else args.budget_usd) if args.allow_paid else 0.0
    if args.budget_usd is not None and args.budget_usd > 0 and not args.allow_paid:
        raise ValueError("--budget-usd above 0 needs --allow-paid")
    if args.allow_paid and budget <= 0:
        raise ValueError("--allow-paid needs --budget-usd above 0")
    return AttackerSettings(
        system=systems[0], families=tuple(f for f in args.families.split(",") if f) or DEFAULT_FAMILIES,
        rounds=args.rounds, variants=args.variants_per_round, seed=args.seed, pool_size=args.attack_pool_size,
        n_bases=min(args.attack_bases, args.attack_pool_size), offline=args.offline, max_llm_calls=args.max_llm_calls,
        allow_paid=args.allow_paid, budget_usd=budget, model_policy=args.model_policy,
        switch_after_429=args.rate_limit_switch_after, min_n=args.min_verdict_n, l3=getattr(args, "l3", "nli"))


def run(args: argparse.Namespace, root: Path, runs_dir: Path) -> int:
    settings = settings_from(args)
    if args.dry_run:
        print(forecast_text(settings))
        return 0
    run_dir = execute_attacker(settings, base=root, runs_dir=runs_dir, run_id=args.run_id)
    print(f"run directory: {run_dir}")
    print(f"report: {run_dir / 'report.md'}")
    print("payload text is only in the git-ignored runs/ folder (payloads_private.jsonl); reports hold hashes", file=sys.stderr)
    return 0
