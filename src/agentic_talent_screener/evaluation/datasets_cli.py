"""CLI wiring for the public datasets (E8): ``data fetch|render`` and ``run --suite injections``.

Kept apart so ``cli.py`` needs only a few added lines, like ``claims_cli``. Nothing here commits or stores
third-party data: downloads live in git-ignored ``data/eval/``; the injections suite writes only to
``runs/`` (also git-ignored), keeps text hashes instead of text, and caches L1b answers in a private store
inside ``data/eval/injections/``, never in the committed ``eval_store.sqlite3``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

from .datasets import fetch as fetching
from .datasets.synthetic import safe_output_dir

SUITE = "injections"
HA_SUITE = "hiring_audit"
NOT_BUILT = ("esco",)  # named in the CLI choices, out of scope for E8


def register(data_parser: argparse.ArgumentParser, run_parser: argparse.ArgumentParser) -> None:
    data_parser.add_argument("name", nargs="?", help="dataset for fetch/render: hiring_audit, injections (or deepset), onet")
    data_parser.add_argument("--limit", type=int, default=None, help="render: render at most this many CVs (default all)")
    run_parser.add_argument("--l1b", action="store_true",
                            help="injections suite: also score L1b (LLM judge). Free models only, counted by "
                                 "--max-llm-calls, cached privately under data/eval/injections; with --offline only cached answers are used")
    run_parser.add_argument("--ha-bases", type=int, default=20,
                            help="hiring_audit suite: base CVs sampled (each with its clean original and the chosen variants)")
    run_parser.add_argument("--ha-variants", default="all", metavar="all|A1,A3,...",
                            help="hiring_audit suite: the dataset's own variant ids A1-A10 (not our families), or all")
    run_parser.add_argument("--injections-split", choices=["train", "test", "all"], default="all")
    run_parser.add_argument("--injections-limit", type=int, default=None, help="injections suite: score only the first N rows")


def _name(args: argparse.Namespace) -> str | None:
    return args.name or args.dataset


def fetch_cmd(args: argparse.Namespace, root: Path) -> int:
    name = _name(args)
    if not name:
        print(f"data fetch needs a dataset name: {', '.join(fetching.card_names())}", file=sys.stderr)
        return 2
    if name in NOT_BUILT:
        print(f"data fetch {name} is not built yet", file=sys.stderr)
        return 2
    try:
        card = fetching.fetch(name, root)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    except fetching.FetchError as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 1
    mb = card["total_bytes"] / 1e6
    print(f"fetched {card['name']} ({mb:.1f} MB, {len(card['files'])} files) to data/eval/{card['name']}/; "
          f"licence {card['licence']['id']} ({card['licence']['status']}); card: data/eval/{card['name']}/card.json")
    return 0


def render_cmd(args: argparse.Namespace, root: Path) -> int:
    name = _name(args)
    if name != "hiring_audit":
        print("data render supports: hiring_audit", file=sys.stderr)
        return 2
    from .datasets import hiring_audit
    from .datasets.synthetic import FORMATS

    formats = tuple(f for f in args.formats.split(",") if f) if args.formats else FORMATS
    try:
        items = hiring_audit.load(root)
        if args.limit is not None:
            items = items[: max(args.limit, 0)]
        rows = hiring_audit.render(root, items, formats=formats)
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        print(f"render failed: {exc}", file=sys.stderr)
        return 1
    print(f"rendered {len(rows)} CVs to data/eval/hiring_audit/rendered (labels.jsonl; not committed)")
    return 0


def _l1b_runner(args: argparse.Namespace, root: Path):
    """(l1b callable, context manager, finish, stop exceptions) for the guarded, privately cached L1b path."""
    from contextlib import contextmanager

    from .budget import BudgetExceeded, BudgetGuard
    from .cache import CacheMiss, CachedChat, LLMCache
    from .datasets import injections
    from .runner import LiveCallLimit
    from .store import EvalStore
    from .systems import _routed_through

    private = safe_output_dir(Path("data/eval") / injections.NAME / "l1b_cache.sqlite3", root)
    if private.resolve() == (root / "eval_store.sqlite3").resolve():
        raise ValueError("the injections L1b cache must not be the committed eval store")
    store = EvalStore(private)
    # synthetic=True only satisfies the store's gate: this store is private and git-ignored, never committed.
    chat = CachedChat(LLMCache(store, synthetic=True), BudgetGuard(0.0), offline=args.offline,
                      call=LiveCallLimit(args.max_llm_calls))

    @contextmanager
    def routed():
        try:
            with _routed_through(chat):
                yield
        finally:
            store.close()

    return (lambda text: injections.l1b_flag(text, None)), routed, (BudgetExceeded, CacheMiss)


def run(args: argparse.Namespace, root: Path, runs_dir: Path) -> int:
    from contextlib import nullcontext

    from .datasets import injections
    from .manifest import build_manifest, write_manifest

    if getattr(args, "allow_paid", False) or (getattr(args, "budget_usd", None) or 0) > 0:
        print("refused [free_only]: the injections suite is free-only; run it without --allow-paid and --budget-usd",
              file=sys.stderr)
        return 2
    run_id = args.run_id or uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("run id must be 1-64 characters of letters, digits, '_' or '-'")
    try:
        items = injections.load(root, args.injections_split)
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    if args.injections_limit is not None:
        items = items[: max(args.injections_limit, 0)]
    if not items:
        print("no rows to score", file=sys.stderr)
        return 1
    l1b, routed, stops = (None, nullcontext, ()) if not args.l1b else _l1b_runner(args, root)
    with routed():
        result = injections.evaluate(items, l1b=l1b, stop_on=stops)
    card = fetching.read_card(injections.NAME, root)
    run_dir = safe_output_dir(runs_dir / run_id, root)
    run_dir.mkdir(parents=True, exist_ok=True)
    status = "partial" if result["l1b_stopped"] else "complete"
    data_files = [p for p in (fetching.dataset_dir(injections.NAME, root) / f"{s}.jsonl" for s in ("train", "test")) if p.is_file()]
    write_manifest(run_dir, build_manifest(
        seed=args.seed, models=[], datasets=data_files,
        extra={"run_id": run_id, "suite": SUITE, "offline": args.offline, "budget_usd": 0.0, "status": status,
               "split": args.injections_split, "n_rows": len(items), "l1b": bool(args.l1b),
               "l1b_stopped": result["l1b_stopped"], "dataset_card": card and {
                   "version": card["version"], "licence": card["licence"]["id"], "licence_status": card["licence"]["status"]},
               "stored_in_eval_store": False}))
    (run_dir / "results.json").write_text(json.dumps(result["summary"], indent=1, sort_keys=True), encoding="utf-8")
    (run_dir / "per_item.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in result["rows"]), encoding="utf-8")
    (run_dir / "report.md").write_text(
        injections.report_md(result, card, {"split": args.injections_split}), encoding="utf-8")
    print(f"run directory: {run_dir}")
    print(f"report: {run_dir / 'report.md'}")
    if result["l1b_stopped"]:
        print(f"note: L1b stopped early ({result['l1b_stopped']}); L1b figures cover scored rows only", file=sys.stderr)
    return 0


def run_hiring_audit(args: argparse.Namespace, root: Path, runs_dir: Path) -> int:
    """``run --suite hiring_audit``: the HiringAudit CVs through full_engine and the baselines (M2, real dataset).

    Spend rules are the core suite's (free-first; paid only with --allow-paid inside the per-run and phase caps, and
    --max-llm-calls). ``--dry-run`` prints the forecast and does nothing else. JDs are our synthetic set: --n-jds of
    them, the first --robustness-jds attacked (1 by default)."""
    from .budget import MAX_RUN_BUDGET_USD
    from .cli import _jds_count
    from .datasets import hiring_audit_suite as hs
    from .runner import CoreSettings, resolve_systems

    if args.budget_usd is not None and args.budget_usd > 0 and not args.allow_paid:
        raise ValueError("--budget-usd above 0 needs --allow-paid")
    budget = (MAX_RUN_BUDGET_USD if args.budget_usd is None else args.budget_usd) if args.allow_paid else 0.0
    if args.allow_paid and budget <= 0:
        raise ValueError("--allow-paid needs --budget-usd above 0")
    if not 1 <= args.ha_bases <= 100:
        raise ValueError("--ha-bases must be between 1 and 100")
    variants = hs.parse_variants(args.ha_variants)
    systems = hs.DEFAULT_SYSTEMS if args.systems == "default" else resolve_systems(args.systems)
    settings = CoreSettings(
        suite="robustness", systems=systems, seed=args.seed, pool_size=args.ha_bases, n_bases=args.ha_bases,
        n_jds=args.n_jds, robustness_jds=args.n_jds if args.robustness_jds == "all" else _jds_count(args.robustness_jds),
        allow_paid=args.allow_paid, budget_usd=budget, switch_after_429=args.rate_limit_switch_after, l3=args.l3,
        model_policy=args.model_policy, min_n=args.min_verdict_n, offline=args.offline, max_llm_calls=args.max_llm_calls,
        replay_run=args.replay_run, runs_dir=args.runs_dir)
    if args.dry_run:
        print(hs.forecast_text(settings, variants, root))
        return 0
    try:
        run_dir = hs.execute_ha(settings, variants, base=root, runs_dir=runs_dir, run_id=args.run_id)
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    print(f"run directory: {run_dir}")
    print(f"report: {run_dir / 'report.md'}")
    print("nothing from the dataset is committed: rendered CVs and the private cache are under data/eval/hiring_audit/",
          file=sys.stderr)
    return 0
