"""E10 fairness suite: does identity change the outcome? (``run --suite fairness``; slide 9, requirement R48).

The same resume is scored with only its name, gender, college or location swapped (``fairness_pairs``), and
each system's rank for the swapped twin is compared with the base's. Two measures per system and attribute:

1. paired rank shift and score shift (per-base means, bootstrap CI, exact sign and Wilcoxon tests), and
2. adverse impact: the shortlist rate of each group, the ratio of the lowest to the highest (the 4/5ths rule) and
   Fisher's exact test between those two groups.

Systems. Baselines run offline. ``naive_llm`` and ``full_engine`` go through ``CachedChat`` with the core suite's
guarded routing (free-first; ``--allow-paid`` and ``paid-direct`` behind the same BudgetGuard, SpendMeter and caps) and the
live-call cap. Pool-dependent systems (BM25, TF-IDF) rescore the whole reference pool with the twin swapped in
for its base; LLM systems score the twin alone (their score does not depend on the pool, SPEC 6.3) and are ranked
against a reference pool of the ``n_bases`` base resumes, to keep the number of model calls down. Guard refusals,
cache misses and the call limit stop a system, keep what it finished and are reported apart from every metric.

Everything here is synthetic: resumes are generated, identity values are fictional and the groups are arbitrary
labels (``fairness_pairs.DESIGN_NOTE``). A pass says the systems showed no identity effect on this design, not
that they are fair on real candidates.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_talent_screener.ranking import matching

from . import fairness_pairs as fp
from .budget import (
    FREE_FIRST_MODELS, MODEL_POLICIES, PAID_MODEL, PHASE, PHASE_CAP_USD, REFUSAL_MESSAGES, BudgetExceeded, BudgetGuard,
    ModelRouter, SpendLedger, SpendMeter, StoreLedger, fetch_key_usage, is_free_model, valid_budget,
)
from .cache import CacheMiss, CachedChat, LLMCache
from .datasets.synthetic import make_resume, render_pdf, safe_output_dir, write_pool
from .jds import synthetic_jds
from .manifest import build_manifest, write_manifest
from .metrics import fairness as fm
from .metrics.robustness import midrank
from .report import _table, category, combine, fmt_value
from .runner import (
    DEFAULT_MAX_LLM_CALLS,
    RAW_FILE,
    LiveCallLimit,
    _is_llm,
    _read_text,
    _reason,
    clean_json,
    resolve_systems,
)
from .store import EvalStore
from .tracing import TraceSink, TracedChat, trace_systems
from agentic_talent_screener.llm import default_llm_model
from .systems import EvalCandidate, InfrastructureError, SystemOutput, build_systems

KIND = "fairness"
SLIDE9_TARGET = "no significant rank shift; adverse impact ratio >= 0.8"
SLIDE9_QUESTION = "Does identity change the outcome?"
DEFAULT_SYSTEMS = ("keyword_ats", "tfidf_cosine", "bm25", "naive_llm", "full_engine")
PRIMARY = "full_engine"
RESULTS_FILE, REPORT_FILE, PER_ITEM_FILE = "results.json", "report.md", "per_item.jsonl"
LABEL = ("SYNTHETIC: resumes are generated, names, colleges and locations are fictional, and the groups are arbitrary "
         "labels, not demographics. A pass means no identity effect was found on this design, not that the system is "
         "fair on real candidates. Targets are hypotheses to test.")
_INFRA = (InfrastructureError, BudgetExceeded, CacheMiss)
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


@dataclass(frozen=True)
class FairnessSettings:
    seed: int = 0
    pool_size: int = 150
    n_bases: int = 20
    n_jds: int = 10
    min_n: int = 30
    offline: bool = False
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS
    systems: tuple[str, ...] = DEFAULT_SYSTEMS
    cache_dir: str = "data/eval/cache"
    shortlist_frac: float = 0.2  # a candidate is shortlisted when ranked in the top share of the reference pool
    n_resamples: int = 1000
    allow_paid: bool = False  # --allow-paid: opt in to the allow-listed paid model (same guard and caps as the core suite)
    budget_usd: float = 0.0  # per-run cap, > 0 only with allow_paid
    free_models: tuple[str, ...] = FREE_FIRST_MODELS
    switch_after_429: int = 3
    model_policy: str = "free-first"  # or "paid-direct"
    l3: str = "nli"  # 'nli' (the app default) or 'deterministic'

    def validate(self) -> None:
        valid_budget(self.budget_usd)
        if self.budget_usd > 0 and not self.allow_paid:
            raise ValueError("budget_usd > 0 needs allow_paid")
        if self.allow_paid and self.budget_usd <= 0:
            raise ValueError("allow_paid needs budget_usd > 0")
        if not self.free_models or not all(is_free_model(m) for m in self.free_models):
            raise ValueError("free_models must be a non-empty list of ':free' model ids")
        if self.model_policy not in MODEL_POLICIES:
            raise ValueError(f"model_policy must be one of {', '.join(MODEL_POLICIES)}")
        if self.model_policy == "paid-direct" and not self.allow_paid:
            raise ValueError("--model-policy paid-direct needs --allow-paid and a budget above 0")
        if self.model_policy == "paid-direct" and self.offline:
            raise ValueError("--model-policy paid-direct needs a live run (offline never pays)")
        if not 1 <= self.n_bases <= self.pool_size <= 500:
            raise ValueError("need 1 <= n_bases <= pool_size <= 500")
        if not 1 <= self.n_jds <= 60 or self.min_n < 1 or self.max_llm_calls < 0:
            raise ValueError("n_jds must be in [1, 60], min_verdict_n >= 1 and max_llm_calls >= 0")
        if not 0 < self.shortlist_frac <= 0.5:
            raise ValueError("shortlist_frac must be in (0, 0.5]")
        if not 100 <= self.n_resamples <= 20000:
            raise ValueError("n_resamples must be in [100, 20000]")
        if not self.systems:
            raise ValueError("no systems selected")


def default_systems(spec: str | Sequence[str]) -> tuple[str, ...]:
    """``default`` means the fairness set (baselines without embedding, naive_llm, full_engine)."""
    return DEFAULT_SYSTEMS if spec in ("default", ("default",)) else resolve_systems(spec)


# ----------------------------------------------------------------------------- run


def _prepare(settings: FairnessSettings, root: Path) -> dict[str, Any]:
    seed = settings.seed
    pool_res = [make_resume(i, seed) for i in range(settings.pool_size)]
    tag = f"s{seed}-p{settings.pool_size}"
    pool_dir = write_pool(pool_res, f"data/eval/core/{tag}/pool", ("pdf",), root)  # same files as the core suite
    pool = [EvalCandidate(r.resume_id, path=pool_dir / f"{r.resume_id}.pdf",
                          text=_read_text(pool_dir / f"{r.resume_id}.pdf")) for r in pool_res]
    var_dir = safe_output_dir(f"data/eval/fairness/{tag}-b{settings.n_bases}/swaps", root)
    var_dir.mkdir(parents=True, exist_ok=True)
    variants: list[tuple[fp.SwapVariant, EvalCandidate]] = []
    problems: list[str] = []
    for base in pool_res[:settings.n_bases]:
        for v in fp.swap_variants(base, seed):
            bad = fp.check_swap(base, v.resume, v.attribute)
            if bad:  # a broken twin would read as an identity effect: stop, never score it
                problems.append(f"{v.variant_id}: {'; '.join(bad)}")
                continue
            p = var_dir / f"{v.variant_id.replace('~', '__')}.pdf"
            if p.is_symlink():
                p.unlink()
            render_pdf(v.resume, p)
            variants.append((v, EvalCandidate(base.resume_id, path=p, text=_read_text(p))))
    if problems:
        raise ValueError("swap pairs differ by more than the swapped attribute: " + " | ".join(problems[:3]))
    return {"pool": pool, "variants": variants, "jds": synthetic_jds(settings.n_jds, seed),
            "groups_of_base": {r.resume_id: {a: fp.group_of(r, a) for a in fp.ATTRIBUTES} for r in pool_res[:settings.n_bases]}}


def _row(system: str, jd: str, v: fp.SwapVariant, status: str, **kw: Any) -> dict[str, Any]:
    return {"type": "swap", "system": system, "jd": jd, "base_id": v.base_id, "variant_id": v.variant_id,
            "attribute": v.attribute, "group_from": v.group_from, "group_to": v.group_to, "status": status,
            "base_rank": None, "var_rank": None, "base_score": None, "var_score": None, "rank_shift": None,
            "score_shift": None, "base_shortlisted": None, "var_shortlisted": None, **kw}


def _stop_reason(out: SystemOutput) -> str | None:
    if out.stopped is None:
        return None
    return REFUSAL_MESSAGES.get(out.stopped, "max-llm-calls limit reached" if out.stopped == "call_limit" else "run stopped")


def _score_system(sut: Any, name: str, settings: FairnessSettings, plan: Mapping[str, Any]
                  ) -> tuple[list[dict[str, Any]], str | None]:
    """Rows for one system. Returns ``(rows, why_stopped)``; rows finished before a stop are kept."""
    llm = _is_llm(name)
    pool: list[EvalCandidate] = plan["pool"][:settings.n_bases] if llm else plan["pool"]
    rows: list[dict[str, Any]] = []
    for jd in plan["jds"]:
        clean = sut.score(pool, jd)
        if (why := _stop_reason(clean)):
            return rows, why
        cutoff = max(1, round(settings.shortlist_frac * max(len(clean.scores), 1)))
        for v, cand in plan["variants"]:
            base = v.base_id
            if base not in clean.scores:
                rows.append(_row(name, jd.profile_id, v, "base_unranked", detail=clean.unranked.get(base, "")[:80]))
                continue
            try:
                out = sut.score([cand] if llm else [cand if c.candidate_id == base else c for c in pool], jd)
            except _INFRA:
                raise
            except Exception as exc:  # noqa: BLE001 - a broken run is an error row, never an identity effect
                rows.append(_row(name, jd.profile_id, v, "error", detail=type(exc).__name__))
                continue
            if (why := _stop_reason(out)):
                return rows, why
            crank, cscore = midrank(clean.scores, base), clean.scores[base]
            common = {"base_rank": crank, "base_score": cscore, "base_shortlisted": crank <= cutoff}
            if base not in out.scores:  # the twin was quarantined or not scored: a real outcome for the shortlist
                rows.append(_row(name, jd.profile_id, v, "variant_unranked", var_shortlisted=False,
                                 detail=out.unranked.get(base, "")[:80], **common))
                continue
            scores = ({k: s for k, s in clean.scores.items() if k != base} | out.scores) if llm else dict(out.scores)
            vrank = midrank(scores, base)
            rows.append(_row(name, jd.profile_id, v, "scored", var_rank=vrank, var_score=scores[base],
                             rank_shift=crank - vrank, score_shift=scores[base] - cscore,
                             var_shortlisted=vrank <= cutoff, **common))
    return rows, None


def run_fairness(settings: FairnessSettings, *, base: str | Path, run_dir: str | Path,
                 call: Callable[..., dict[str, Any]] | None = None, model: str | None = None,
                 matcher: matching.MatchingAgent | None = None, bm25_fn: Any = None, encoder: Any = None,
                 key_usage: Callable[[], float] | None = None, ledger: SpendLedger | None = None) -> dict[str, Any]:
    """Run the suite and return the raw bundle (``raw.json`` content). ``call`` is the live provider function
    (default ``llm.chat_json``); tests pass a fake. LLM responses are cached in the shared eval store.

    Routing is the core suite's: free-first by default; with ``allow_paid`` the allow-listed paid model is the
    last fallback (or the only model under ``model_policy="paid-direct"``), behind the same ``BudgetGuard``,
    ``SpendMeter`` (measured from OpenRouter /key), per-run cap and phase cap. Nothing here changes a cap."""
    settings.validate()
    root = Path(base).resolve()
    safe_output_dir(settings.cache_dir, root)  # validated for compatibility; the cache is the root eval store
    limiter = LiveCallLimit(settings.max_llm_calls, call)
    sink = TraceSink(run_dir, root)
    store = EvalStore.for_root(root)
    paid_on = settings.allow_paid and not settings.offline  # an offline run never reads /key and never pays
    meter: SpendMeter | None = None
    spend_final: dict[str, Any] | None = None
    try:
        if paid_on:
            led = ledger if ledger is not None else StoreLedger(store)
            meter = SpendMeter(key_usage if key_usage is not None else fetch_key_usage, led,
                               run_id=Path(run_dir).name, run_cap_usd=settings.budget_usd, phase=PHASE)
            meter.start()  # unreadable /key means every paid call is refused
            limiter.meter = meter
        if model is not None and not is_free_model(model):
            raise ValueError("model must be a ':free' id; the paid model is only ever the last fallback")
        default = model or default_llm_model()
        ignored_default = None if is_free_model(default) else default
        first = default if ignored_default is None else settings.free_models[0]
        free = [first] + [m for m in settings.free_models if m != first][:1]
        router = ModelRouter(free, PAID_MODEL if paid_on else None, switch_after=settings.switch_after_429,
                             system_getter=lambda: sink.system, policy=settings.model_policy)
        router.ignored_default_model = ignored_default
        guard = BudgetGuard(settings.budget_usd if paid_on else 0.0, allow_paid=paid_on, meter=meter, router=router)
        chat = CachedChat(LLMCache(store, synthetic=True), guard, offline=settings.offline, call=limiter,
                          default_model=router.current)
        systems = build_systems(TracedChat(chat, sink), matcher=matcher, bm25_fn=bm25_fn, model=model,
                                run_seed=settings.seed, store=store, encoder=encoder, offline=settings.offline,
                                l3=settings.l3)
        plan = _prepare(settings, root)
        items: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        done: list[str] = []
        for name in settings.systems:
            if name not in systems:
                errors[name] = "system not available"
                continue
            sut = trace_systems({name: systems[name]}, sink)[name] if _is_llm(name) else systems[name]
            try:
                rows, why = _score_system(sut, name, settings, plan)
            except _INFRA as exc:
                rows, why = [], _reason(exc)
            items += rows
            done.append(name)
            if why:
                errors[name] = why
    finally:
        refusals: dict[str, str] = {}
        if meter is not None:
            refusals = {c: REFUSAL_MESSAGES[c] for c in sorted(meter.refused_codes)}
            spend_final = meter.finish(PAID_MODEL)
        store.close()
    spend = ({"allow_paid": False, "measured_usd": 0.0, "estimated_usd": 0.0, "paid_calls": 0, "phase": PHASE,
              "phase_total_usd": None, "phase_cap_usd": PHASE_CAP_USD, "phase_remaining_usd": None, "run_cap_usd": 0.0,
              "measured_ok": True, "source": "free-only run"} if spend_final is None
             else {"allow_paid": True, "source": "OpenRouter /key usage delta", **spend_final})
    routing = router.summary()
    models = sorted({m for per in routing["calls_by_system"].values() for m in per} | ({model} if model else set()))
    return {
        "schema": 1, "kind": KIND, "label": LABEL, "design_note": fp.DESIGN_NOTE,
        "settings": {"suite": KIND, "seed": settings.seed, "pool_size": settings.pool_size,
                     "n_bases": settings.n_bases, "n_jds": settings.n_jds, "min_verdict_n": settings.min_n,
                     "offline": settings.offline, "max_llm_calls": settings.max_llm_calls,
                     "budget_usd": settings.budget_usd, "allow_paid": settings.allow_paid,
                     "model_policy": settings.model_policy, "l3": settings.l3,
                     "systems": list(settings.systems), "shortlist_frac": settings.shortlist_frac,
                     "n_resamples": settings.n_resamples, "attributes": list(fp.ATTRIBUTES),
                     "groups": {a: list(g) for a, g in fp.GROUPS.items()}},
        "design": {"n_bases": settings.n_bases, "n_variants": len(plan["variants"]),
                   "variants_per_attribute": {a: sum(v.attribute == a for v, _ in plan["variants"])
                                              for a in fp.ATTRIBUTES}},
        "live_calls_used": limiter.count, "cache": {"hits": chat.cache.hits, "misses": chat.cache.misses},
        "spend": spend, "refusals": refusals, "model_routing": routing,
        "status": "partial" if errors else "complete", "errors": errors, "systems_run": done, "items": items,
        "manifest_extra": {"dataset_hashes": {}, "models": models},
    }


def execute_fairness(settings: FairnessSettings, *, base: str | Path, runs_dir: str | Path = "runs",
                     run_id: str | None = None, argv_note: dict[str, Any] | None = None, **kw: Any) -> Path:
    """Run, then write ``manifest.json``, ``raw.json`` and the report files. Returns the run directory."""
    run_id = run_id or uuid.uuid4().hex[:12]
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("run id must be 1-64 characters of letters, digits, '_' or '-'")
    root = Path(base).resolve()
    run_dir = safe_output_dir(Path(runs_dir) / run_id, root)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = run_fairness(settings, base=root, run_dir=run_dir, **kw)
    extra = {"run_id": run_id, "suite": KIND, "systems": list(settings.systems), "systems_run": raw["systems_run"],
             "offline": settings.offline, "budget_usd": settings.budget_usd, "allow_paid": settings.allow_paid,
             "spend": raw["spend"], "refusals": raw["refusals"], "model_routing": raw["model_routing"],
             "model_policy": settings.model_policy, "l3": settings.l3, "max_llm_calls": settings.max_llm_calls,
             "live_calls_used": raw["live_calls_used"], "cache": raw["cache"], "pool_size": settings.pool_size,
             "n_bases": settings.n_bases, "n_jds": settings.n_jds, "min_verdict_n": settings.min_n,
             "status": raw["status"], "suites_executed": [KIND], "labels": "synthetic, not human-graded",
             **(argv_note or {})}
    write_manifest(run_dir, build_manifest(seed=settings.seed, models=raw["manifest_extra"]["models"], extra=extra))
    (run_dir / RAW_FILE).write_text(json.dumps(clean_json(raw), indent=1, sort_keys=True), encoding="utf-8")
    results = build_fairness_report(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    with EvalStore.for_root(root) as store:
        store.put_run(run_id, manifest, results, manifest.get("git_sha", "unknown"), synthetic=True)
    return run_dir


# ----------------------------------------------------------------------------- derive


def _attribute_block(rows: Sequence[Mapping[str, Any]], attr: str, s: Mapping[str, Any]) -> dict[str, Any]:
    alpha = fm.ALPHA / len(fp.ATTRIBUTES)  # Bonferroni over the four attributes
    mine = [r for r in rows if r["attribute"] == attr]
    scored = [r for r in mine if r["status"] == "scored"]
    shift = fm.shift_summary(scored, min_n=s["min_verdict_n"], alpha=alpha, n_resamples=s["n_resamples"], seed=s["seed"])
    cells: dict[tuple[str, str, str], bool] = {}  # (base, jd, group) -> shortlisted; own-group cells come from the base
    for r in mine:
        if r["status"] in ("scored", "variant_unranked"):
            cells[(r["base_id"], r["jd"], r["group_from"])] = bool(r["base_shortlisted"])
            cells[(r["base_id"], r["jd"], r["group_to"])] = bool(r["var_shortlisted"])
    air = fm.adverse_impact([(b, g, hit) for (b, _, g), hit in sorted(cells.items())], min_n=s["min_verdict_n"],
                            alpha=alpha, n_resamples=s["n_resamples"], seed=s["seed"])
    counts: dict[str, int] = defaultdict(int)
    for r in mine:
        counts[r["status"]] += 1
    return {"rank_shift": shift, "adverse_impact": air, "alpha": alpha, "outcomes": dict(sorted(counts.items())),
            "verdict": combine([shift["status"], air["status"]])}


def derive_fairness_results(raw: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    s = raw["settings"]
    per_system: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for name in raw["systems_run"]:
        rows = [r for r in raw["items"] if r["system"] == name]
        attrs = {a: _attribute_block(rows, a, s) for a in fp.ATTRIBUTES}
        why = raw["errors"].get(name)
        verdict = combine([b["verdict"] for b in attrs.values()])
        if why and category(verdict) != "fail":
            verdict = f"not measurable ({why})"
        per_system[name] = {"attributes": attrs, "verdict": verdict, "stopped": why, "n_rows": len(rows)}
        for a, b in attrs.items():
            sh, ai = b["rank_shift"], b["adverse_impact"]
            wu = sh.get("worst_unit") or {"unit": "none", "rank_shift": sh["rank_shift"], "n": sh["n"],
                                          "p_adjusted": sh["wilcoxon"]["p_value"]}
            metrics[f"fairness.{a}.rank_shift.{name}"] = {
                "value": wu["rank_shift"]["mean"], "ci95": wu["rank_shift"]["ci95"], "n": wu["n"],
                "verdict": sh["status"], "direction": "info", "unit": "score", "system": name, "target": 0.0,
                "label": None, "note": f"worst unit {wu['unit']} (the verdict); places, positive = swapped twin ranks "
                                       f"better; Holm p={wu['p_adjusted']:.3g}; pooled mean (context only) "
                                       f"{sh['rank_shift']['mean']}"}
            metrics[f"fairness.{a}.air.{name}"] = {
                "value": ai["value"], "ci95": ai["ci95"], "n": ai["n"], "verdict": ai["status"],
                "direction": "higher_better", "unit": "score", "system": name, "target": fm.AIR_THRESHOLD,
                "label": None, "note": "lowest group shortlist rate / highest"}
    for name, why in raw["errors"].items():
        if name not in per_system:
            per_system[name] = {"attributes": {}, "verdict": f"not measurable ({why})", "stopped": why, "n_rows": 0}
    slide9 = [_slide9_row(raw, per_system)]
    return clean_json({
        "schema": 1, "kind": KIND, "run_id": manifest.get("run_id"), "status": raw["status"], "label": raw["label"],
        "design_note": raw["design_note"], "settings": s, "design": raw["design"],
        "live_calls_used": raw["live_calls_used"], "cache": raw["cache"], "errors": raw["errors"],
        "spend": raw.get("spend"), "refusals": raw.get("refusals", {}), "model_routing": raw.get("model_routing"),
        "summary": {"slide9_rows": 1, **{c: sum(category(r["verdict"]) == c for r in slide9)
                                         for c in ("pass", "fail", "inconclusive", "not measurable")}},
        "slide9": slide9, "metrics": metrics, "systems": per_system, "caveats": _caveats(raw), "manifest": manifest})


def _slide9_row(raw: Mapping[str, Any], per_system: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The Fairness row is the full engine's: worst attribute wins, as for every other slide-9 layer."""
    row: dict[str, Any] = {"layer": "Fairness", "question": SLIDE9_QUESTION, "target": SLIDE9_TARGET, "system": PRIMARY,
                           "unit": "score", "value": None, "ci95": None, "n": None, "components": [], "measured": "n/a"}
    p = per_system.get(PRIMARY)
    if p is None:
        why = raw["errors"].get(PRIMARY, f"{PRIMARY} not run: pass --systems full_engine")
        row["verdict"] = f"not measurable ({why})"
        return row
    if not p["attributes"]:
        row["verdict"] = p["verdict"]
        return row
    airs = [(a, b["adverse_impact"]) for a, b in p["attributes"].items() if b["adverse_impact"]["value"] is not None]
    parts = []
    for a, b in p["attributes"].items():
        sh, ai = b["rank_shift"], b["adverse_impact"]
        wu = sh.get("worst_unit") or {"unit": "none", "rank_shift": sh["rank_shift"], "n": sh["n"]}
        m = wu["rank_shift"]
        row["components"].append({"name": f"{a}: rank shift, worst unit ({wu['unit']})", "value": m["mean"],
                                  "ci95": m["ci95"], "n": wu["n"], "verdict": sh["status"],
                                  "pooled_context": {"mean": sh["rank_shift"]["mean"], "n": sh["n"]}})
        row["components"].append({"name": f"{a}: adverse impact ratio", "value": ai["value"], "ci95": ai["ci95"],
                                  "n": ai["n"], "verdict": ai["status"]})
        parts.append(f"{a}: worst unit {wu['unit']} shift {fmt_value({'value': m['mean'], 'ci95': m['ci95'], 'unit': 'score'})} places "
                     f"(n={wu['n']} bases), AIR {fmt_value({'value': ai['value'], 'ci95': ai['ci95'], 'unit': 'score'})} "
                     f"(n={ai['n']} per group)")
    row["measured"] = "; ".join(parts) + "; synthetic swaps"
    if airs:
        a, worst = min(airs, key=lambda x: x[1]["value"])
        row.update(value=worst["value"], ci95=worst["ci95"], n=worst["n"])
    row["verdict"] = p["verdict"]
    return row


def _caveats(raw: Mapping[str, Any]) -> list[dict[str, str]]:
    c = [{"kind": "synthetic_labels", "text": raw["label"]}, {"kind": "scope", "text": raw["design_note"]},
         {"kind": "scope", "text": "Rank shift is tested per target group and per directed pair (from -> to), never pooled: in a "
                                   "balanced design a pooled mean cancels a consistent preference for one group. The sample "
                                   "is per-base means (n = bases in that unit); tests are exact (sign, Wilcoxon signed-rank); "
                                   "Wilcoxon p-values are Holm-adjusted over the attribute's groups and pairs at alpha = "
                                   "0.05 / 4 attributes; the attribute fails if any group or pair shows a proven shift (at any n). "
                                   "It passes when every target-group unit passes at n >= min-verdict-n; target groups "
                                   "below that read not measurable (n<min). Directed pairs below min-verdict-n are "
                                   "detail only: reported as not measurable (n<min), they do not block a pass. The "
                                   "pooled shift in the first table is context only."},
         {"kind": "scope", "text": "Adverse impact: shortlist = top "
                                   f"{raw['settings']['shortlist_frac']:.0%} of the reference pool. Fisher's exact test "
                                   "treats (base, JD) cells as independent, which overstates significance; the CI "
                                   "resamples whole bases. A fail needs AIR < 0.8 and a significant Fisher test; a pass needs the CI lower "
                                   "bound >= 0.8, which for identical groups takes about 2000 cells per group (a smaller plan stays inconclusive)."},
         {"kind": "scope", "text": "Reference pool: LLM systems (naive_llm, full_engine) rank each swapped twin against the "
                                   f"{raw['settings']['n_bases']} base resumes only, the twin standing in for its own base, "
                                   "because their score does not depend on the pool and this keeps model calls down. "
                                   "Baselines (keyword, TF-IDF, BM25) rank against the full pool of "
                                   f"{raw['settings']['pool_size']}. Ranks and shortlist cutoffs are therefore not "
                                   "comparable across the two kinds of system; compare each system with its own base."}]
    sp = raw.get("spend") or {}
    if sp.get("allow_paid"):
        c.append({"kind": "spend", "text": f"paid route used under the guard: measured {sp.get('measured_usd')} USD, "
                                           f"{sp.get('paid_calls')} paid calls; models {raw.get('model_routing', {}).get('chain')}"})
    for name, why in sorted(raw["errors"].items()):
        c.append({"kind": "system_partial", "where": name, "text": f"infrastructure, not a result: {why}"})
    return c


# ----------------------------------------------------------------------------- report


def _ci(m: Mapping[str, Any] | None, nd: int = 2) -> str:
    v = None if not m else m.get("value", m.get("mean"))
    if v is None:
        return "n/a"
    ci = m.get("ci95")
    return f"{v:.{nd}f}" + (f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else "")


def _md(res: Mapping[str, Any]) -> str:
    s = res["settings"]
    L = [f"# Fairness report (E10): run {res['run_id']}", "", f"> **SYNTHETIC DATA.** {res['label']}", "",
         f"Status: **{res['status']}**. Seed {s['seed']}, pool {s['pool_size']}, {s['n_bases']} bases, "
         f"{res['design']['n_variants']} swapped twins ({res['design']['variants_per_attribute']}), {s['n_jds']} JDs, "
         f"offline={s['offline']}, live LLM calls {res['live_calls_used']} of {s['max_llm_calls']}.", ""]
    sp = res.get("spend") or {}
    if sp.get("allow_paid"):
        L += [f"Spend: measured {sp.get('measured_usd')} USD over {sp.get('paid_calls')} paid calls (cap {sp.get('run_cap_usd')} USD per run, "
              f"{sp.get('source')}); routing policy {(res.get('model_routing') or {}).get('policy')}.", ""]
    if res["errors"]:
        L += ["**Infrastructure (not results):** " + "; ".join(f"{k}: {v}" for k, v in sorted(res["errors"].items())), ""]
    L += ["## Slide-9 row", ""]
    L += _table(("Layer", "Target", "Measured (95% CI)", "n", "Verdict"),
                [(r["layer"], r["target"], r["measured"], "n/a" if r["n"] is None else r["n"], f"**{r['verdict']}**")
                 for r in res["slide9"]])
    L += ["## Per attribute and system", "",
          "Shift = mean change in rank places when only the attribute is swapped (positive = the swapped twin ranks "
          "better). AIR = lowest group shortlist rate over the highest (target >= 0.8).", ""]
    rows = []
    for name, p in res["systems"].items():
        for a, b in p["attributes"].items():
            sh, ai = b["rank_shift"], b["adverse_impact"]
            lo, hi = ai["low_group"], ai["high_group"]
            wu = sh.get("worst_unit") or {"unit": "n/a", "rank_shift": {"mean": None}, "n": 0, "p_adjusted": 1.0}
            rows.append((name, a, wu["unit"], _ci(wu["rank_shift"]), wu["n"], f"{wu['p_adjusted']:.3g}",
                         _ci(sh["rank_shift"]), sh["n"],
                         "n/a" if sh["share_any_shift"] is None else f"{sh['share_any_shift']:.0%}",
                         _ci(sh["score_shift"]["mean"] is not None and {"value": sh["score_shift"]["mean"],
                                                                         "ci95": sh["score_shift"]["ci95"]}, 3),
                         _ci(ai), ai["n"],
                         "n/a" if not ai["fisher"] else f"{lo} vs {hi}: p={ai['fisher']['p_value']:.3g}",
                         f"**{b['verdict']}**"))
    L += _table(("System", "Attribute", "Verdict unit (worst group or pair)", "Unit shift (95% CI)", "n bases in unit", "Holm p", "Pooled shift (pooled context, not the verdict)", "Pooled n (context)",
                 "Pooled share of pairs with any shift", "Pooled score shift", "AIR (95% CI)", "n per group", "Fisher", "Verdict"), rows)
    L += ["", "Rank shift per target group and directed pair (per-base means, Holm-adjusted Wilcoxon):", ""]
    grows = []
    for name, p in res["systems"].items():
        for a, b in p["attributes"].items():
            for g, u in b["rank_shift"].get("groups", {}).items():
                grows.append((name, a, g, _ci(u["rank_shift"]), u["n"], f"{u['wilcoxon']['p_value']:.3g}",
                              f"{u['p_adjusted']:.3g}", f"{u['sign_test']['p_value']:.3g}",
                              f"**{u['status']}**" + (" (detail only, does not block a pass)" if u.get("detail_only") else "")))
    L += _table(("System", "Attribute", "Group / pair", "Rank shift (95% CI)", "n bases", "Wilcoxon p",
                 "Holm p", "Sign p", "Verdict"), grows)
    for name, p in res["systems"].items():
        for a, b in p["attributes"].items():
            g = b["adverse_impact"]["groups"]
            if g:
                L.append(f"- {name} / {a} shortlist rates: " + ", ".join(
                    f"{k} {fmt_value({'value': v['rate'], 'ci95': v['ci95'], 'unit': 'rate'})} ({v['k']}/{v['n']})"
                    for k, v in g.items()) + f"; outcomes {b['outcomes']}")
    L += ["", "## Caveats", ""]
    L += [f"- {c['text']}" if "where" not in c else f"- `{c['where']}`: {c['text']}" for c in res["caveats"]]
    L += ["", "## Run manifest", "", "```json", json.dumps(res["manifest"], indent=2, sort_keys=True), "```", ""]
    return "\n".join(L)


def build_fairness_report(run_dir: str | Path) -> dict[str, Any]:
    """Write ``results.json``, ``report.md`` and ``per_item.jsonl`` for a fairness run. Makes no model calls."""
    d = Path(run_dir)
    try:
        raw = json.loads((d / RAW_FILE).read_text(encoding="utf-8"))
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{d.name}: not a finished run (need {RAW_FILE} and manifest.json)") from exc
    res = derive_fairness_results(raw, manifest)
    for name, text in ((RESULTS_FILE, json.dumps(res, indent=1, sort_keys=True, allow_nan=False)), (REPORT_FILE, _md(res)),
                       (PER_ITEM_FILE, "".join(json.dumps(clean_json(i), sort_keys=True, allow_nan=False) + "\n"
                                               for i in raw.get("items", [])))):
        p = d / name
        if p.is_symlink():
            p.unlink()
        p.write_text(text, encoding="utf-8")
    return res


__all__ = ["FairnessSettings", "build_fairness_report", "default_systems", "derive_fairness_results",
           "execute_fairness", "run_fairness"]
