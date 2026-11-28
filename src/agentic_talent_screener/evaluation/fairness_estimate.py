"""Dry-run forecast for the fairness suite (``run --suite fairness --dry-run``): calls and USD, no model call, no files.

Same basis as the core suite's ``cli.estimate_text``: its per-stage token bounds and prices, the cap's worst-case
formula and the same headroom. Every cached answer is ignored (a resumed run costs less).

Unit sizes use the REAL groups of the bases the run will use (``fp.group_of`` on ``make_resume(i, seed)``), not an
equal split: a target group's n is the number of bases outside it, a directed pair's n is the number of bases in its
source group. They assume every swap is scored; unranked documents in a live run make the real n smaller."""

from __future__ import annotations

import math
from collections import Counter

from . import fairness_pairs as fp
from .budget import (
    HOLD_PER_CALL_MAX_USD, HOLDBACK_CALLS, PAID_MODEL, PAID_PRICES_USD_PER_TOKEN, PHASE_CAP_USD, worst_case_usd,
)
from .datasets.synthetic import make_resume
from .runner import _is_llm

MATCH_SHARE_FAIRNESS = 1.0  # swapped twins are clean resumes: nearly every document reaches the matcher
SEARCH_LIMIT = 500  # the run's own cap on --n-bases


def group_counts(seed: int, n_bases: int) -> dict[str, dict[str, int]]:
    """Bases per group, per attribute, for the first ``n_bases`` resumes of ``seed`` (the bases a run would use)."""
    bases = [make_resume(i, seed) for i in range(n_bases)]
    return {a: {g: n for g, n in sorted(Counter(fp.group_of(r, a) for r in bases).items())} for a in fp.ATTRIBUTES}


def unit_sizes(attribute: str, counts: dict[str, int], n_bases: int) -> tuple[int, int]:
    """(smallest target-group n, smallest directed-pair n) for one attribute. A group missing from the bases counts 0."""
    per = {g: counts.get(g, 0) for g in fp.GROUPS[attribute]}
    return min(n_bases - c for c in per.values()), min(per.values())


def min_bases_for_pass(seed: int, min_n: int, limit: int = SEARCH_LIMIT) -> int | None:
    """Smallest number of bases at which every attribute's smallest target-group n reaches ``min_n`` (so every
    attribute can pass), or None within ``limit``. Walks the bases once, keeping running group counts."""
    running = {a: Counter() for a in fp.ATTRIBUTES}
    for i in range(limit):
        r = make_resume(i, seed)
        for a in fp.ATTRIBUTES:
            running[a][fp.group_of(r, a)] += 1
        n = i + 1
        if all(n - max(running[a].values()) >= min_n for a in fp.ATTRIBUTES):
            return n
    return None


def _cost(settings, n_bases: int) -> dict:
    from .cli import (L2_CALLS_PER_DOC, STAGE_EXPECTED_OUT_TOKENS, STAGE_MAX_TOKENS, nli_calls_per_doc, stage_bytes)

    n_var = len(fp.ATTRIBUTES) * 2  # two other groups per attribute
    pool = [make_resume(i, settings.seed) for i in range(min(n_bases, settings.pool_size))]
    docs = n_bases * (1 + n_var)  # LLM systems score the bases and every twin; intake is cached across JDs
    doc_bytes = sum(len(r.to_text().encode("utf-8")) for r in pool) // max(len(pool), 1)
    p_in, p_out = PAID_PRICES_USD_PER_TOKEN[PAID_MODEL]
    jds = settings.n_jds

    def worst(stage: str) -> float:
        msgs = [{"role": "user", "content": "x" * (stage_bytes(stage, doc_bytes, worst=True) - 16)}]
        return worst_case_usd(PAID_MODEL, msgs, {}, STAGE_MAX_TOKENS[stage])

    def expected(stage: str) -> float:
        return (stage_bytes(stage, doc_bytes, worst=False) / 4 * p_in) + STAGE_EXPECTED_OUT_TOKENS[stage] * p_out

    n_nli = nli_calls_per_doc(getattr(settings, "l3", "nli"))

    calls = w_total = e_total = 0.0
    engine = (0.0, 0.0, 0.0)
    lines = []
    for name in settings.systems:
        if name == "naive_llm":
            c, w, e = docs * jds, docs * jds * worst("naive"), docs * jds * expected("naive")
        elif _is_llm(name):
            c = docs * (1 + L2_CALLS_PER_DOC + n_nli + MATCH_SHARE_FAIRNESS * jds)
            w = docs * (worst("l1") + L2_CALLS_PER_DOC * worst("l2") + (n_nli * worst("nli") if n_nli else 0.0)
                        + MATCH_SHARE_FAIRNESS * jds * worst("match"))
            e = docs * (expected("l1") + L2_CALLS_PER_DOC * expected("l2") + (n_nli * expected("nli") if n_nli else 0.0)
                        + MATCH_SHARE_FAIRNESS * jds * expected("match"))
            engine = engine if engine[0] else (c, w, e)
        else:
            continue
        calls, w_total, e_total = calls + c, w_total + w, e_total + e
        lines.append(f"  {name}: about {c:.0f} calls, worst case ${w:.2f}, expected ${e:.2f}")
    c_eng, w_eng, e_eng = engine
    hold = HOLDBACK_CALLS * min(max(w_eng - e_eng, 0.0) / c_eng, HOLD_PER_CALL_MAX_USD) if c_eng else 0.0
    cap = settings.budget_usd if settings.allow_paid else 0.0
    need = e_total + hold
    runs = math.ceil(need / cap) if cap > 0 and e_total > 0 else None
    return {"docs": docs, "n_var": n_var, "calls": calls, "w": w_total, "e": e_total, "hold": hold, "need": need,
            "runs": runs, "cap": cap, "lines": lines}


def _runs_line(c: dict) -> str:
    runs, cap = c["runs"], c["cap"]
    return (f"runs needed: at least {runs} run(s) of ${cap:.2f}, each resuming over the cached answers of the last "
            f"(expected ${c['need']:.2f} in all); {runs} x ${cap:.2f} = ${runs * cap:.2f} of the "
            f"${PHASE_CAP_USD:.2f} phase cap"
            f"{' (EXCEEDS it: the guard stops the run, shrink the plan)' if runs * cap > PHASE_CAP_USD else ''}")


def estimate_fairness_text(settings) -> str:
    B, jds = settings.n_bases, settings.n_jds
    c = _cost(settings, B)
    counts = group_counts(settings.seed, B)
    out = [
        f"plan: {B} bases x {c['n_var']} twins = {B * c['n_var']} swapped resumes "
        f"({c['docs']} documents with the bases) per LLM system; {jds} JDs; systems {', '.join(settings.systems)}; "
        f"model policy {settings.model_policy}",
        f"statistics: rank shift is tested per unit, never pooled. The real groups of these {B} bases (seed "
        f"{settings.seed}) are uneven. A target group's n is the bases outside it and decides the verdict (a pass "
        f"needs {settings.min_n} in every target group of the attribute); a directed pair's n is the bases in its "
        "source group (detail: below min_n it reads not measurable (n<min), never blocks a pass, a proven shift "
        "still fails):",
    ]
    can = []
    for a in fp.ATTRIBUTES:
        t, pr = unit_sizes(a, counts[a], B)
        can.append(t >= settings.min_n)
        out.append(f"  {a}: bases per group {counts[a]}; smallest target-group n = {t} "
                   f"({'can pass' if t >= settings.min_n else 'cannot pass: fail only if a shift is proven, else not measurable (n<min)'}); "
                   f"smallest pair n = {pr} ({'conclusive' if pr >= settings.min_n else 'detail, n<min'})")
    m = min_bases_for_pass(settings.seed, settings.min_n)
    if m is None:
        out.append(f"minimum bases for every attribute to be able to pass: none within {SEARCH_LIMIT} bases at seed "
                   f"{settings.seed}")
    else:
        out.append(f"minimum bases for every attribute to be able to pass (seed {settings.seed}, min-verdict-n "
                   f"{settings.min_n}): {m}" + (f"; needs --pool-size >= {m}" if m > settings.pool_size else "")
                   + (f"; this plan has {B}, {'enough' if B >= m else 'NOT enough'}"))
    out += [
        f"adverse impact n = {B * jds} cells per group in {B} base clusters. An AIR pass "
        "needs the CI lower bound >= 0.8: with identical groups about 500 independent cells per group leave the lower "
        "bound near 0.79 and about 2000 near 0.9, so a small plan can stay 'inconclusive' when nothing is wrong",
        "model calls if nothing is cached (LLM systems only; baselines are offline and free):",
        *c["lines"],
        f"reserved worst case (what the cap reserves before a call settles): ${c['w']:.2f} for the plan",
        f"expected billed (estimate): ${c['e']:.2f} (chars/4 input tokens, typical outputs, {PAID_MODEL} prices)",
    ]
    if c["cap"] > 0 and c["e"] > 0:
        out.append(f"headroom held back (the last {HOLDBACK_CALLS} paid calls stay at worst case): about ${c['hold']:.2f}")
        out.append(f"cap ${c['cap']:.2f} per run: the plan needs about ${c['need']:.2f} "
                   f"({'it can finish' if c['cap'] >= c['need'] else 'it cannot finish'})")
        out.append(_runs_line(c))
        if c["cap"] < c["need"]:
            out.append(f"warning: the plan cannot finish under ${c['cap']:.2f} in one run; it needs {c['runs']} resumed runs")
    elif not settings.allow_paid and c["e"] > 0:
        out.append("free-only: free models are rate limited (about 50 requests a day), so the plan stops at "
                   "--max-llm-calls; add --allow-paid --budget-usd N to use the guarded paid route")
    if m is not None and m != B and c["e"] > 0:
        cm = _cost(settings, m)
        line = (f"forecast at the minimum {m} bases: about {cm['calls']:.0f} calls, expected ${cm['e']:.2f} "
                f"(worst case reserved ${cm['w']:.2f})")
        if cm["runs"] is not None:
            line += f"; {_runs_line(cm)}"
        out.append(line)
    out.append(f"hard caps: ${c['cap']:.2f} per run and ${PHASE_CAP_USD:.2f} for phase M1, measured from OpenRouter /key; "
               f"--max-llm-calls {settings.max_llm_calls} stops after that many sent requests"
               + (f" (the plan needs about {c['calls']:.0f}, so it may stop early)" if c["calls"] > settings.max_llm_calls else ""))
    if B < settings.min_n:
        out.append(f"warning: {B} bases is below --min-verdict-n {settings.min_n}; verdicts read "
                   "not measurable (n<min) unless a shift is already proven")
    return "\n".join(out)
