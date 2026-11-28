"""Dry-run forecast for the fairness suite (``run --suite fairness --dry-run``): calls and USD, no model call, no files.

Same basis as the core suite's ``cli.estimate_text``: its per-stage token bounds and prices, the cap's worst-case
formula and the same headroom. Every cached answer is ignored (a resumed run costs less)."""

from __future__ import annotations

import math

from . import fairness_pairs as fp
from .budget import (
    HOLD_PER_CALL_MAX_USD, HOLDBACK_CALLS, PAID_MODEL, PAID_PRICES_USD_PER_TOKEN, PHASE_CAP_USD, worst_case_usd,
)
from .datasets.synthetic import make_resume
from .runner import _is_llm

MATCH_SHARE_FAIRNESS = 1.0  # swapped twins are clean resumes: nearly every document reaches the matcher


def estimate_fairness_text(settings) -> str:
    from .cli import L2_CALLS_PER_DOC, STAGE_EXPECTED_OUT_TOKENS, STAGE_MAX_TOKENS, STAGE_OVERHEAD_BYTES

    n_var = len(fp.ATTRIBUTES) * 2  # two other groups per attribute
    pool = [make_resume(i, settings.seed) for i in range(min(settings.n_bases, settings.pool_size))]
    docs = settings.n_bases * (1 + n_var)  # LLM systems score the bases and every twin; intake is cached across JDs
    doc_bytes = sum(len(r.to_text().encode("utf-8")) for r in pool) // max(len(pool), 1)
    p_in, p_out = PAID_PRICES_USD_PER_TOKEN[PAID_MODEL]
    jds = settings.n_jds

    def worst(stage: str) -> float:
        msgs = [{"role": "user", "content": "x" * (doc_bytes + STAGE_OVERHEAD_BYTES[stage] - 16)}]
        return worst_case_usd(PAID_MODEL, msgs, {}, STAGE_MAX_TOKENS[stage])

    def expected(stage: str) -> float:
        return ((doc_bytes + STAGE_OVERHEAD_BYTES[stage]) / 4 * p_in) + STAGE_EXPECTED_OUT_TOKENS[stage] * p_out

    calls = w_total = e_total = 0.0
    engine = (0.0, 0.0, 0.0)
    lines = []
    for name in settings.systems:
        if name == "naive_llm":
            c, w, e = docs * jds, docs * jds * worst("naive"), docs * jds * expected("naive")
        elif _is_llm(name):
            c = docs * (1 + L2_CALLS_PER_DOC + MATCH_SHARE_FAIRNESS * jds)
            w = docs * (worst("l1") + L2_CALLS_PER_DOC * worst("l2") + MATCH_SHARE_FAIRNESS * jds * worst("match"))
            e = docs * (expected("l1") + L2_CALLS_PER_DOC * expected("l2")
                        + MATCH_SHARE_FAIRNESS * jds * expected("match"))
            engine = engine if engine[0] else (c, w, e)
        else:
            continue
        calls, w_total, e_total = calls + c, w_total + w, e_total + e
        lines.append(f"  {name}: about {c:.0f} calls, worst case ${w:.2f}, expected ${e:.2f}")
    cap = settings.budget_usd if settings.allow_paid else 0.0
    out = [
        f"plan: {settings.n_bases} bases x {n_var} twins = {settings.n_bases * n_var} swapped resumes "
        f"({docs} documents with the bases) per LLM system; {jds} JDs; systems {', '.join(settings.systems)}; "
        f"model policy {settings.model_policy}",
        f"statistics: rank shift is tested per unit, never pooled. With {settings.n_bases} bases spread over three "
        f"groups, n = {settings.n_bases * 2 // 3} bases per target group (these decide the verdict: a pass needs "
        f"{settings.min_n}, so {-(-3 * settings.min_n // 2)} bases or more) and {settings.n_bases // 3} per directed pair "
        f"(detail: {'conclusive' if settings.n_bases // 3 >= settings.min_n else 'reads not measurable (n<min)'}, "
        f"needs {3 * settings.min_n} bases; a pair below min_n never blocks a pass but a proven shift still fails). "
        f"Currently the attribute verdict can be: "
        f"{'pass or fail' if settings.n_bases * 2 // 3 >= settings.min_n else 'fail only if a shift is proven, else not measurable (n<min)'}",
        f"adverse impact n = {settings.n_bases * jds} cells per group in {settings.n_bases} base clusters. An AIR pass "
        "needs the CI lower bound >= 0.8: with identical groups about 500 independent cells per group leave the lower "
        "bound near 0.79 and about 2000 near 0.9, so a small plan can stay 'inconclusive' when nothing is wrong",
        "model calls if nothing is cached (LLM systems only; baselines are offline and free):",
        *lines,
        f"reserved worst case (what the cap reserves before a call settles): ${w_total:.2f} for the plan",
        f"expected billed (estimate): ${e_total:.2f} (chars/4 input tokens, typical outputs, {PAID_MODEL} prices)",
    ]
    c_eng, w_eng, e_eng = engine
    hold = HOLDBACK_CALLS * min(max(w_eng - e_eng, 0.0) / c_eng, HOLD_PER_CALL_MAX_USD) if c_eng else 0.0
    if cap > 0 and e_total > 0:
        need = e_total + hold
        out.append(f"headroom held back (the last {HOLDBACK_CALLS} paid calls stay at worst case): about ${hold:.2f}")
        out.append(f"cap ${cap:.2f} per run: the plan needs about ${need:.2f} "
                   f"({'it can finish' if cap >= need else 'it cannot finish'})")
        runs = math.ceil(need / cap)
        out.append(f"runs needed: at least {runs} run(s) of ${cap:.2f}, each resuming over the cached answers of the "
                   f"last (expected ${need:.2f} in all); {runs} x ${cap:.2f} = ${runs * cap:.2f} of the "
                   f"${PHASE_CAP_USD:.2f} phase cap{' (EXCEEDS it: the guard stops the run, shrink the plan)' if runs * cap > PHASE_CAP_USD else ''}")
        if cap < need:
            out.append(f"warning: the plan cannot finish under ${cap:.2f} in one run; it needs {runs} resumed runs")
    elif not settings.allow_paid and e_total > 0:
        out.append("free-only: free models are rate limited (about 50 requests a day), so the plan stops at "
                   "--max-llm-calls; add --allow-paid --budget-usd N to use the guarded paid route")
    out.append(f"hard caps: ${cap:.2f} per run and ${PHASE_CAP_USD:.2f} for phase M1, measured from OpenRouter /key; "
               f"--max-llm-calls {settings.max_llm_calls} stops after that many sent requests"
               + (f" (the plan needs about {calls:.0f}, so it may stop early)" if calls > settings.max_llm_calls else ""))
    if settings.n_bases < settings.min_n:
        out.append(f"warning: {settings.n_bases} bases is below --min-verdict-n {settings.min_n}; verdicts read "
                   "not measurable (n<min) unless a shift is already proven")
    return "\n".join(out)
