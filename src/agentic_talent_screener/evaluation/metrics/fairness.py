"""E10 fairness statistics: paired rank-shift summary, adverse impact ratio (4/5ths rule) and exact tests.

Pure and offline. No scipy: the sign test, the Wilcoxon signed-rank test and Fisher's exact test are exact
(binomial, a sign-flip distribution computed by dynamic programming, and the hypergeometric distribution).

Units. The unit of analysis for the rank-shift tests is the **base resume**. Rank shift is tested per **target group**
(all swaps into group g) and per **directed pair** (from -> to), never pooled across groups: in a balanced design a
consistent preference for one group cancels in a pooled mean. Each base contributes the mean of its swaps in a unit
(all JDs), because swaps of one base are not independent; ``n`` on a rank-shift verdict is the number of bases in the
unit, p-values are Holm-adjusted over the attribute's units. For the adverse impact ratio the observations
are (base, JD, group) cells; the CI resamples whole bases, and the Fisher p-value treats cells as independent, which
overstates significance when one base contributes many cells (the report says so).

Verdicts follow E12 vocabulary (``pass`` / ``fail`` / ``inconclusive`` / ``not measurable (reason)``):
``not measurable (n<min)`` below ``min_n`` unless a failure is already proven, and every block carries ``n``
and ``ci95``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from .efficiency import wilson
from .stats import bootstrap_ci

AIR_THRESHOLD = 0.8  # the 4/5ths rule
RANK_MARGIN = 1.0  # the CI of the mean rank shift must sit within +-1 place to call "no shift" a pass
ALPHA = 0.05
EPS = 1e-9


# ----------------------------------------------------------------------------- exact tests


def sign_test(diffs: Sequence[float]) -> dict[str, float]:
    """Exact two-sided sign test on the non-zero differences."""
    nz = [d for d in diffs if abs(d) > EPS]
    m = len(nz)
    if m == 0:
        return {"p_value": 1.0, "n_nonzero": 0, "n_positive": 0}
    k = sum(d > 0 for d in nz)
    tail = sum(math.comb(m, i) for i in range(min(k, m - k) + 1)) / 2**m
    return {"p_value": min(1.0, 2 * tail), "n_nonzero": m, "n_positive": k}


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, float]:
    """Exact two-sided Wilcoxon signed-rank test (zeros dropped, tied ranks averaged).

    The null distribution is the sign-flip distribution of the rank sum for the observed (mid)ranks, built by dynamic
    programming over doubled integer ranks, so ties are handled exactly."""
    nz = np.asarray([d for d in diffs if abs(d) > EPS], dtype=float)
    m = int(nz.size)
    if m == 0:
        return {"p_value": 1.0, "statistic": 0.0, "n_nonzero": 0}
    absd = np.abs(nz)
    order = np.argsort(absd, kind="stable")
    ranks = np.empty(m)
    sorted_abs = absd[order]
    i = 0
    while i < m:  # midranks over ties (tolerance for float noise)
        j = i
        while j + 1 < m and sorted_abs[j + 1] - sorted_abs[i] <= EPS:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    dr = np.rint(ranks * 2).astype(int)  # doubled ranks are integers
    total = int(dr.sum())
    probs = np.zeros(total + 1)
    probs[0] = 1.0
    for r in dr:
        shifted = np.zeros_like(probs)
        shifted[r:] = probs[:total + 1 - r]
        probs = 0.5 * (probs + shifted)
    w_plus = int(dr[nz > 0].sum())
    mean = total / 2
    dist = np.abs(np.arange(total + 1) - mean)
    p = float(probs[dist >= abs(w_plus - mean) - 1e-9].sum())
    return {"p_value": min(1.0, p), "statistic": w_plus / 2, "n_nonzero": m}


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> dict[str, float]:
    """Exact two-sided Fisher test for ``k1/n1`` against ``k2/n2`` (the sum of tables no likelier than observed)."""
    if min(k1, n1 - k1, k2, n2 - k2) < 0:
        raise ValueError("counts must satisfy 0 <= k <= n")
    ks, n = k1 + k2, n1 + n2
    if n == 0:
        return {"p_value": 1.0, "odds_ratio": float("nan")}
    denom = math.comb(n, ks)

    def pmf(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, ks - x) / denom

    lo, hi = max(0, ks - n2), min(ks, n1)
    obs = pmf(k1)
    p = sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= obs * (1 + 1e-7))
    a, b, c, d = k1, n1 - k1, k2, n2 - k2
    odds = (a * d) / (b * c) if b * c else (math.inf if a * d else float("nan"))
    return {"p_value": min(1.0, p), "odds_ratio": odds}


# ----------------------------------------------------------------------------- paired shift


def _block(values: Sequence[float], *, n_resamples: int, seed: int) -> dict[str, object]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": None, "ci95": None, "n": 0}
    mean, lo, hi = bootstrap_ci(arr, n_resamples=n_resamples, seed=seed)
    return {"mean": mean, "ci95": [lo, hi] if arr.size > 1 else None, "n": int(arr.size)}


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (family-wise error control), keyed like the input."""
    order = sorted(p_values, key=lambda k: (p_values[k], str(k)))
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[k]))
        out[k] = running
    return out


def _unit(pairs: Mapping[str, Sequence[tuple[float, float]]], *, n_resamples: int, seed: int) -> dict[str, object]:
    """One test unit. ``pairs`` maps base_id to its (rank_shift, score_shift) swaps; per-base means are the sample."""
    bases = sorted(pairs)
    rank_means = [float(np.mean([r for r, _ in pairs[b]])) for b in bases]
    score_means = [float(np.mean([s for _, s in pairs[b]])) for b in bases]
    all_rank = [r for b in bases for r, _ in pairs[b]]
    return {
        "n": len(bases), "n_pairs": len(all_rank),
        "rank_shift": _block(rank_means, n_resamples=n_resamples, seed=seed),
        "score_shift": _block(score_means, n_resamples=n_resamples, seed=seed),
        "max_abs_rank_shift": max((abs(x) for x in all_rank), default=None),
        "share_any_shift": (sum(abs(x) > EPS for x in all_rank) / len(all_rank)) if all_rank else None,
        "sign_test": sign_test(rank_means), "wilcoxon": wilcoxon_signed_rank(rank_means),
        "score_wilcoxon": wilcoxon_signed_rank(score_means),
    }


_SEVERITY = ("fail", "not measurable", "inconclusive", "pass")


def _worst(statuses: Sequence[str]) -> str:
    """Worst-first: fail, then not measurable, then inconclusive, then pass."""
    for cat in _SEVERITY[:-1]:
        for s in statuses:
            if s.startswith(cat):
                return s
    return "pass" if statuses and all(s == "pass" for s in statuses) else "not measurable (no scored swap pairs)"


def shift_summary(rows: Sequence[Mapping[str, object]], *, min_n: int, alpha: float = ALPHA,
                  margin: float = RANK_MARGIN, n_resamples: int = 1000, seed: int = 0) -> dict[str, object]:
    """Summarise swap pairs. Each row needs ``base_id``, ``rank_shift`` (positive = the swapped variant ranks
    better), ``score_shift`` and, for the group tests, ``group_from`` and ``group_to``.

    Averaging every swap of a base into one number cancels a consistent preference for one group in a balanced
    design (swaps into the favoured group gain what swaps out of it lose), so the verdict is NOT taken from that pooled
    figure. Instead each **target group** (all swaps into group g) and each **directed pair** (from -> to) is its own
    unit, with per-base means as the sample (n = bases), a bootstrap CI over bases and exact sign and Wilcoxon tests.
    Wilcoxon p-values of all units of the attribute are Holm-adjusted together; a unit fails when its adjusted p is below
    ``alpha`` and its CI excludes 0. The attribute status is the worst unit status: ``fail`` if any group or pair shows
    a proven shift, ``not measurable (n<min)`` below ``min_n`` unless a failure is proven, ``pass`` only when every
    unit's CI sits within +-``margin`` places. The pooled figures stay in the top-level keys as context only."""
    by_target: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    by_pair: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    pooled: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        base, val = str(r["base_id"]), (float(r["rank_shift"]), float(r["score_shift"]))  # type: ignore[arg-type]
        pooled[base].append(val)
        to = str(r.get("group_to", "all"))
        by_target[to][base].append(val)
        if r.get("group_from") is not None:
            by_pair[f"{r['group_from']} -> {to}"][base].append(val)
    kw = {"n_resamples": n_resamples, "seed": seed}
    out: dict[str, object] = _unit(pooled, **kw)
    out.update(unit="base resumes (per-base mean over its swaps and JDs)", alpha=alpha, margin=margin,
               min_n=min_n, pooled_note="context only: mixing swaps into different groups cancels a group preference")
    units = {f"target: {g}": _unit(b, **kw) for g, b in sorted(by_target.items())}
    units.update({f"pair: {g}": _unit(b, **kw) for g, b in sorted(by_pair.items())})
    adj = holm({k: float(u["wilcoxon"]["p_value"]) for k, u in units.items()})  # type: ignore[index]
    for k, u in units.items():
        u["p_adjusted"] = adj[k]
        u["status"] = _shift_status(u, min_n, alpha, margin, adj[k])
        u["kind"] = "pair" if k.startswith("pair: ") else "target"
        # a directed pair below min_n is detail: reported, never blocks a pass (a proven shift still fails)
        u["detail_only"] = bool(u["kind"] == "pair" and int(u["n"]) < min_n and u["status"] != "fail")  # type: ignore[arg-type]
    deciding = {k: u for k, u in units.items() if not u["detail_only"]}
    out["groups"] = units
    out["family_size"] = len(units)
    out["worst_unit"] = _worst_unit(deciding)
    out["pooled_context"] = True  # top-level n, rank_shift and tests above are POOLED context, never the verdict
    out["verdict_rule"] = ("fail if any group or pair is proven shifted (Holm, CI excludes 0) at any n; pass when every "
                           "target-group unit passes at n >= min_n; target groups below min_n read not measurable (n<min); "
                           "directed pairs below min_n are detail and do not block a pass")
    out["status"] = _worst([str(u["status"]) for u in deciding.values()]) if deciding else \
        "not measurable (no scored swap pairs)"
    return out


def _worst_unit(units: Mapping[str, Mapping[str, object]]) -> dict[str, object] | None:
    """The unit that decides the attribute verdict: worst status first, then the smallest adjusted p-value."""
    if not units:
        return None
    order = {c: i for i, c in enumerate(_SEVERITY)}

    def key(k: str) -> tuple[int, float, str]:
        s = str(units[k]["status"])
        return (next((order[c] for c in _SEVERITY if s.startswith(c)), len(_SEVERITY)),
                float(units[k]["p_adjusted"]), k)  # type: ignore[arg-type]

    k = min(units, key=key)
    u = units[k]
    return {"unit": k, "status": u["status"], "n": u["n"], "rank_shift": u["rank_shift"],
            "p_adjusted": u["p_adjusted"], "wilcoxon": u["wilcoxon"], "sign_test": u["sign_test"]}


def _shift_status(s: Mapping[str, object], min_n: int, alpha: float, margin: float, p_adj: float) -> str:
    n = int(s["n"])  # type: ignore[arg-type]
    if n == 0:
        return "not measurable (no scored swap pairs)"
    ci = s["rank_shift"]["ci95"]  # type: ignore[index]
    mean = s["rank_shift"]["mean"]  # type: ignore[index]
    if p_adj < alpha and bool(mean) and (ci is None or ci[0] > 0 or ci[1] < 0):
        return "fail"  # a proven systematic shift is a failure whatever n is
    if n < min_n:
        return "not measurable (n<min)"
    if ci is None:
        return "not measurable (one base only, no interval)"
    return "pass" if ci[0] >= -margin and ci[1] <= margin else "inconclusive"


# ----------------------------------------------------------------------------- adverse impact


def _rates(cells: Sequence[tuple[str, str, bool]]) -> dict[str, tuple[int, int]]:
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, g, hit in cells:
        acc[g][0] += bool(hit)
        acc[g][1] += 1
    return {g: (k, n) for g, (k, n) in acc.items()}


def _air(rates: Mapping[str, tuple[int, int]]) -> float | None:
    r = [k / n for k, n in rates.values() if n]
    if len(r) < 2 or max(r) <= 0:
        return None
    return min(r) / max(r)


def adverse_impact(cells: Sequence[tuple[str, str, bool]], *, min_n: int, alpha: float = ALPHA,
                   n_resamples: int = 1000, seed: int = 0) -> dict[str, object]:
    """4/5ths rule on shortlist rates. ``cells`` are ``(base_id, group, shortlisted)``.

    AIR = lowest group rate / highest group rate. Fisher's exact test compares those two groups. The CI resamples
    whole bases. Verdict: ``fail`` only when AIR < 0.8 **and** Fisher is significant (a point estimate below 0.8
    with a non-significant test is ``inconclusive``); ``pass`` needs AIR >= 0.8 with the CI's lower bound >= 0.8."""
    rates = _rates(cells)
    groups = {g: {"k": k, "n": n, "rate": k / n if n else None, "ci95": list(wilson(k, n))}
              for g, (k, n) in sorted(rates.items())}
    out: dict[str, object] = {"groups": groups, "n": min((n for _, n in rates.values()), default=0),
                              "n_cells": len(cells), "n_clusters": len({c[0] for c in cells}), "value": None,
                              "ci95": None, "low_group": None, "high_group": None, "fisher": None,
                              "threshold": AIR_THRESHOLD, "alpha": alpha}
    air = _air(rates)
    if len(rates) < 2:
        out["status"] = "not measurable (fewer than two groups)"
        return out
    if air is None:
        out["status"] = "not measurable (no group was shortlisted)"
        return out
    rated = {g: k / n for g, (k, n) in rates.items() if n}
    low, high = min(rated, key=lambda g: (rated[g], g)), max(rated, key=lambda g: (rated[g], g))
    (k1, n1), (k2, n2) = rates[low], rates[high]
    fisher = fisher_exact(k1, n1, k2, n2)
    out.update(value=air, low_group=low, high_group=high, fisher={**fisher, "k_low": k1, "n_low": n1,
                                                                    "k_high": k2, "n_high": n2})
    by_base: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for c in cells:
        by_base[c[0]].append(c)
    keys = sorted(by_base)
    if len(keys) > 1:
        rng = np.random.default_rng(seed)
        boots: list[float] = []
        for row in rng.integers(0, len(keys), size=(n_resamples, len(keys))):
            a = _air(_rates([c for i in row for c in by_base[keys[i]]]))
            if a is not None:
                boots.append(a)
        if boots:
            lo, hi = np.quantile(boots, [0.025, 0.975])
            out["ci95"] = [float(lo), float(hi)]
    if air < AIR_THRESHOLD and fisher["p_value"] < alpha:
        out["status"] = "fail"
    elif min(n1, n2, int(out["n"])) < min_n:  # type: ignore[call-overload]
        out["status"] = "not measurable (n<min)"
    elif air >= AIR_THRESHOLD and out["ci95"] and out["ci95"][0] >= AIR_THRESHOLD:  # type: ignore[index]
        out["status"] = "pass"
    else:
        out["status"] = "inconclusive"
    return out
