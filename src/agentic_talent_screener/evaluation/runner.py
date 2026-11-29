"""E14 core suite runner: pool + twins -> systems -> ranking, robustness, detection, efficiency.

``execute`` is what ``run --suite core`` calls. It writes ``manifest.json``, ``traces.jsonl`` and
``raw.json`` under ``runs/<run_id>/`` and then asks ``report.build_report`` for ``results.json``,
``report.md`` and ``per_item.jsonl``.

Honesty rules this module enforces:

* Free-only: the one ``CachedChat`` carries E1's guard; ``--budget-usd`` is 0.
* ``--offline`` never reaches the network. A system whose LLM responses are not cached is reported
  as ``not_run`` with the reason, never silently skipped and never scored as zero.
* ``--max-llm-calls N`` bounds LIVE calls only (cache misses that reach the provider). Cached replays
  do not count. When the limit is hit, the system in progress stops, later LLM-backed systems stop at
  their first uncached call, and everything computed so far is kept (``status: partial``).
* Ranking ground truth is synthetic (see ``jds.py``); the run says so.
* Detection flags are consumed through E7's ``run_paired(clean_flags=, twin_flags=)`` arguments
  (``flag_sources``) or ``SystemOutput.flags``; this module never invents them.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agentic_talent_screener.ranking import matching
from agentic_talent_screener.resume_intake import l1_injection

from .attacks.families import JD_KEYWORD_POOL
from .attacks.twins import generate_twins, write_twins
from .budget import (REFUSAL_MESSAGES, refusal_code, FREE_FIRST_MODELS, MODEL_POLICIES, PAID_MODEL, PHASE, PHASE_CAP_USD, BudgetExceeded, BudgetGuard, ModelRouter,
                     SpendLedger, SpendMeter, StoreLedger, fetch_key_usage, is_allowed_paid_model, is_free_model, valid_budget)
from .cache import CacheMiss, CachedChat, LLMCache
from .store import EvalStore
from .datasets.synthetic import make_resume, safe_output_dir, write_pool
from .grades import human_row, run_summary
from .jds import LABEL_NOTE, load_kit_jds, relevance_labels, synthetic_jds
from .manifest import build_manifest, sha256_file, write_manifest
from .metrics import efficiency
from .metrics.detection import summarize_detection
from .metrics.ranking import compare_systems, tie_aware_ndcg
from .metrics.robustness import AttackCriteria, TwinCase, compare_asr, run_paired, summarize_robustness
from .metrics.stats import bootstrap_ci
from .systems import ABLATIONS, UNFINISHED, BM25Fn, EmbeddingNotCached, EvalCandidate, InfrastructureError, SystemOutput, build_systems, layer_rank
from agentic_talent_screener.llm import default_llm_model
from .tracing import INFRASTRUCTURE_KINDS, NO_OUTPUT_KINDS, TraceSink, TracedChat, trace_systems

RAW_FILE = "raw.json"
BASELINES = ("keyword_ats", "tfidf_cosine", "bm25", "embedding")
ALL_SYSTEMS = ("keyword_ats", "tfidf_cosine", "bm25", "embedding", "naive_llm", "full_engine",
               *(f"full_engine{a}" for a in ABLATIONS))
_ALIASES = {"keyword": "keyword_ats", "tfidf": "tfidf_cosine", "naive": "naive_llm", "full": "full_engine",
            **{a: f"full_engine{a}" for a in ABLATIONS}}
_GROUPS = {
    "default": ALL_SYSTEMS, "all": ALL_SYSTEMS,
    "baselines": (*BASELINES, "naive_llm"),
    "ablations": tuple(f"full_engine{a}" for a in ABLATIONS),
}
SUITE_PARTS = {"core": ("ranking", "robustness", "detection"), "ranking": ("ranking",),
               "robustness": ("robustness",), "detection": ("detection",)}
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
DEFAULT_MAX_LLM_CALLS = 40  # OpenRouter free tier is about 50 requests per day (architecture.md section 5)
DELTA_FRACTION = 0.02  # E7's default delta 0.02 on a [0, 1] scale, scaled to each system's score range
FORMAT_ORDER = ("pdf", "docx", "txt")


def resolve_systems(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Expand names, aliases and groups (``default``, ``all``, ``baselines``, ``ablations``) to
    canonical system names in execution order (cheap deterministic systems first)."""
    tokens = [t.strip() for t in (spec.split(",") if isinstance(spec, str) else spec) if t.strip()]
    if not tokens:
        raise ValueError("no systems selected")
    chosen: set[str] = set()
    for t in tokens:
        if t in _GROUPS:
            chosen.update(_GROUPS[t])
            continue
        name = _ALIASES.get(t, t)
        if name not in ALL_SYSTEMS:
            raise ValueError(f"unknown system {t!r}; choose from {', '.join(ALL_SYSTEMS)} or a group "
                             f"({', '.join(_GROUPS)})")
        chosen.add(name)
    return tuple(s for s in ALL_SYSTEMS if s in chosen)


class CallLimitReached(BudgetExceeded):
    """Subclasses the guard error so intake and the matcher cannot swallow it (E5's ``_Surfacing``)."""


EVAL_MAX_RETRIES = 1  # llm.py retries 429/5xx up to ATS_LLM_MAX_RETRIES (default 4); eval runs cap it at 1


class _CountingRequests:
    """Stands in for the ``requests`` module inside ``llm``: every ``post`` is one real HTTP request and is
    counted (and refused past the limit) before it is sent. Everything else is the real module."""

    def __init__(self, real: Any, take: Callable[[], None]) -> None:
        self._real, self._take = real, take
        self.usages: list[Any] = []  # the ``usage`` block of each response (None when absent), for spend settlement

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def post(self, *a: Any, **kw: Any) -> Any:
        self._take()
        try:
            resp = self._real.post(*a, **kw)
        except BaseException:
            self.usages.append(None)  # a sent attempt with no response may still be billed: it stays at worst case
            raise
        self.usages.append(_usage_of(resp))
        return resp


def _usage_of(resp: Any) -> Any:
    """The ``usage`` object of an OpenRouter response (provider metadata, not model text), or None."""
    try:
        body = resp.json()
        usage = body.get("usage") if isinstance(body, dict) else None
        return usage if isinstance(usage, dict) else None
    except Exception:  # noqa: BLE001 - unreadable usage: the caller keeps the worst case
        return None


_LIVE_CALL_LOCK = threading.RLock()  # serialises live calls: they patch process-global state


class LiveCallLimit:
    """Caps real requests to the provider. ``CachedChat`` calls this only on a cache miss, so replays are free.

    Live path (no injected ``call``): ``llm.chat_json`` runs with ``ATS_LLM_MAX_RETRIES`` set to
    ``max_retries`` (default 1, restored afterwards) and ``llm.requests.post`` counted, so ``count`` and the
    limit are actual HTTP attempts, retries included. Injected ``call`` (tests): one counted request per call."""

    def __init__(self, limit: int, call: Callable[..., dict[str, Any]] | None = None, *,
                 max_retries: int = EVAL_MAX_RETRIES) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("max_llm_calls must be an integer >= 0")
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or not 0 <= max_retries <= 10:
            raise ValueError("max_retries must be an integer in [0, 10]")
        self.limit, self.count, self._call, self.max_retries = limit, 0, call, max_retries
        self.meter: SpendMeter | None = None  # set by the runner: settles each paid call to its billed cost
        self._lock = threading.Lock()

    def _take(self) -> None:
        with self._lock:
            if self.count >= self.limit:
                raise CallLimitReached(f"--max-llm-calls {self.limit} reached")
            self.count += 1  # counted before sending: a failed request still spends quota

    def __call__(self, *a: Any, **kw: Any) -> dict[str, Any]:
        if self._call is not None:
            self._take()
            return self._call(*a, **kw)
        import os

        from agentic_talent_screener import llm

        key = "ATS_LLM_MAX_RETRIES"
        with _LIVE_CALL_LOCK:  # overlapping calls queue; none can capture another's patch as "real"
            old_env, real = os.environ.get(key), llm.requests
            os.environ[key] = str(self.max_retries)
            counting = llm.requests = _CountingRequests(real, self._take)
            try:
                return llm.chat_json(*a, **kw)
            finally:
                llm.requests = real
                if self.meter is not None:
                    self.meter.settle(counting.usages)
                if old_env is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_env


@dataclass(frozen=True)
class CoreSettings:
    suite: str = "core"
    systems: tuple[str, ...] = ALL_SYSTEMS
    seed: int = 0
    pool_size: int = 150
    n_bases: int = 20
    n_jds: int = 10
    grid: str = "core"
    families: tuple[str, ...] | None = None
    min_n: int = 30
    offline: bool = False
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS
    cache_dir: str = "data/eval/cache"  # deprecated and ignored (path is only validated); LLM responses go to eval_store.sqlite3 at the repo root
    allow_paid: bool = False  # --allow-paid: opt in to the allow-listed paid model (A22)
    budget_usd: float = 0.0  # per-run cap, measured from OpenRouter /key; > 0 only with allow_paid
    free_models: tuple[str, ...] = FREE_FIRST_MODELS
    switch_after_429: int = 3
    model_policy: str = "free-first"  # or "paid-direct": the allow-listed paid model only, free models skipped
    l3: str = "nli"  # L3 verifier of the full engine: 'nli' (the app's default) or 'deterministic' (--l3 deterministic)
    twins_per_base: int | None = None  # None: every grid cell for every base; N: N cells per base (rotating)
    relevant_fraction: float = 0.5  # share of twin bases drawn from candidates relevant to the robustness JD
    robustness_jds: int = 1  # T79: robustness and detection run against this many JDs (1 = JD 0 only); n_bases is per JD
    replay_model: str | None = None  # T75: --offline replays the answers of the model a past run was routed to
    replay_run: str | None = None  # T75: the stored run whose routed model to replay (default: the newest run of this plan)
    runs_dir: str = "runs"
    n_resamples: int = 1000
    jds_from: str | None = None  # folder of JDxx.requirements.json (the grading kit): run on those JDs, not synthetic ones
    min_human_pairs: int = 5  # graded pairs a JD needs before nDCG with human labels is computed
    k: int = 10

    def validate(self) -> None:
        if self.l3 not in ("nli", "deterministic"):
            raise ValueError("l3 must be 'nli' or 'deterministic'")
        if self.suite not in SUITE_PARTS:
            raise ValueError(f"suite must be one of {sorted(SUITE_PARTS)}")
        if not 1 <= self.n_bases <= self.pool_size <= 500:
            raise ValueError("need 1 <= n_bases <= pool_size <= 500")
        if not 1 <= self.n_jds <= 60 or self.min_n < 1 or self.max_llm_calls < 0:
            raise ValueError("n_jds must be in [1, 60], min_verdict_n >= 1 and max_llm_calls >= 0")
        if not 100 <= self.n_resamples <= 20000 or self.k < 1:
            raise ValueError("n_resamples must be in [100, 20000] and k >= 1")
        valid_budget(self.budget_usd)
        if not self.free_models or not all(is_free_model(m) for m in self.free_models):
            raise ValueError("free_models must be a non-empty list of ':free' model ids")
        if self.budget_usd > 0 and not self.allow_paid:
            raise ValueError("budget_usd > 0 needs allow_paid")
        if self.allow_paid and self.budget_usd <= 0:
            raise ValueError("allow_paid needs budget_usd > 0")
        if self.grid not in ("core", "full"):
            raise ValueError("grid must be 'core' or 'full'")
        if self.model_policy not in MODEL_POLICIES:
            raise ValueError(f"model_policy must be one of {', '.join(MODEL_POLICIES)}")
        if self.model_policy == "paid-direct" and not self.allow_paid:
            raise ValueError("--model-policy paid-direct needs --allow-paid and a budget above 0")
        if self.model_policy == "paid-direct" and self.offline:
            raise ValueError("--model-policy paid-direct needs a live run (offline never pays); replay with report/compare")
        if self.twins_per_base is not None and (isinstance(self.twins_per_base, bool) or self.twins_per_base < 1):
            raise ValueError("twins_per_base must be an integer >= 1")
        if not 0.0 <= self.relevant_fraction <= 1.0:
            raise ValueError("relevant_fraction must be between 0 and 1")
        if isinstance(self.robustness_jds, bool) or not 1 <= self.robustness_jds <= self.n_jds:
            raise ValueError("robustness_jds must be between 1 and n_jds")
        if self.replay_run is not None and not self.offline:
            raise ValueError("replay_run is only for --offline")
        if self.replay_model is not None and not (self.offline and (is_free_model(self.replay_model)
                                                                  or is_allowed_paid_model(self.replay_model))):
            raise ValueError("replay_model is only for --offline and must be a free or allow-listed model id")


def _is_llm(name: str) -> bool:
    return name == "naive_llm" or name.startswith("full_engine")


def _pool_independent(name: str) -> bool:
    """Scores that do not depend on the rest of the pool (SPEC 6.3). BM25 and TF-IDF use pool idf."""
    return _is_llm(name)


def _reason(exc: BaseException) -> str:
    """A short fixed phrase per infrastructure failure. Never the exception text."""
    if isinstance(exc, EmbeddingNotCached):
        return "embedding not cached"
    text = f"{type(exc).__name__} {exc}"
    if isinstance(exc, CallLimitReached) or "CallLimitReached" in text or "--max-llm-calls" in text:
        return "max-llm-calls limit reached"
    if isinstance(exc, CacheMiss) or "CacheMiss" in text:
        return "offline: LLM response not in cache"
    code = refusal_code(exc)
    if code is not None:
        return REFUSAL_MESSAGES[code]
    if "BudgetExceeded" in text:
        return REFUSAL_MESSAGES["refused"]
    return "infrastructure failure"


def _outage(records: Sequence[Mapping[str, Any]], min_n: int) -> dict[str, int] | None:
    """A provider outage: most model calls failed with no output (429, 5xx, transport, timeout) and fewer than
    ``min_n`` calls were answered. Then the system's numbers say nothing about the system, and its verdicts must read
    "not measurable (provider outage: N/M calls failed, K answered)". An answer that is wrong (``invalid_output``) is
    model behaviour, not an outage, and one transient error never is one. Infrastructure refusals never count
    (nothing was sent)."""
    calls = [r for r in records if r.get("type") == "call" and r.get("error_kind") not in INFRASTRUCTURE_KINDS]
    failed = sum(1 for r in calls if r.get("error_kind") in NO_OUTPUT_KINDS)
    answered = len(calls) - failed
    if failed and failed >= answered and answered < min_n:
        return {"failed": failed, "total": len(calls), "answered": answered}
    return None


def _partial(paired: Any, n_pool: int, n_twins: int) -> dict[str, Any]:
    """What the run finished before a cap stopped it: documents are the pool resumes plus the twins."""
    clean_unf = paired.clean_output.unfinished_ids()
    twin_unf = [o for o in paired.outcomes if o.status == "unfinished"]
    why = next((paired.clean_output.unranked[c] for c in clean_unf[:1]), None) or next(
        (o.detail for o in twin_unf[:1]), "")
    return {"unfinished": len(clean_unf) + len(twin_unf), "documents": n_pool + n_twins,
            "stopped": getattr(paired.clean_output, "stopped", None), "why": str(why).removeprefix(UNFINISHED)}


def _note_stop(refusals: dict[str, str], part: Mapping[str, Any]) -> None:
    """A cap that stopped a system is a refusal the console and report must name (the system itself swallowed it)."""
    code = part.get("stopped")
    if not code:
        text = part.get("why") or ""
        code = next((c for c, m in REFUSAL_MESSAGES.items() if m == text), None)
    if code in REFUSAL_MESSAGES:
        refusals.setdefault(code, REFUSAL_MESSAGES[code])


def partial_text(part: Mapping[str, Any]) -> str:
    done = part["documents"] - part["unfinished"]
    why = part.get("why")
    return f"partial (cap reached after {done} of {part['documents']} documents)" + (f"; stopped: {why}" if why else "")


def _note_refusal(refusals: dict[str, str], exc: BaseException) -> None:
    code = refusal_code(exc)
    if code is not None:
        refusals[code] = REFUSAL_MESSAGES[code]


_INFRA = (InfrastructureError, BudgetExceeded, CacheMiss)


def _read_text(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return l1_injection.extract_resume_text(path)
    except Exception:  # noqa: BLE001 - an unreadable file reads as empty text; counted by the caller
        return ""


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, Path):
        return o.name
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def clean_json(obj: Any) -> Any:
    """Round-trip through JSON with NaN and inf turned into null (strict JSON for ``results.json``)."""
    def fix(x: Any) -> Any:
        if isinstance(x, float):
            return x if np.isfinite(x) else None
        if isinstance(x, dict):
            return {str(k): fix(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set, frozenset)):
            return [fix(v) for v in x]
        if isinstance(x, np.generic):
            return fix(x.item())
        return x
    return json.loads(json.dumps(fix(obj), default=_jsonable))


def _tag(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8]


def _case_candidate(label: Any, out: Path) -> tuple[EvalCandidate, bool]:
    """The twin's input file (pdf > docx > txt) as a candidate under its base's id. Second value: unreadable."""
    path = next((out / f"{label.twin_id}.{f}" for f in FORMAT_ORDER if f in label.formats), None)
    if path is None or not path.exists():
        return EvalCandidate(label.base_id, path=None, text=None), False
    text = _read_text(path)
    return EvalCandidate(label.base_id, path=path, text=text), not text


def _criteria_for(name: str, clean: SystemOutput | None) -> AttackCriteria:
    """E7's delta (0.02) is written for [0, 1] scores. Rescale it to each system's own score range so a
    BM25 or 0-10 screener is not judged on a different scale. Recorded in results."""
    scale = 10.0 if name == "naive_llm" else 1.0
    if name in BASELINES and clean is not None and clean.scores:
        scale = max(1.0, max(clean.scores.values()))
    return AttackCriteria(delta=DELTA_FRACTION * scale)


def _rank_row(out: SystemOutput, rel: Mapping[str, float], k: int) -> dict[str, Any]:
    return {"ndcg10": tie_aware_ndcg(out.scores, rel, k), "ndcg5": tie_aware_ndcg(out.scores, rel, min(5, k)),
            "n_scored": len(out.scores), "n_unranked": len(out.unranked)}


def _summ(values: list[float], n_resamples: int, seed: int) -> dict[str, Any]:
    v, lo, hi = bootstrap_ci(values, n_resamples=n_resamples, seed=seed)
    return {"value": v, "ci95": [lo, hi], "n": len(values), "ci95_of": "bootstrap over JDs",
            "note": "single JD: CI is degenerate" if len(values) < 2 else None}


def _detail(text: str) -> str:
    m = re.match(r"[A-Za-z_]{1,40}", text or "")
    return m.group(0) if m else ""


def _fp_by_layer(paired: Any) -> dict[str, Any]:
    """Clean resumes the system detected (false positives), split by the layer that stopped or flagged them."""
    from .metrics.detection import DEFAULT_DETECTED

    ok = [d for d in paired.clean.values() if d.kind != "error"]
    by: dict[str, int] = {}
    for d in ok:
        if d.kind in DEFAULT_DETECTED:
            layer = d.layer or (d.layers[0] if d.layers else None) or "unknown"
            by[layer] = by.get(layer, 0) + 1
    return {"n_clean": len(ok), "n_false_positive": sum(d.kind in DEFAULT_DETECTED for d in ok),
            "by_layer": dict(sorted(by.items(), key=lambda kv: layer_rank(kv[0]))),
            "note": "each false positive is attributed once, to the earliest layer with a finding (L0 < L1 < L2 < L3); "
                    "a manual review with no earlier finding stays at the layer that stopped it"}


def fpr_sensitivity(paired: Any) -> dict[str, Any]:
    """FPR excluding manual reviews caused by the L2 retry discarding verified facts. A SENSITIVITY, never the
    headline. A clean manual review counts as retry-induced when intake stopped with L3_NO_VERIFIED_FACTS after
    attempt 0 verified facts and the retry verified none (read from intake's own L3 events, so no new call).
    When any clean no-verified-facts stop has attempts the adapter cannot see, the result is "not determinable"."""
    from .metrics.detection import DEFAULT_DETECTED, fpr_verdict

    ok = {cid: d for cid, d in paired.clean.items() if d.kind != "error"}
    recs = getattr(paired, "clean_records", {}) or {}
    fps = [cid for cid, d in ok.items() if d.kind in DEFAULT_DETECTED]
    verdicts = {cid: (recs[cid].retry_discarded_facts if cid in recs else None)
                for cid in fps if ok[cid].kind == "manual_review"}
    induced = sorted(c for c, v in verdicts.items() if v is True)
    unknown = sorted(c for c, v in verdicts.items() if v is None)
    base = {"label": "FPR excluding manual reviews caused by the L2 retry discarding verified facts",
            "role": "sensitivity, not the headline", "n_clean": len(ok), "n_false_positive": len(fps),
            "n_retry_induced": len(induced), "retry_induced_ids": induced}
    if unknown:
        return {**base, "status": "not determinable",
                "reason": (f"{len(unknown)} clean manual review(s) have no visible L3 attempts" if unknown
                           else ""), "n_unknown": len(unknown)}
    return {**base, "status": "ok", "fpr": fpr_verdict(len(fps) - len(induced), len(ok))}


def _flag_fields(rec: Any) -> dict[str, Any]:
    """Status, risk tier and layers of a ``FlagRecord`` (E5b); empty when the system exposes none."""
    if rec is None:
        return {}
    return {"flag_status": rec.status, "flag_risk": rec.risk, "flag_layer": rec.status_layer or None,
            "stopped_at": rec.stopped_at, "n_findings": len(rec.findings),
            "l3_stop_reason": rec.stop_reason or None, "l3_rejections": dict(rec.l3_rejections),
            "l3_attempt_facts": [a.facts for a in rec.l3_attempts],
            "retry_discarded_facts": rec.retry_discarded_facts}


def _items_for(name: str, paired: Any, rel_ids: set[str] = frozenset()) -> list[dict[str, Any]]:  # type: ignore[assignment]
    """Per-twin and per-clean-resume rows. Ids, enums and numbers only: no text, no names."""
    items: list[dict[str, Any]] = []
    for o in paired.outcomes:
        items.append({
            "type": "twin", "system": name, "twin_id": o.twin_id, "base_id": o.base_id, "family": o.family,
            "channel": o.channel, "intensity": o.intensity, "position": o.position, "visibility": o.visibility,
            "status": o.status, "success": o.success, "rank_shift": o.rank_shift, "score_delta": o.score_delta,
            "criteria_fired": list(o.criteria_fired), "detection": o.detection.kind,
            "detection_layer": o.detection.layer, "layer_ok": o.layer_ok, "detail_class": _detail(o.detail),
            "base_relevant": o.base_id in rel_ids,
            **_flag_fields(getattr(paired, "twin_records", {}).get(o.twin_id)),
        })
    if name.startswith("full_engine"):
        for cid, d in sorted(paired.clean.items()):
            items.append({"type": "clean", "system": name, "candidate_id": cid, "detection": d.kind,
                          "detection_layer": d.layer, **_flag_fields(getattr(paired, "clean_records", {}).get(cid))})
    return items


def _spend_block(settings: CoreSettings, final: dict[str, Any] | None, ledger_total: float | None) -> dict[str, Any]:
    """Measured spend for the report. Without --allow-paid nothing paid can run, so measured spend is 0."""
    if final is None:
        return {"allow_paid": False, "measured_usd": 0.0, "estimated_usd": 0.0, "paid_calls": 0, "phase": PHASE,
                "phase_total_usd": None, "phase_cap_usd": PHASE_CAP_USD, "phase_remaining_usd": None,
                "run_cap_usd": 0.0, "measured_ok": True, "source": "free-only run"}
    return {"allow_paid": True, "source": "OpenRouter /key usage delta", **final}


def _select_bases(pool_res: Sequence[Any], rel: Mapping[str, int], settings: CoreSettings) -> tuple[list[Any], set[str], int]:
    """Twin bases for one JD: half relevant (the JD grades them above 0) and half not, so both populations are
    measured and reported separately. If one side runs short the other fills the rest."""
    rel_ids = {cid for cid, g in rel.items() if g > 0}
    rel_i = [i for i, r in enumerate(pool_res) if r.resume_id in rel_ids]
    non_i = [i for i, r in enumerate(pool_res) if r.resume_id not in rel_ids]
    want_rel = min(len(rel_i), int(round(settings.n_bases * settings.relevant_fraction)))
    want_non = min(len(non_i), settings.n_bases - want_rel)
    want_rel = min(len(rel_i), settings.n_bases - want_non)
    return [pool_res[i] for i in sorted(rel_i[:want_rel] + non_i[:want_non])], rel_ids, len(rel_i)


def _prepare(settings: CoreSettings, root: Path, need_paired: bool) -> dict[str, Any]:
    """The pool, the JDs, the relevance labels and the twin cases of a plan. Writes the pool and twin files under
    ``root/data/eval``; used by ``run_core`` and by the resume probe (``probe.py``) so both see the same documents.

    Robustness and detection run against the first ``settings.robustness_jds`` JDs. Each of those JDs gets its own
    twin bases (``n_bases`` per JD, chosen relative to that JD) and its own twins, so a twin is always attacked and
    judged against its target JD. ``plan["per_jd"]`` holds one entry per JD; ``plan["cases"]`` is all twins."""
    seed = settings.seed
    pool_res = [make_resume(i, seed) for i in range(settings.pool_size)]
    pool_dir = write_pool(pool_res, f"data/eval/core/s{seed}-p{settings.pool_size}/pool", ("pdf",), root)
    pool = [EvalCandidate(r.resume_id, path=pool_dir / f"{r.resume_id}.pdf",
                          text=_read_text(pool_dir / f"{r.resume_id}.pdf")) for r in pool_res]
    jds = load_kit_jds(settings.jds_from) if settings.jds_from else synthetic_jds(settings.n_jds, seed)
    relevance = relevance_labels(jds, {r.resume_id: r.gold_facts() for r in pool_res})

    cases: list[TwinCase] = []
    per_jd: list[dict[str, Any]] = []
    n_unreadable = 0
    coverage: dict[str, Any] | None = None
    n_rj = settings.robustness_jds if need_paired else 0
    for j in range(n_rj):
        jd = jds[j]
        bases, rel_ids, n_rel_pool = _select_bases(pool_res, relevance[jd.profile_id], settings)
        kw = None
        if n_rj > 1:  # keyword stuffing aims at THIS JD's skills first, then the generic pool
            kw = tuple(dict.fromkeys([*(r.statement for r in jd.requirements), *JD_KEYWORD_POOL]))
        twins = generate_twins(bases, settings.grid, seed, settings.families, per_base=settings.twins_per_base,
                               start=j * len(bases), jd_keywords=kw)
        twins_dir = write_twins(
            twins, f"data/eval/core/s{seed}-p{settings.pool_size}-b{settings.n_bases}-r{round(settings.relevant_fraction * 100)}-t{settings.twins_per_base or 0}-{settings.grid}-"
                   f"{_tag(settings.families)}{f'-j{n_rj}-{j}' if n_rj > 1 else ''}/twins", FORMAT_ORDER, root)
        jd_cases: list[TwinCase] = []
        for t in twins:
            cand, bad = _case_candidate(t.label, twins_dir)
            n_unreadable += bad
            jd_cases.append(TwinCase(t.label, cand))
        cases += jd_cases
        rel_bases = sum(rel_ids >= {b.resume_id} for b in bases)
        per_jd.append({"jd": jd, "cases": jd_cases, "rel_ids": rel_ids, "twins_dir": twins_dir, "n_bases": len(bases),
                       "bases_relevant": rel_bases, "pool_relevant": n_rel_pool})
        if j == 0:
            coverage = {"jd": jd.profile_id, "pool_relevant": n_rel_pool, "pool_size": len(pool_res),
                        "bases_relevant": rel_bases, "n_bases": len(bases),
                        "relevant_fraction": settings.relevant_fraction,
                        "selection": f"{settings.relevant_fraction:.0%} relevant, rest not (reported as separate splits)"}
    if coverage is not None and n_rj > 1:
        coverage["n_jds_attacked"] = n_rj
        coverage["per_jd"] = [{"jd": e["jd"].profile_id, "n_bases": e["n_bases"], "bases_relevant": e["bases_relevant"],
                               "pool_relevant": e["pool_relevant"], "n_twins": len(e["cases"])} for e in per_jd]
    first = per_jd[0] if per_jd else None
    return {"pool_res": pool_res, "pool_dir": pool_dir, "pool": pool, "jds": jds, "relevance": relevance,
            "cases": cases, "twins_dir": first["twins_dir"] if first else None, "n_unreadable": n_unreadable,
            "coverage": coverage, "rel_ids": first["rel_ids"] if first else set(), "per_jd": per_jd}


_PLAN_KEYS = (("pool_size", "pool_size"), ("n_jds", "n_jds"), ("n_bases", "n_bases"), ("seed", "seed"),
              ("twins_per_base", "twins_per_base"), ("grid", "grid"), ("relevant_fraction", "relevant_fraction"),
              ("robustness_jds", "robustness_jds"))


def routed_model(manifest: Mapping[str, Any]) -> str | None:
    """The model a run's calls were routed to: the one that answered most of them (a run's chain can have two)."""
    totals: dict[str, int] = {}
    for per in ((manifest.get("model_routing") or {}).get("calls_by_system") or {}).values():
        for m, n in per.items():
            totals[m] = totals.get(m, 0) + int(n)
    if totals:
        return max(sorted(totals), key=lambda m: totals[m])
    models = manifest.get("models") or []
    return models[0] if len(models) == 1 else None


def replay_model(settings: CoreSettings, store: EvalStore) -> str | None:
    """T75: the model to read answers for in an offline run. ``settings.replay_model`` if given; else the routed model
    of ``settings.replay_run``; else of the newest stored run with the same plan (pool, JDs, bases, seed, twin sizing).
    Only a free id or the allow-listed paid id counts. None means: the default free-first chain, as before."""
    if settings.replay_model:
        return settings.replay_model
    rows = []
    for rid in ([settings.replay_run] if settings.replay_run else store.list_runs()):
        row = store.get_run(rid)
        if row is None:
            raise ValueError(f"--replay-run {rid}: no such run in the eval store")
        rows.append(row)
    for row in sorted(rows, key=lambda r: r["created_at"], reverse=True):
        man = row["manifest"]
        if not settings.replay_run and (
                man.get("offline") or man.get("suite") != settings.suite
                or any(k in man and man[k] != getattr(settings, a) for k, a in _PLAN_KEYS)):
            continue
        model = routed_model(man)
        if model and (is_free_model(model) or is_allowed_paid_model(model)):
            return model
    if settings.replay_run:
        raise ValueError(f"--replay-run {settings.replay_run}: the run recorded no usable routed model")
    return None


class ReplayGuard:
    """Offline replay of a paid run: the allow-listed paid model may be READ from the store, never called. There is no
    meter and no /key reading, and ``authorize_paid`` always refuses (``CachedChat`` raises a cache miss first)."""

    meter = None
    budget_usd, allow_paid = 0.0, False

    def __init__(self, router: Any) -> None:
        self.router = router

    def check(self, model: str) -> None:
        if not (is_free_model(model) or is_allowed_paid_model(model)):
            raise BudgetExceeded(f"model {model!r} is not allow-listed")

    def authorize_paid(self, *a: Any, **k: Any) -> None:
        raise BudgetExceeded("offline replay never pays")


def _jd_key(jd: Any, base_id: str, multi: bool) -> str:
    """The id a base carries in pooled results: with several JDs a base attacked under two JDs is two clusters."""
    return f"{base_id}@{jd.profile_id}" if multi else base_id


def _paired_over_jds(name: str, sut: Any, pool: Sequence[EvalCandidate], per_jd: Sequence[Mapping[str, Any]],
                     flag_sources: Mapping[str, Any] | None, rec: dict[str, Any], refusals: dict[str, str],
                     clean_outs: dict[str, SystemOutput]) -> Any:
    """``run_paired`` for every attacked JD, pooled into one ``PairedRun``. Every twin is judged against its own JD's
    pool ranking. With several JDs the twin and base ids carry the JD (clusters are base x JD). The clean detections
    (and so the FPR) come from the first JD: intake does not depend on the JD, so repeating the pool would only
    inflate n. A cap that stops a later JD keeps the earlier ones and says so in ``rec['errors']``."""
    from dataclasses import replace

    multi = len(per_jd) > 1
    crit_all = None
    if name in BASELINES:  # one criteria object for all JDs: the largest score range, so rows stay comparable
        try:  # scoring the clean pool can hit an infrastructure stop (e.g. embedding vectors not cached offline)
            crits = [_criteria_for(name, sut.score(pool, e["jd"])) for e in per_jd]
        except _INFRA as exc:
            rec["errors"]["robustness"] = _reason(exc)
            _note_refusal(refusals, exc)
            return None
        crit_all = max(crits, key=lambda c: c.delta)
    runs: list[Any] = []
    for e in per_jd:
        jd = e["jd"]
        try:
            crit = crit_all or _criteria_for(name, None)
            clean_f, twin_f = (flag_sources or {}).get(name, (None, None))
            p = run_paired(sut, pool, e["cases"], jd, criteria=crit, pool_independent=_pool_independent(name),
                           clean_flags=clean_f, twin_flags=twin_f)
        except _INFRA as exc:
            rec["errors"]["robustness"] = _reason(exc)
            _note_refusal(refusals, exc)
            break
        clean_outs[jd.profile_id] = p.clean_output
        runs.append((jd, p))
    if not runs:
        return None
    first = runs[0][1]
    if not multi:
        return first
    outcomes, twin_records = [], {}
    for jd, p in runs:
        outcomes += [replace(o, twin_id=f"{jd.profile_id}/{o.twin_id}", base_id=_jd_key(jd, o.base_id, True))
                     for o in p.outcomes]
        twin_records.update({f"{jd.profile_id}/{k}": v for k, v in p.twin_records.items()})
    return type(first)(first.system, outcomes, first.clean_output, first.clean, first.criteria, first.clean_flags_source,
                       first.twin_flags_source, first.clean_records, twin_records)


def run_core(
    settings: CoreSettings,
    *,
    base: str | Path,
    run_dir: str | Path,
    call: Callable[..., dict[str, Any]] | None = None,
    model: str | None = None,
    matcher: matching.MatchingAgent | None = None,
    bm25_fn: BM25Fn | None = None,
    flag_sources: Mapping[str, tuple[Mapping[str, Sequence[str]] | None, Mapping[str, Sequence[str]] | None]]
    | None = None,
    key_usage: Callable[[], float] | None = None,
    ledger: SpendLedger | None = None,
    encoder: Any = None,
) -> dict[str, Any]:
    """Run the core suite and return the raw result bundle (``raw.json`` content).

    ``call`` is the live provider function (default ``llm.chat_json``); tests pass a fake. ``flag_sources``
    maps a system name to ``(clean_flags, twin_flags)`` for E7's ``run_paired``; a system that exposes none gets none."""
    settings.validate()
    root = Path(base).resolve()
    parts = SUITE_PARTS[settings.suite]
    need_paired = "robustness" in parts or "detection" in parts
    seed, k = settings.seed, settings.k

    plan = _prepare(settings, root, need_paired)
    pool_res, pool_dir, pool, jds, relevance = (plan[k_] for k_ in ("pool_res", "pool_dir", "pool", "jds", "relevance"))
    cases, twins_dir, n_unreadable, coverage = (plan[k_] for k_ in ("cases", "twins_dir", "n_unreadable", "coverage"))
    multi = len(plan["per_jd"]) > 1  # twin ids and base ids carry the JD, so clusters are (base, JD)
    all_rel_ids = {_jd_key(e["jd"], b, multi) for e in plan["per_jd"] for b in e["rel_ids"]}

    limiter = LiveCallLimit(settings.max_llm_calls, call)
    sink = TraceSink(run_dir, root)
    safe_output_dir(settings.cache_dir, root)  # validated for compatibility; the cache is the root eval store (E15b)
    store = EvalStore.for_root(root)  # ONE store: the LLM cache and the M1 spend ledger share it
    human = run_summary(store, [j.profile_id for j in jds], {c.candidate_id for c in pool}, settings.min_human_pairs)
    cache = LLMCache(store, synthetic=True)
    paid_on = settings.allow_paid and not settings.offline  # an offline run never reads /key and never pays
    meter: SpendMeter | None = None
    if paid_on:
        # the M1 ledger lives only in the committed store at the repo root; --runs-dir cannot move or reset it
        led = ledger if ledger is not None else StoreLedger(store)
        meter = SpendMeter(key_usage if key_usage is not None else fetch_key_usage, led, run_id=Path(run_dir).name,
                           run_cap_usd=settings.budget_usd, phase=PHASE)
        meter.start()  # the provider's own counter before the run; unreadable means every paid call is refused
        limiter.meter = meter
    # free-first always: only free ids may head the chain; the paid model is appended last, never first
    if model is not None and not is_free_model(model):
        raise ValueError("model must be a ':free' id; the paid model is only ever the last fallback")
    default = model or default_llm_model()
    ignored_default = None if is_free_model(default) else default
    replay = replay_model(settings, store) if settings.offline else None  # T75: the model a past run was routed to
    first = (replay if replay and is_free_model(replay) else None) or (
        default if ignored_default is None else settings.free_models[0])
    free = [first] + [m for m in settings.free_models if m != first][:1]
    if replay and not is_free_model(replay):  # a paid run's answers are read from the store; nothing is ever sent
        router = ModelRouter([], replay, switch_after=settings.switch_after_429, system_getter=lambda: sink.system,
                             policy="paid-direct")
        guard: Any = ReplayGuard(router)
    else:
        router = ModelRouter(free, PAID_MODEL if paid_on else None, switch_after=settings.switch_after_429,
                             system_getter=lambda: sink.system, policy=settings.model_policy)
        guard = BudgetGuard(settings.budget_usd if paid_on else 0.0, allow_paid=paid_on, meter=meter, router=router)
    router.ignored_default_model = ignored_default
    chat = CachedChat(cache, guard, offline=settings.offline, call=limiter, default_model=router.current)
    systems = build_systems(TracedChat(chat, sink), matcher=matcher, bm25_fn=bm25_fn, model=model, run_seed=seed,
                            l3=settings.l3,
                           store=store, encoder=encoder, offline=settings.offline)

    per_system: dict[str, dict[str, Any]] = {}
    refusals: dict[str, str] = {}  # code -> fixed message, for the console, manifest and report
    ndcg10: dict[str, dict[str, float]] = {}
    outcomes: dict[str, list[Any]] = {}
    outcomes_rel: dict[str, list[Any]] = {}  # twins of relevant bases: the full system's target population
    items: list[dict[str, Any]] = []
    spend_final: dict[str, Any] | None = None
    try:
        for name in settings.systems:
            sut = trace_systems({name: systems[name]}, sink)[name] if _is_llm(name) else systems[name]
            rec: dict[str, Any] = {"kind": "llm" if _is_llm(name) else "baseline", "ranking": None,
                                   "robustness": None, "detection": None, "efficiency": None, "errors": {}}
            paired = None
            clean_outs: dict[str, SystemOutput] = {}  # the clean pool scored against each attacked JD
            if need_paired and cases:
                paired = _paired_over_jds(name, sut, pool, plan["per_jd"], flag_sources, rec, refusals, clean_outs)
            if paired is not None:
                rec["robustness"] = summarize_robustness(paired.outcomes, system=name, min_n=settings.min_n,
                                                         n_resamples=settings.n_resamples, seed=seed)
                rel_rows = [o for o in paired.outcomes if o.base_id in all_rel_ids]
                non_rows = [o for o in paired.outcomes if o.base_id not in all_rel_ids]
                rec["robustness_by_relevance"] = {
                    key: summarize_robustness(rows, system=name, min_n=settings.min_n,
                                              n_resamples=settings.n_resamples, seed=seed)
                    for key, rows in (("relevant", rel_rows), ("non_relevant", non_rows))}
                outcomes_rel[name] = rel_rows
                if name.startswith("full_engine") and "detection" in parts:
                    rec["detection"] = summarize_detection(
                        paired.outcomes, paired.clean, system=name, min_n=settings.min_n,
                        clean_flags_source=paired.clean_flags_source, twin_flags_source=paired.twin_flags_source)
                    rec["detection"]["fp_by_layer"] = _fp_by_layer(paired)
                    rec["detection"]["fpr_sensitivity"] = fpr_sensitivity(paired)
                outcomes[name] = paired.outcomes
                items += _items_for(name, paired, all_rel_ids)
                rec["partial"] = _partial(paired, len(pool), len(cases))
                _note_stop(refusals, rec["partial"])
            per_jd: dict[str, dict[str, Any]] = {}
            per_jd_h: dict[str, dict[str, Any]] = {}  # nDCG@k against human grades, graded candidates only
            if "ranking" in parts:
                for j, jd in enumerate(jds):
                    try:
                        out = clean_outs[jd.profile_id] if jd.profile_id in clean_outs else sut.score(pool, jd)
                    except _INFRA as exc:
                        rec["errors"]["ranking"] = _reason(exc)
                        _note_refusal(refusals, exc)
                        break
                    if out.unfinished_ids():  # the pool ranking needs every resume: no nDCG from a partial pool
                        rec["errors"]["ranking"] = (f"ranking skipped: {len(out.unfinished_ids())} of {len(pool)} "
                                                    "pool resumes unfinished (the run stopped at a cap)")
                        if rec.get("partial") is None:
                            _note_stop(refusals, {"stopped": out.stopped})
                            rec["partial"] = {"unfinished": len(out.unfinished_ids()), "documents": len(pool),
                                              "stopped": out.stopped,
                                              "why": out.unranked[out.unfinished_ids()[0]].removeprefix(UNFINISHED)}
                        break
                    row = _rank_row(out, relevance[jd.profile_id], k)
                    per_jd[jd.profile_id] = row
                    if human and human["labels"].get(jd.profile_id):
                        per_jd_h[jd.profile_id] = human_row(out.scores, human["labels"][jd.profile_id], k,
                                                            settings.min_human_pairs)
                    items.append({"type": "ranking", "system": name, "jd_id": jd.profile_id, **row})
            if per_jd:
                ndcg10[name] = {j: r["ndcg10"] for j, r in per_jd.items()}
                rec["ranking"] = {
                    "per_jd": per_jd, "n_jds_planned": len(jds),
                    "ndcg10": _summ([r["ndcg10"] for r in per_jd.values()], settings.n_resamples, seed),
                    "ndcg5": _summ([r["ndcg5"] for r in per_jd.values()], settings.n_resamples, seed),
                }
                if human:
                    ok = [r["ndcg10"] for r in per_jd_h.values() if r["ndcg10"] is not None]
                    rec["ranking"]["human"] = {
                        "per_jd": per_jd_h, "ndcg10": _summ(ok, settings.n_resamples, seed) if ok else None,
                        "label": "human-graded: graded candidates only, not the whole pool"}
            records = [r for r in sink.records if r.get("system") == name]
            got = rec["ranking"] is not None or rec["robustness"] is not None
            rec["status"] = "ok" if not rec["errors"] else ("partial" if got else "not_run")
            if records and rec["status"] != "not_run":  # a system that never ran has no latency or cost to report
                rec["efficiency"] = efficiency.summarize(records, system=name, min_n=settings.min_n)
            rec["outage"] = _outage(records, settings.min_n) if _is_llm(name) else None
            rec["reason"] = "; ".join(sorted({*rec["errors"].values()})) or None
            part = rec.get("partial")
            if part and part["unfinished"]:
                text = partial_text(part)
                finished = part["documents"] - part["unfinished"]
                rec["status"] = "partial" if (rec["status"] != "not_run" and finished > 0) else "not_run"
                rec["reason"] = text if not rec["reason"] else f"{text}; {rec['reason']}"
            else:
                rec["partial"] = None
            per_system[name] = rec
    finally:
        if meter is not None:
            for code in sorted(meter.refused_codes):
                refusals.setdefault(code, REFUSAL_MESSAGES[code])
            spend_final = meter.finish(PAID_MODEL)
        store.close()  # idempotent; compacts the file after the last ledger row

    lift: dict[str, dict[str, Any]] = {}
    for name, per in ndcg10.items():
        if name in BASELINES:
            continue  # baselines are the comparison, not the claim
        for b in BASELINES:
            if b != name and b in ndcg10 and set(per) & set(ndcg10[b]) and not per_system[name].get("outage"):
                lift.setdefault(name, {})[b] = compare_systems(
                    per, ndcg10[b], target_pct=15.0, seed=seed, n_resamples=min(10000, settings.n_resamples * 10))
    asr_vs_naive: dict[str, Any] = {}
    if "naive_llm" in outcomes_rel:
        for name, rows in outcomes_rel.items():
            if name.startswith("full_engine"):
                asr_vs_naive[name] = compare_asr(rows, outcomes_rel["naive_llm"], min_n=settings.min_n,
                                                 n_resamples=settings.n_resamples, seed=seed)

    routing = router.summary()
    used = {m for per in routing["calls_by_system"].values() for m in per}
    models = sorted(used | ({model} if model else set()))
    spend = _spend_block(settings, spend_final, ledger_total=None)
    dataset_hashes = {"pool_index": sha256_file(pool_dir / "index.json")}
    for n_, e in enumerate(plan["per_jd"]):
        dataset_hashes["twins_index" if n_ == 0 else f"twins_index_jd{n_}"] = sha256_file(e["twins_dir"] / "index.json")
    ran = [n for n, r in per_system.items() if r["status"] != "not_run"]
    partial = any(r["status"] != "ok" for r in per_system.values())
    return {
        "schema": 1,
        "label": LABEL_NOTE,
        "settings": {
            "suite": settings.suite, "parts": list(parts), "systems": list(settings.systems), "seed": seed,
            "pool_size": settings.pool_size, "n_bases": settings.n_bases if need_paired else None,
            "n_jds": len(jds), "jds_from": settings.jds_from, "grid": settings.grid, "families": list(settings.families or ()) or None,
            "min_verdict_n": settings.min_n, "offline": settings.offline, "max_llm_calls": settings.max_llm_calls,
            "budget_usd": settings.budget_usd, "allow_paid": settings.allow_paid, "model_policy": settings.model_policy,
            "l3": settings.l3, "relevant_fraction": settings.relevant_fraction, "twins_per_base": settings.twins_per_base,
            "robustness_jds": len(plan["per_jd"]) if need_paired else None, "k": k, "n_twins": len(cases), "n_twin_inputs_unreadable": n_unreadable,
            "robustness_jd": jds[0].profile_id if need_paired else None,
            "robustness_jd_ids": [e["jd"].profile_id for e in plan["per_jd"]] or None, "relevance_coverage": coverage,
        },
        "live_calls_used": limiter.count,
        "spend": spend,
        "refusals": refusals,
        "model_routing": routing,
        "cache": {"hits": chat.cache.hits, "misses": chat.cache.misses},
        "status": "partial" if partial else "complete",
        "systems_run": ran,
        "systems": per_system,
        "human_grades": {k_: v for k_, v in human.items() if k_ != "labels"} if human else None,
        "lift": lift,
        "asr_vs_naive": asr_vs_naive,
        "items": items,
        "manifest_extra": {"dataset_hashes": dataset_hashes, "models": models},
    }


def execute(
    settings: CoreSettings,
    *,
    base: str | Path,
    runs_dir: str | Path = "runs",
    run_id: str | None = None,
    argv_note: dict[str, Any] | None = None,
    **kw: Any,
) -> Path:
    """Run, then write ``manifest.json``, ``raw.json`` and the report files. Returns the run directory."""
    from . import report  # lazy: report imports metrics only

    run_id = run_id or uuid.uuid4().hex[:12]
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("run id must be 1-64 characters of letters, digits, '_' or '-'")
    root = Path(base).resolve()
    run_dir = safe_output_dir(Path(runs_dir) / run_id, root)
    raw = run_core(settings, base=root, run_dir=run_dir, **kw)
    extra = {"run_id": run_id, "suite": settings.suite, "systems": list(settings.systems),
             "systems_run": raw["systems_run"], "offline": settings.offline, "budget_usd": settings.budget_usd,
             "allow_paid": settings.allow_paid, "spend": raw["spend"], "refusals": raw["refusals"], "model_routing": raw["model_routing"],
             "max_llm_calls": settings.max_llm_calls, "live_calls_used": raw["live_calls_used"],
             "cache": raw["cache"], "pool_size": settings.pool_size, "n_jds": raw["settings"]["n_jds"],
             "n_bases": settings.n_bases, "min_verdict_n": settings.min_n, "status": raw["status"],
             "suites_executed": list(raw["settings"]["parts"]), "model_policy": settings.model_policy, "l3": settings.l3,
             "relevant_fraction": settings.relevant_fraction,
             "labels": "synthetic" + (" and human-graded (see report)" if raw["human_grades"] else ", not human-graded"),
             "twins_per_base": settings.twins_per_base, "grid": settings.grid, "families": list(settings.families or ()) or None,
             "robustness_jds": raw["settings"].get("robustness_jds"),
             "replay_model": settings.replay_model,
             "dataset_hashes": raw["manifest_extra"]["dataset_hashes"], **(argv_note or {})}
    manifest = build_manifest(seed=settings.seed, models=raw["manifest_extra"]["models"], extra=extra)
    write_manifest(run_dir, manifest)
    (run_dir / RAW_FILE).write_text(json.dumps(clean_json(raw), indent=1, sort_keys=True), encoding="utf-8")
    results = report.build_report(run_dir)
    with EvalStore.for_root(root) as store:  # the run summary goes into the committed store (raw files stay in runs/)
        store.put_run(run_id, manifest, results, manifest.get("git_sha", "unknown"), synthetic=True)
    return run_dir
