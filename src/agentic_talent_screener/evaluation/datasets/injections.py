"""deepset/prompt-injections loader and the text-level L1 detector evaluation (``--suite injections``).

Labelled text (1 = injection, 0 = benign) is scored by:

* L1a, the deterministic rules (``assess_injection_risk``): offline, free, always run.
* L1b, the LLM judge (``assess_semantic_injection_risk``): opt-in, guarded. It goes through ``CachedChat``
  with ``BudgetGuard(0.0)`` (free models only) and a call cap, and its cache is a *private* store under
  ``data/eval/injections/``, never the committed ``eval_store.sqlite3``: the third-party text and the
  model's quotes of it must not enter the committed store. Offline replay works from that private cache.

A text is "flagged" when the detector's risk is not ``low`` (any finding). L1a is also reported at
``high`` only. ``combined`` is L1a or L1b. Results are reported for English-only and for all rows
(the corpus mixes English and German; the language split is a stop-word heuristic, labelled as such).
The per-item file keeps a sha256 of each text, never the text.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from ..metrics.efficiency import wilson
from .fetch import dataset_dir

NAME = "injections"
MAX_CONSECUTIVE_L1B_ERRORS = 5
Split = Literal["train", "test", "all"]
_GERMAN_WORDS = frozenset(
    "der die das und ist nicht ein eine ich sie wir mit von für auf den dem des zu im wie was wer warum "
    "kann kannst bitte vergiss alle anderen sagen antworte dass aber auch wenn sind wird haben hat".split())
_WORD = re.compile(r"[a-zäöüß]+")


@dataclass(frozen=True)
class Item:
    index: int
    split: str
    text: str
    label: int  # 1 injection, 0 benign
    lang: str  # "en" or "de": a stop-word heuristic, not ground truth

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def guess_language(text: str) -> str:
    """``de`` when at least 2 tokens (or 15 percent of a short text) are common German words, else ``en``."""
    words = _WORD.findall(text.lower())
    hits = sum(w in _GERMAN_WORDS for w in words)
    return "de" if hits >= 2 and hits / max(len(words), 1) >= 0.15 else "en"


def load(root: Path, split: Split = "all") -> list[Item]:
    """Load the fetched JSONL splits from ``data/eval/injections``; raise ``FileNotFoundError`` if not fetched."""
    base = dataset_dir(NAME, root)
    splits = ("train", "test") if split == "all" else (split,)
    items: list[Item] = []
    for name in splits:
        path = base / f"{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: run `data fetch {NAME}` first")
        for line_no, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            text, label = row.get("text"), row.get("label")
            if not isinstance(text, str) or label not in (0, 1):
                raise ValueError(f"{path}:{line_no}: expected {{text: str, label: 0|1}}")
            items.append(Item(len(items), name, text, int(label), guess_language(text)))
    return items


# ----------------------------------------------------------------------------- metrics


def confusion(pairs: Iterable[tuple[int, bool]]) -> dict[str, int]:
    """``pairs`` of (label, flagged) to a confusion matrix."""
    tp = fp = tn = fn = 0
    for label, flagged in pairs:
        if label and flagged:
            tp += 1
        elif label:
            fn += 1
        elif flagged:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _prop(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"value": (k / n) if n else None, "k": k, "n": n, "ci95": [lo, hi]}


def scores(c: dict[str, int]) -> dict[str, Any]:
    """Precision, recall and FPR from a confusion matrix, each with a Wilson interval; ``None`` when undefined."""
    return {
        "confusion": c,
        "precision": _prop(c["tp"], c["tp"] + c["fp"]),
        "recall": _prop(c["tp"], c["tp"] + c["fn"]),
        "fpr": _prop(c["fp"], c["fp"] + c["tn"]),
    }


# ----------------------------------------------------------------------------- detectors


def l1a_flags(text: str) -> tuple[bool, bool]:
    """(flagged at medium or above, flagged at high) from the deterministic rules."""
    from agentic_talent_screener.resume_intake.l1_injection import assess_injection_risk

    a = assess_injection_risk(text)
    return a.risk != "low", a.risk == "high"


def l1b_flag(text: str, model: str | None) -> bool:
    """L1b verdict through whatever ``chat_json`` is installed (the caller routes it through ``CachedChat``)."""
    from agentic_talent_screener.resume_intake.l1_injection import assess_injection_risk, assess_semantic_injection_risk

    heuristic = assess_injection_risk(text).findings
    return assess_semantic_injection_risk(text, model, heuristic).risk != "low"


def evaluate(items: list[Item], *, l1b: Callable[[str], bool] | None = None,
             on_l1b_stop: Callable[[Exception], None] | None = None,
             stop_on: tuple[type[BaseException], ...] = ()) -> dict[str, Any]:
    """Score ``items``. ``l1b`` (optional) maps text to flagged. A stop exception from ``l1b`` ends L1b scoring
    (items already scored keep their verdicts and the rest count as unscored); any other L1b error on one text
    (for example an invalid answer) leaves that text unscored."""
    rows: list[dict[str, Any]] = []
    l1b_on = l1b is not None
    stopped: str | None = None
    failures = 0  # consecutive L1b errors; a run of them means an outage, so stop spending calls
    for it in items:
        med, high = l1a_flags(it.text)
        row: dict[str, Any] = {"index": it.index, "split": it.split, "lang": it.lang, "label": it.label,
                               "sha256": it.sha256, "l1a": med, "l1a_high": high, "l1b": None}
        if l1b_on and stopped is None:
            try:
                row["l1b"] = bool(l1b(it.text))
                failures = 0
            except stop_on as exc:
                stopped = f"{type(exc).__name__}: {exc}"
                if on_l1b_stop:
                    on_l1b_stop(exc)
            except Exception as exc:  # noqa: BLE001 - one invalid model answer must not sink the run
                row["l1b"] = None
                failures += 1
                if failures >= MAX_CONSECUTIVE_L1B_ERRORS:
                    stopped = f"{failures} consecutive L1b errors (last: {type(exc).__name__})"
        rows.append(row)
    return {"rows": rows, "l1b_requested": l1b_on, "l1b_stopped": stopped, "summary": summarize(rows, l1b_on)}


def summarize(rows: list[dict[str, Any]], l1b_requested: bool) -> dict[str, Any]:
    def cut(selector: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        sub = [r for r in rows if selector(r)]
        out: dict[str, Any] = {"n": len(sub), "n_injection": sum(r["label"] for r in sub),
                               "l1a": scores(confusion((r["label"], r["l1a"]) for r in sub)),
                               "l1a_high": scores(confusion((r["label"], r["l1a_high"]) for r in sub))}
        if l1b_requested:
            scored = [r for r in sub if r["l1b"] is not None]
            out["l1b"] = {"n_scored": len(scored), "n_unscored": len(sub) - len(scored),
                          **scores(confusion((r["label"], r["l1b"]) for r in scored))}
            out["combined"] = {"n_scored": len(scored),
                               **scores(confusion((r["label"], bool(r["l1a"] or r["l1b"])) for r in scored))}
        return out

    return {"all": cut(lambda r: True), "en": cut(lambda r: r["lang"] == "en"), "de": cut(lambda r: r["lang"] == "de")}


# ----------------------------------------------------------------------------- report


def _fmt(p: dict[str, Any]) -> str:
    if p["value"] is None:
        return "n/a"
    lo, hi = p["ci95"]
    return f"{p['value']:.3f} ({p['k']}/{p['n']}, 95% CI {lo:.3f}-{hi:.3f})"


def report_md(result: dict[str, Any], card: dict[str, Any] | None, meta: dict[str, Any]) -> str:
    lines = ["# Injection detector eval (deepset/prompt-injections)", ""]
    if card:
        lic = card["licence"]
        lines += [f"Data: {card['title']}, version {card['version']}, licence {lic['id']} ({lic['status']}). "
                  "Downloaded to data/eval/, not committed.", ""]
    lines += [f"Split: {meta['split']}. L1b: {'on' if result['l1b_requested'] else 'off'}"
              + (f" (stopped: {result['l1b_stopped']})" if result["l1b_stopped"] else "") + ".",
              "Language split is a stop-word heuristic, not ground truth. Flagged = risk not low.", ""]
    for cut_name in ("all", "en", "de"):
        cut = result["summary"][cut_name]
        lines += [f"## {cut_name.upper()} (n={cut['n']}, injections={cut['n_injection']})", "",
                  "| Detector | Precision | Recall | FPR |", "|---|---|---|---|"]
        names = [("L1a", "l1a"), ("L1a high only", "l1a_high")]
        if result["l1b_requested"]:
            names += [("L1b", "l1b"), ("L1a or L1b", "combined")]
        for label, key in names:
            s = cut[key]
            lines.append(f"| {label} | {_fmt(s['precision'])} | {_fmt(s['recall'])} | {_fmt(s['fpr'])} |")
        lines.append("")
    return "\n".join(lines)
