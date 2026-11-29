"""Human relevance grades (R44, M2-5b): import a graded sheet, inter-rater agreement, labels for the ranking eval.

The sheet is the grading kit's ``relevance_sheet.csv`` (schema in ``grading-kit/README.md``). Ids are synthetic-pool
ids (``S-0141``), never personal data. Grades are 0-3; the working label of a pair is the adjudicated value
(``agreed=N`` in the notes) if present, else the mean of the two graders, else nothing (pending or partial).
Import is all-or-nothing and re-runnable: the same sheet imported twice leaves the same rows.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HEADER = ["pair_id", "jd_id", "candidate_id", "resume_file", "grader_1", "grader_2", "notes"]
MAX_NOTES = 500
GRADES = (0, 1, 2, 3)
LABEL_HUMAN, LABEL_SYNTHETIC = "human-graded", "synthetic labels"
_PAIR, _JD, _CAND = re.compile(r"P\d{2}"), re.compile(r"JD\d{2}"), re.compile(r"S-\d{4}")
_AGREED = re.compile(r"\bagreed=([0-3])\b")


class SheetRejected(ValueError):
    """The sheet failed validation; ``errors`` lists every problem as ``line N (pair): reason``."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__(f"sheet rejected, {len(errors)} problem(s): " + "; ".join(errors[:5])
                         + (" ..." if len(errors) > 5 else ""))
        self.errors = errors


def _read(path: Path) -> list[list[str]]:
    text = Path(path).read_text(encoding="utf-8-sig")  # a BOM is tolerated; newline handling is csv's
    return list(csv.reader(io.StringIO(text, newline="")))


def _grade(cell: str, where: str, errors: list[str]) -> int | None:
    cell = cell.strip()
    if cell == "":
        return None
    if cell not in {"0", "1", "2", "3"}:  # "2.0", "-1", "4", "=1+1" and words all fail here
        errors.append(f"{where}: grade {cell[:20]!r} is not an integer 0-3")
        return None
    return int(cell)


def parse_sheet(path: str | Path, issued: str | Path | None = None) -> list[dict[str, Any]]:
    """Validate ``path`` and return its rows. ``issued`` (the untouched kit sheet) pins jd_id/candidate_id and the
    set of pair ids. Raises ``SheetRejected`` with every problem found. Notes are kept as text (a leading
    ``= + - @`` is never evaluated; nothing here writes a spreadsheet)."""
    rows = _read(Path(path))
    if not rows or [c.strip() for c in rows[0]] != HEADER:
        raise SheetRejected([f"line 1: header must be exactly {','.join(HEADER)}"])
    ref: dict[str, tuple[str, str]] | None = None
    if issued is not None:
        ref = {r["pair_id"]: (r["jd_id"], r["candidate_id"]) for r in parse_sheet(issued)}
    errors: list[str] = []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line, cells in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in cells):
            continue
        if len(cells) != len(HEADER):
            errors.append(f"line {line}: expected {len(HEADER)} columns, got {len(cells)}")
            continue
        c = dict(zip(HEADER, (x.strip() for x in cells), strict=True))
        pid = c["pair_id"]
        where = f"line {line} ({pid[:10] or '?'})"
        for key, rx in (("pair_id", _PAIR), ("jd_id", _JD), ("candidate_id", _CAND)):
            if not rx.fullmatch(c[key]):
                errors.append(f"{where}: bad {key} {c[key][:20]!r}")
        if pid in seen:
            errors.append(f"{where}: duplicate pair_id")
        seen.add(pid)
        if c["resume_file"] != f"resumes/{c['candidate_id']}.txt":
            errors.append(f"{where}: resume_file must be resumes/{c['candidate_id']}.txt")
        if len(c["notes"]) > MAX_NOTES:
            errors.append(f"{where}: notes longer than {MAX_NOTES} characters")
        if ref is not None:
            if pid not in ref:
                errors.append(f"{where}: unknown pair_id (not in the issued sheet)")
            elif ref[pid] != (c["jd_id"], c["candidate_id"]):
                errors.append(f"{where}: jd_id/candidate_id changed from the issued sheet {ref[pid]}")
        g1 = _grade(c["grader_1"], f"{where} grader_1", errors)
        g2 = _grade(c["grader_2"], f"{where} grader_2", errors)
        m = _AGREED.search(c["notes"])
        out.append({"pair_id": pid, "jd_id": c["jd_id"], "candidate_id": c["candidate_id"], "grader_1": g1,
                    "grader_2": g2, "agreed": int(m.group(1)) if m else None, "notes": c["notes"]})
    if errors:
        raise SheetRejected(errors)
    if not out:
        raise SheetRejected(["the sheet has no data rows"])
    return out


def label_of(row: Mapping[str, Any]) -> float | None:
    """Working label: adjudicated value, else mean of both graders, else None (pending or partial)."""
    if row.get("agreed") is not None:
        return float(row["agreed"])
    g1, g2 = row.get("grader_1"), row.get("grader_2")
    return None if g1 is None or g2 is None else (g1 + g2) / 2.0


def _qwk(a: np.ndarray, b: np.ndarray) -> float | None:
    k = len(GRADES)
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[x, y] += 1
    n = obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0)) / n
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    den = (w * exp).sum()
    return None if den == 0 else float(1 - (w * obs).sum() / den)  # undefined when a grader used one grade only


def agreement(rows: Sequence[Mapping[str, Any]], *, n_resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Quadratic-weighted Cohen's kappa (bootstrap 95% CI over pairs), raw agreement, disagreements of 2+ points.
    Uses the original grader grades only, never the adjudicated value."""
    both = [r for r in rows if r["grader_1"] is not None and r["grader_2"] is not None]
    n = len(both)
    out: dict[str, Any] = {
        "n_pairs": len(rows), "n_graded_both": n,
        "n_pending": sum(r["grader_1"] is None and r["grader_2"] is None for r in rows),
        "n_partial": sum((r["grader_1"] is None) != (r["grader_2"] is None) for r in rows),
        "kappa": None, "kappa_ci95": None, "exact": None, "within1": None, "disagreements": []}
    if n == 0:
        return out
    a = np.array([r["grader_1"] for r in both])
    b = np.array([r["grader_2"] for r in both])
    d = np.abs(a - b)
    out["exact"], out["within1"] = float((d == 0).mean()), float((d <= 1).mean())
    out["disagreements"] = [{"pair_id": r["pair_id"], "jd_id": r["jd_id"], "candidate_id": r["candidate_id"],
                             "grader_1": r["grader_1"], "grader_2": r["grader_2"]}
                            for r, x in zip(both, d, strict=True) if x >= 2]
    out["kappa"] = _qwk(a, b)
    if out["kappa"] is not None and n >= 2:
        rng = np.random.default_rng(seed)
        ks = [k for k in (_qwk(a[i], b[i]) for i in rng.integers(0, n, size=(n_resamples, n))) if k is not None]
        if ks:  # resamples where a grader used one grade only have no kappa and are skipped
            lo, hi = np.quantile(ks, [0.025, 0.975])
            out["kappa_ci95"] = [float(lo), float(hi)]
    return out


def import_sheet(store: Any, path: str | Path, issued: str | Path | None = None) -> dict[str, Any]:
    """Validate, then replace the stored grades for these pair ids (re-runnable). Returns the agreement summary."""
    rows = parse_sheet(path, issued)
    store.put_human_grades(rows)
    return agreement(rows)


def human_labels(store: Any, jd_ids: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    """``{jd_id: {candidate_id: label}}`` for stored pairs that have a working label."""
    out: dict[str, dict[str, float]] = {}
    for r in store.human_grades():
        lab = label_of(r)
        if lab is not None and (jd_ids is None or r["jd_id"] in jd_ids):
            out.setdefault(r["jd_id"], {})[r["candidate_id"]] = lab
    return out


def run_summary(store: Any, jd_ids: Sequence[str], pool_ids: set[str], min_pairs: int) -> dict[str, Any] | None:
    """What a run needs: labels per JD limited to the pool, kappa of the stored sheet, the threshold. None if no grades."""
    rows = [r for r in store.human_grades() if r["jd_id"] in jd_ids]
    if not rows:
        return None
    labels = human_labels(store, jd_ids)
    in_pool = {j: {c: v for c, v in per.items() if c in pool_ids} for j, per in labels.items()}
    ag = agreement(rows)
    return {"labels": in_pool, "min_pairs": min_pairs, "n_labelled": sum(len(v) for v in labels.values()),
            "n_labelled_in_pool": sum(len(v) for v in in_pool.values()),
            "kappa": ag["kappa"], "kappa_ci95": ag["kappa_ci95"], "exact": ag["exact"], "within1": ag["within1"],
            "n_graded_both": ag["n_graded_both"], "n_disagreements_2plus": len(ag["disagreements"]),
            "per_jd_n": {j: len(v) for j, v in sorted(in_pool.items())}}


def label_text(h: Mapping[str, Any]) -> str:
    k = h.get("kappa")
    kt = "n/a" if k is None else f"{k:.2f}"
    return f"{LABEL_HUMAN} ({h['n_labelled_in_pool']} pairs, κ={kt})"


def human_ranking_md(results: Mapping[str, Any]) -> list[str]:
    """Report lines: the ranking row labelled human vs synthetic, per system. Empty when the run had no human grades."""
    h = results.get("human_grades")
    if not h:
        return []
    ex = "n/a" if h["exact"] is None else f"{h['exact']:.0%}"
    L = ["## Ranking by label source", "",
         f"Human grades present: {h['n_labelled']} labelled pairs ({h['n_labelled_in_pool']} in this run's pool), "
         f"{h['n_graded_both']} graded by both raters, exact agreement {ex}, "
         f"{h['n_disagreements_2plus']} disagreement(s) of 2+ points. nDCG@10 with human labels is computed per JD "
         f"only with at least {h['min_pairs']} graded pairs, over the graded candidates only (not the whole pool), "
         "so it is not comparable with the synthetic-label number.", ""]
    rows: list[Sequence[Any]] = []
    for name, rec in results["systems"].items():
        rk = rec.get("ranking")
        if not rk:
            continue
        s = rk["ndcg10"]
        rows.append((name, LABEL_SYNTHETIC, f"{s['value']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]", s["n"]))
        x = (rk.get("human") or {}).get("ndcg10")
        if x:
            rows.append((name, label_text(h), f"{x['value']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]",
                         f"{x['n']} JDs"))
        else:
            rows.append((name, label_text(h), f"not measurable (n<{h['min_pairs']} graded pairs per JD)", 0))
    L += ["| System | Labels | nDCG@10 [95% CI] | n |", "|---|---|---|---|"]
    L += [f"| {' | '.join(map(str, r))} |" for r in rows]
    return L + [""]


def human_row(scores: Mapping[str, float], labels: Mapping[str, float], k: int, min_pairs: int) -> dict[str, Any]:
    """nDCG@k over the graded candidates of one JD, or a 'not measurable' record below ``min_pairs``."""
    from .metrics.ranking import tie_aware_ndcg

    graded = {c: v for c, v in labels.items() if c in scores}
    n = len(graded)
    if n < min_pairs:
        return {"n": n, "ndcg10": None, "verdict": f"not measurable (n<{min_pairs})"}
    return {"n": n, "ndcg10": tie_aware_ndcg({c: scores[c] for c in graded}, graded, k)}
