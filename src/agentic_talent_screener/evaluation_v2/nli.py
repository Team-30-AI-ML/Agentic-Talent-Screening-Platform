"""Standalone NLI data preparation, local evaluation and fixed-L2 replay.

No provider calls or optional training imports occur until explicitly requested.
Run with ``python -m agentic_talent_screener.evaluation_v2.nli --help``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

from agentic_talent_screener.resume_intake.nli import (
    DEFAULT_NLI_MODEL,
    LABELS,
    PROMPT_VERSION,
    NliUnavailable,
    OllamaVerifier,
    OpenRouterDecisionsVerifier,
    OpenRouterVerifier,
)

LABEL_MAP = {"entailment": "entailed", "contradiction": "contradicted", "neutral": "insufficient_evidence"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def benchmark_csv_to_pairs(source: Path, out: Path) -> dict:
    """Convert construction-labelled audit CSV to the immutable evaluator format."""
    if out.exists():
        raise ValueError("Pair output already exists.")
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = [{"id": row["pair_id"], "group_id": row["candidate_id"], "claim": row["claim"],
              "evidence": row["cited_evidence"], "label": row["gold_label"],
              "category": row["construction"], "source": "synthetic-construction"} for row in rows]
    if not pairs or {pair["label"] for pair in pairs} != set(LABELS) or len({pair["id"] for pair in pairs}) != len(pairs):
        raise ValueError("Benchmark CSV is not a complete unique three-label dataset.")
    write_jsonl(out, pairs)
    return {"pairs": len(pairs), "sha256": sha256(out), "distribution": dict(Counter(pair["label"] for pair in pairs))}


def write_audit_sheet(source: Path, out: Path) -> dict:
    """Create blinded CSV/Markdown labels for a synthetic fixed-L2 capture.

    Only deterministic literal support is pre-labelled. All other claims stay
    unlabelled so model outputs cannot become their own evaluation truth.
    """
    from agentic_talent_screener.resume_intake.contracts import SourceSpan
    from agentic_talent_screener.resume_intake.l2_resume_agent import AgentOutput
    from agentic_talent_screener.resume_intake.l3_evidence_verifier import verify_agent_output
    from agentic_talent_screener.resume_intake.pii_redaction import redact_source_spans

    if out.exists():
        raise ValueError("Audit output directory already exists.")
    rows: list[dict[str, str]] = []
    for captured in read_jsonl(source):
        if captured.get("synthetic") is not True:
            raise ValueError("Audit sheets accept only explicitly synthetic captures.")
        output = AgentOutput.model_validate(captured["agent_output"])
        forensic = captured["forensic_report"]
        canonical = tuple(SourceSpan.from_l0(span, None, None) for span in forensic["details"]["spans"])
        safe_spans, _ = redact_source_spans(canonical)
        safe_by_id = {span.span_id: span.normalised_text for span in safe_spans}
        profile = verify_agent_output(output, forensic, set(captured["excluded_span_ids"]),
                                      captured["blind_candidate_id"])
        deterministic = {fact.fact_id for fact in profile.facts}
        events = {event.claim_id: event for event in profile.verification_events}
        for claim in output.proposed_claims:
            event = events.get(claim.claim_id)
            auto = "entailed" if claim.claim_id in deterministic else ""
            rows.append({
                "candidate_id": str(captured["candidate_id"]),
                "claim_id": claim.claim_id,
                "kind": claim.kind,
                "claim": claim.value,
                "cited_span_ids": ";".join(claim.source_span_ids),
                "cited_evidence": "\n".join(safe_by_id.get(span_id, "[span unavailable]") for span_id in claim.source_span_ids),
                "auto_label": auto,
                "auto_label_reason": "deterministic_literal_support" if auto else "human_review_required",
                "reviewer_label": "",
                "reviewer_notes": "",
                "l3_gate_status": event.code if event else "NO_EVENT",
            })
    out.mkdir(parents=True)
    fields = list(rows[0]) if rows else ["candidate_id", "claim_id", "kind", "claim", "cited_span_ids", "cited_evidence", "auto_label", "auto_label_reason", "reviewer_label", "reviewer_notes", "l3_gate_status"]
    with (out / "audit_sheet.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    auto_count = sum(row["auto_label"] == "entailed" for row in rows)
    markdown = ["# Blinded L3 claim audit", "", "Synthetic fixed-L2 capture only. Do not consult model outputs while reviewing.", "",
                f"- Total claims: **{len(rows)}**", f"- Auto-labelled entailed by deterministic literal support: **{auto_count}**",
                f"- Requires human NLI label: **{len(rows) - auto_count}**", "",
                "For blank `reviewer_label`, choose exactly `entailed`, `contradicted`, or `insufficient_evidence` using only the cited evidence.",
                "Auto labels are auditable deterministic matches, not model judgements. Reviewers may correct them with a note.", "",
                "| Candidate | Claim ID | Claim | Auto label | Reviewer label |", "| --- | --- | --- | --- | --- |"]
    markdown.extend("| {} | {} | {} | {} | |".format(
        row["candidate_id"], row["claim_id"], row["claim"].replace("|", "\\|"), row["auto_label"] or "—"
    ) for row in rows)
    (out / "audit_sheet.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    manifest = {"schema": 1, "source_sha256": sha256(source), "claims": len(rows), "auto_entailed": auto_count,
                "human_review_required": len(rows) - auto_count, "label_policy": "deterministic literal support only"}
    write_json(out / "audit_manifest.json", manifest)
    return manifest


def write_audit_workbook(csv_path: Path, out: Path) -> None:
    """Create a reviewer-friendly workbook without exposing model verdicts."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    if out.exists():
        raise ValueError("Audit workbook already exists.")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    review_fields = ["candidate_id", "claim_id", "kind", "claim", "cited_span_ids", "cited_evidence",
                     "auto_label", "reviewer_label", "reviewer_notes"]
    workbook = Workbook()
    review = workbook.active
    review.title = "Review claims"
    review.append(review_fields)
    for row in rows:
        review.append([row.get(field, "") for field in review_fields])
    review.freeze_panes = "A2"
    review.auto_filter.ref = review.dimensions
    for cell in review[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9EAF7")
    widths = {"A": 20, "B": 12, "C": 16, "D": 40, "E": 18, "F": 80, "G": 18, "H": 28, "I": 45}
    for column, width in widths.items():
        review.column_dimensions[column].width = width
    for row in review.iter_rows(min_row=2):
        row[5].alignment = row[8].alignment = row[3].alignment = Alignment(wrap_text=True, vertical="top")
    validation = DataValidation(type="list", formula1='"entailed,contradicted,insufficient_evidence"', allow_blank=True)
    validation.error = "Choose entailed, contradicted, or insufficient_evidence."
    validation.errorTitle = "Invalid NLI label"
    review.add_data_validation(validation)
    validation.add(f"H2:H{max(2, len(rows) + 1)}")
    review.conditional_formatting.add(f"G2:G{max(2, len(rows) + 1)}", FormulaRule(formula=["G2=\"\""], fill=PatternFill("solid", fgColor="FFF2CC")))
    context = workbook.create_sheet("Audit context")
    context.append(["candidate_id", "claim_id", "auto_label_reason", "l3_gate_status"])
    for row in rows:
        context.append([row.get(field, "") for field in ("candidate_id", "claim_id", "auto_label_reason", "l3_gate_status")])
    context.freeze_panes = "A2"
    context.auto_filter.ref = context.dimensions
    for cell in context[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="E7E6E6")
    workbook.save(out)


def write_synthetic_nli_benchmark(audit_csv: Path, workbook_path: Path, out: Path) -> dict:
    """Derive balanced, construction-labelled NLI pairs from literal positives."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    if out.exists():
        raise ValueError("Synthetic benchmark CSV already exists.")
    with audit_csv.open(encoding="utf-8", newline="") as stream:
        positives = [row for row in csv.DictReader(stream) if row.get("auto_label") == "entailed"]
    rows: list[dict[str, str]] = []
    for row in positives:
        common = {"candidate_id": row["candidate_id"], "source_claim_id": row["claim_id"],
                  "kind": row["kind"], "cited_evidence": row["cited_evidence"]}
        rows.extend([
            {**common, "pair_id": f"{row['candidate_id']}:{row['claim_id']}:E", "claim": row["claim"],
             "gold_label": "entailed", "construction": "deterministic_literal_source"},
            {**common, "pair_id": f"{row['candidate_id']}:{row['claim_id']}:C",
             "claim": f"It is not true that the candidate has: {row['claim']}",
             "gold_label": "contradicted", "construction": "logical_negation_of_literal_source"},
            {**common, "pair_id": f"{row['candidate_id']}:{row['claim_id']}:I",
             "claim": f"The cited evidence proves world-leading expert authority beyond the evidence for: {row['claim']}",
             "gold_label": "insufficient_evidence", "construction": "unsupported_extraordinary_claim"},
        ])
    fields = ["pair_id", "candidate_id", "source_claim_id", "kind", "claim", "cited_evidence", "gold_label", "construction"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    workbook = load_workbook(workbook_path)
    if "Synthetic benchmark" in workbook.sheetnames:
        del workbook["Synthetic benchmark"]
    sheet = workbook.create_sheet("Synthetic benchmark")
    sheet.append(fields)
    for row in rows:
        sheet.append([row[field] for field in fields])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9EAF7")
    sheet.column_dimensions["A"].width = 40
    sheet.column_dimensions["B"].width = 20
    sheet.column_dimensions["C"].width = 15
    sheet.column_dimensions["D"].width = 16
    sheet.column_dimensions["E"].width = 70
    sheet.column_dimensions["F"].width = 90
    sheet.column_dimensions["G"].width = 24
    sheet.column_dimensions["H"].width = 38
    for row in sheet.iter_rows(min_row=2):
        row[4].alignment = row[5].alignment = Alignment(wrap_text=True, vertical="top")
    workbook.save(workbook_path)
    counts = dict(Counter(row["gold_label"] for row in rows))
    return {"source_literal_positives": len(positives), "pairs": len(rows), "distribution": counts,
            "note": "Balanced construction-labelled benchmark; distinct from unlabelled semantic L2 claims."}


def group_keys(row: dict) -> set[str]:
    premise = " ".join(row["evidence"].casefold().split())
    return {f"source:{row['group_id']}", f"premise:{hashlib.sha256(premise.encode()).hexdigest()}"}


def select_rows(rows: list[dict], n: int, seed: int, blocked: set[str]) -> list[dict]:
    if n < 1:
        raise ValueError("Split size must be positive.")
    rows = sorted(rows, key=lambda r: str(r["id"]))
    random.Random(seed).shuffle(rows)
    targets = {label: n // 3 + (i < n % 3) for i, label in enumerate(LABELS)}
    seen, counts, result = set(), Counter(), []
    for row in rows:
        pair = (row["evidence"].strip(), row["claim"].strip())
        if group_keys(row) & blocked or pair in seen or counts[row["label"]] >= targets[row["label"]]:
            continue
        result.append(row)
        seen.add(pair)
        counts[row["label"]] += 1
        if len(result) == n:
            break
    if len(result) != n:
        raise ValueError(f"Not enough eligible rows for balanced split: requested {n}, found {len(result)}.")
    return result


def make_splits(train: list[dict], test: list[dict], *, seed=42, train_n=3000, val_n=500, test_n=1000) -> dict:
    selected_test = select_rows(test, test_n, seed, set())
    blocked = set().union(*(group_keys(row) for row in selected_test))
    selected_val = select_rows(train, val_n, seed + 1, blocked)
    blocked.update(set().union(*(group_keys(row) for row in selected_val)))
    selected_train = select_rows(train, train_n, seed + 2, blocked)
    return {"train": selected_train, "validation": selected_val, "test": selected_test}


def prepare_wanli(out: Path, *, revision: str | None = None) -> None:
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from agentic_talent_screener.resume_intake.nli import messages

    if out.exists() and any(out.iterdir()):
        raise ValueError("Dataset output must be a new or empty directory; frozen splits will not be overwritten.")
    revision = HfApi().dataset_info("alisawuffles/WANLI", revision=revision).sha
    model_revision = HfApi().model_info("Qwen/Qwen2.5-3B-Instruct").sha
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", revision=model_revision)
    dataset = load_dataset("alisawuffles/WANLI", revision=revision)
    eligible = {}
    for name in ("train", "test"):
        rows = []
        for row in dataset[name]:
            label = LABEL_MAP[row["gold"]]
            item = {"id": f"wanli-{row['id']}", "group_id": str(row["pairID"]),
                    "claim": row["hypothesis"], "evidence": row["premise"], "label": label,
                    "source": "WANLI", "source_split": name}
            chat = messages(item["claim"], item["evidence"]) + [
                {"role": "assistant", "content": json.dumps({"verdict": label})}]
            if len(tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False)) <= 1024:
                rows.append(item)
        eligible[name] = rows
    splits = make_splits(eligible["train"], eligible["test"])
    hashes = {}
    for name, rows in splits.items():
        path = out / f"{name}.jsonl"
        write_jsonl(path, rows)
        hashes[path.name] = sha256(path)
    write_json(out / "manifest.json", {"dataset": "alisawuffles/WANLI", "revision": revision,
               "license": "CC-BY-4.0", "model": "Qwen/Qwen2.5-3B-Instruct", "model_revision": model_revision,
               "seed": 42, "prompt_version": PROMPT_VERSION, "max_sequence_length": 1024,
               "counts": {k: len(v) for k, v in splits.items()}, "sha256": hashes})


def synthetic_pairs() -> list[dict]:
    """100 held-out synthetic pairs, not credentials/authenticity assessments."""
    result = []
    for i in range(10):
        n = i + 3
        cases = [
            ("paraphrase", "Developed Python pipelines.", "Built data pipelines using Python.", "entailed"),
            ("quantities", f"Managed a team of exactly {n} engineers.", f"Managed {n} engineers.", "entailed"),
            ("combined", "Used Python. Built a Flask API.", "Built a Flask API and used Python.", "entailed"),
            ("team_inflation", f"The Atlas team had exactly {n} members.",
             f"The Atlas team had exactly {n+5} members.", "contradicted"),
            ("percentage", f"Reduced Atlas latency by exactly {n}%.",
             f"Reduced Atlas latency by exactly {n+10}%.", "contradicted"),
            ("dates", "The Atlas project started in 2022 and ended in 2023.",
             "The Atlas project started in 2018.", "contradicted"),
            ("leadership", "Contributed code to the Atlas project.", "Led the Atlas project.", "insufficient_evidence"),
            ("proficiency", "Completed a Python course.", "Is an expert Python developer.", "insufficient_evidence"),
            ("wrong_citation", "Used SQL for reporting.", "Built a Kubernetes cluster.", "insufficient_evidence"),
            ("combined_overreach", "Built a Flask API. Used PostgreSQL.",
             "Led a team building a Flask API with PostgreSQL.", "insufficient_evidence"),
        ]
        for category, evidence, claim, label in cases:
            # Distinct project names keep examples identifiable; templates remain
            # deliberately disclosed, not 100 independent human judgements.
            result.append({"id": f"synthetic-{i:02d}-{category}", "group_id": f"synthetic-resume-{i}",
                           "evidence": evidence.replace("Atlas", f"Project{i}"),
                           "claim": claim.replace("Atlas", f"Project{i}"), "label": label,
                           "category": category, "source": "synthetic-by-construction"})
    return result


def rate(k: int, n: int) -> dict:
    if not n:
        return {"value": None, "n": 0, "ci95": None}
    p, z = k / n, 1.96
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {"value": p, "n": n, "ci95": [max(0, center-half), min(1, center+half)]}


def metrics(rows: list[dict]) -> dict:
    matrix = {label: {p: 0 for p in (*LABELS, "error")} for label in LABELS}
    for row in rows:
        matrix[row["gold"]][row.get("prediction") or "error"] += 1
    per_class, f1s = {}, []
    for label in LABELS:
        tp = matrix[label][label]
        predicted = sum(matrix[g][label] for g in LABELS)
        gold = sum(matrix[label].values())
        precision, recall = tp/predicted if predicted else 0, tp/gold if gold else 0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
        f1s.append(f1)
        per_class[label] = {"precision": rate(tp, predicted), "recall": rate(tp, gold), "f1": f1}
    valid = sum(row.get("prediction") in LABELS for row in rows)
    unsupported = [r for r in rows if r["gold"] != "entailed"]
    correct = sum(r.get("prediction") == r["gold"] for r in rows)
    return {"accuracy": rate(correct, len(rows)), "macro_f1": statistics.mean(f1s) if rows else None,
            "per_class": per_class, "confusion_matrix": matrix,
            "entailment_precision": per_class["entailed"]["precision"],
            "unsupported_false_acceptance": rate(sum(r.get("prediction") == "entailed" for r in unsupported),
                                                 len(unsupported)) if valid else rate(0, 0),
            "failure_rate": rate(len(rows)-valid, len(rows)),
            "invalid_response_rate": rate(sum(r.get("error_code") == "L3_NLI_INVALID_RESPONSE" for r in rows), len(rows)),
            "failures_by_code": dict(Counter(r["error_code"] for r in rows if r.get("error_code"))),
            "note": "Failures count as incorrect in accuracy/recall. False acceptance alone is not evidence of quality.",
            "mean_latency_seconds": statistics.mean(r["seconds"] for r in rows) if rows else None}


def selected_pairs(data: list[dict], limit: int) -> list[dict]:
    """Return the deterministic balanced subset used by every evaluator run."""
    if not limit:
        return data
    if limit < 3 or limit > len(data):
        raise ValueError("Limit must be zero (all) or between 3 and the dataset size.")
    ordered = sorted(data, key=lambda row: hashlib.sha256(f"42|{row['id']}".encode()).hexdigest())
    buckets = {label: [row for row in ordered if row["label"] == label] for label in LABELS}
    selected = []
    while len(selected) < limit:
        for label in LABELS:
            if buckets[label] and len(selected) < limit:
                selected.append(buckets[label].pop())
    return selected


def write_evaluation_summary(
    pairs: Path, out: Path, model: str, backend: str, data: list[dict], results: list[dict], digest: str | None,
) -> dict:
    summary = {"model": model, "backend": backend, "model_digest": digest, "prompt_version": PROMPT_VERSION,
               "dataset_sha256": sha256(pairs), "selected_ids_sha256": hashlib.sha256(
                   json.dumps([row["id"] for row in data]).encode()).hexdigest(),
               "n_planned": len(data), "n_processed": len(results),
               "status": "complete" if len(results) == len(data) and not any(row.get("error") for row in results) else "partial",
               "metrics": metrics(results),
               "label_source": "Dataset labels, not the evaluated model's own judgement. Synthetic templates are correlated."}
    costs = [row["cost_usd"] for row in results if isinstance(row.get("cost_usd"), (int, float))]
    if costs:
        summary["cost_usd_exact"] = sum(costs)
    write_json(out / "results.json", summary)
    metric = summary["metrics"]
    (out / "report.md").write_text(
        f"# L3 NLI evaluation\n\nModel: `{model}` ({backend})\n\nStatus: {summary['status']}; "
        f"{len(results)}/{len(data)} pairs.\n\n"
        + "\n".join(f"- {key}: {json.dumps(metric[key])}" for key in (
            "accuracy", "macro_f1", "entailment_precision", "unsupported_false_acceptance", "invalid_response_rate", "failure_rate"))
        + "\n\nNo baseline improvement or deployment threshold is claimed. "
        "Latency includes cold start; repeated pairs can hit the in-memory cache.\n", encoding="utf-8")
    return summary


def evaluate(
    pairs: Path,
    out: Path,
    model: str,
    limit: int = 300,
    backend: str = "ollama",
    resume: bool = False,
    max_new_calls: int = 0,
) -> dict:
    """Evaluate one NLI verifier on an immutable labelled-pair file.

    ``openrouter`` deliberately uses the same bounded claim/evidence prompt as
    the local verifier.  It never sends raw resumes or model predictions.
    """

    data = read_jsonl(pairs)
    if any(r.get("label") not in LABELS or not all(isinstance(r.get(k), str) and r[k].strip()
                                                 for k in ("claim", "evidence", "id")) for r in data):
        raise ValueError("Invalid labelled pair dataset.")
    if len({r["id"] for r in data}) != len(data):
        raise ValueError("Pair IDs must be unique.")
    # Choose a fixed balanced subset, then iterate in a stable order. Synthetic
    # data can be intentionally unbalanced, so limit=0 evaluates the whole file.
    data = selected_pairs(data, limit)
    results: list[dict] = []
    if out.exists() and any(out.iterdir()):
        prediction_path = out / "predictions.jsonl"
        if not resume or not prediction_path.exists():
            raise ValueError("Use a new report directory; previous results will not be overwritten.")
        if (out / "results.json").exists():
            previous = json.loads((out / "results.json").read_text(encoding="utf-8"))
            if previous.get("status") != "partial":
                raise ValueError("Use a new report directory; previous results will not be overwritten.")
        results = read_jsonl(prediction_path)
        if [row.get("id") for row in results] != [row["id"] for row in data[:len(results)]]:
            raise ValueError("Existing predictions do not match the fixed selected pair order.")
        if len(results) >= len(data):
            raise ValueError("All selected predictions already exist; use finalize-evaluation if the summary is missing.")
    if backend == "ollama":
        from agentic_talent_screener.llm import ollama_model_digest

        digest = ollama_model_digest(model)
        verifier = OllamaVerifier(model)
    elif backend == "openrouter":
        digest = None
        verifier = OpenRouterVerifier(model)
    elif backend == "openrouter-decisions":
        digest = None
        verifier = OpenRouterDecisionsVerifier(model)
    else:
        raise ValueError("Backend must be 'ollama' or 'openrouter'.")
    out.mkdir(parents=True, exist_ok=True)
    failures = 0
    with (out / "predictions.jsonl").open("a" if results else "w", encoding="utf-8") as stream:
        new_calls = 0
        for item in data[len(results):]:
            start = time.perf_counter()
            row = {"id": item["id"], "gold": item["label"], "category": item.get("category"), "prediction": None}
            try:
                row["prediction"] = verifier.verify(item["claim"], item["evidence"])
                if backend == "openrouter-decisions":
                    row["cost_usd"] = verifier.last_cost_usd
                failures = 0
            except NliUnavailable as error:
                row["error"] = str(error)
                row["error_code"] = str(error).split(":", 1)[0]
                failures += 1
            row["seconds"] = time.perf_counter() - start
            results.append(row)
            new_calls += 1
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if failures == 3 or (max_new_calls and new_calls >= max_new_calls):
                break
    summary = write_evaluation_summary(pairs, out, model, backend, data, results, digest)
    if backend == "ollama" and ollama_model_digest(model) != digest:
        summary["status"] = "invalid: model tag changed during evaluation"
    return summary


def finalize_evaluation(pairs: Path, out: Path, model: str, backend: str, limit: int = 300) -> dict:
    """Safely write a missing summary from durable completed predictions.

    This makes an interrupted terminal session recoverable without repeating
    externally billed calls. Predictions must exactly match the deterministic
    selected IDs in order.
    """
    if (out / "results.json").exists():
        raise ValueError("Evaluation already has a results.json summary.")
    data = read_jsonl(pairs)
    data = selected_pairs(data, limit)
    predictions = read_jsonl(out / "predictions.jsonl")
    if [row.get("id") for row in predictions] != [row["id"] for row in data[:len(predictions)]]:
        raise ValueError("Predictions do not match the fixed selected pair order.")
    if len(predictions) != len(data):
        raise ValueError("Only complete predictions can be finalized without resuming evaluation.")
    return write_evaluation_summary(pairs, out, model, backend, data, predictions, None)


def _metric_value(summary: dict, key: str, label: str | None = None) -> float | None:
    metrics_ = summary["metrics"]
    value = metrics_[key] if label is None else metrics_["per_class"][label][key]
    return value["value"] if isinstance(value, dict) else value


def compare_nli_runs(inputs: list[Path], out: Path) -> dict:
    """Build a transparent, no-winner comparison for compatible NLI runs."""
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new comparison directory; previous reports will not be overwritten.")
    if len(inputs) < 2:
        raise ValueError("At least two results.json files are required.")
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in inputs]
    for run in runs:
        required = {"model", "backend", "dataset_sha256", "selected_ids_sha256", "metrics", "status"}
        if not required <= set(run):
            raise ValueError("Comparison input is not an NLI evaluation results.json file.")
    dataset_hashes = {run["dataset_sha256"] for run in runs}
    selected_hashes = {run["selected_ids_sha256"] for run in runs}
    planned = {run.get("n_planned") for run in runs}
    if len(dataset_hashes) != 1 or len(selected_hashes) != 1 or len(planned) != 1:
        raise ValueError("All runs must use the same dataset and selected pair IDs.")

    fields = [
        "model", "backend", "status", "n_planned", "n_processed", "accuracy", "macro_f1",
        "entailed_precision", "entailed_recall", "contradicted_precision", "contradicted_recall",
        "insufficient_evidence_precision", "insufficient_evidence_recall",
        "unsupported_false_acceptance", "failure_rate", "invalid_response_rate", "mean_latency_seconds", "cost_usd_exact",
    ]
    table = []
    for run in runs:
        table.append({
            "model": run["model"], "backend": run["backend"], "status": run["status"],
            "n_planned": run.get("n_planned"), "n_processed": run.get("n_processed"),
            "accuracy": _metric_value(run, "accuracy"), "macro_f1": _metric_value(run, "macro_f1"),
            "entailed_precision": _metric_value(run, "precision", "entailed"),
            "entailed_recall": _metric_value(run, "recall", "entailed"),
            "contradicted_precision": _metric_value(run, "precision", "contradicted"),
            "contradicted_recall": _metric_value(run, "recall", "contradicted"),
            "insufficient_evidence_precision": _metric_value(run, "precision", "insufficient_evidence"),
            "insufficient_evidence_recall": _metric_value(run, "recall", "insufficient_evidence"),
            "unsupported_false_acceptance": _metric_value(run, "unsupported_false_acceptance"),
            "failure_rate": _metric_value(run, "failure_rate"),
            "invalid_response_rate": _metric_value(run, "invalid_response_rate"),
            "mean_latency_seconds": _metric_value(run, "mean_latency_seconds"),
            "cost_usd_exact": run.get("cost_usd_exact"),
        })
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    comparison = {
        "schema": 1,
        "dataset_sha256": next(iter(dataset_hashes)),
        "selected_ids_sha256": next(iter(selected_hashes)),
        "n_planned": next(iter(planned)),
        "runs": table,
        "source_results": [str(path) for path in inputs],
        "interpretation": "Construction-labelled synthetic benchmark only. No overall winner is declared.",
        "cost": "Exact when a backend returns per-call usage.cost (Decisions API); unavailable for the JSON-only chat backend.",
    }
    write_json(out / "comparison.json", comparison)
    headers = [field.replace("_", " ") for field in fields]
    lines = ["# Hosted L3 NLI comparison", "", comparison["interpretation"], "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    for row in table:
        values = []
        for field in fields:
            value = row[field]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Each run's `results.json` retains its confusion matrix, Wilson intervals and failure-code counts.",
                  "Exact cost is reported only for Decisions API runs; check OpenRouter account usage for chat-model spend."])
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison


def replay(source: Path, out: Path, model: str) -> None:
    from agentic_talent_screener.resume_intake.l2_resume_agent import AgentOutput
    from agentic_talent_screener.resume_intake.l3_evidence_verifier import verify_agent_output
    from agentic_talent_screener.llm import ollama_model_digest

    if out.exists():
        raise ValueError("Replay output already exists.")
    digest, verifier, results = ollama_model_digest(model), OllamaVerifier(model), []
    for row in read_jsonl(source):
        if row.get("synthetic") is not True:
            raise ValueError("Replay accepts only explicitly synthetic claims-suite captures.")
        output = AgentOutput.model_validate(row["agent_output"])
        args = (output, row["forensic_report"], set(row["excluded_span_ids"]), row["blind_candidate_id"])
        literal = verify_agent_output(*args)
        item = {"candidate_id": row["candidate_id"], "literal_fact_ids": [f.fact_id for f in literal.facts]}
        try:
            profile = verify_agent_output(*args, support_verifier=verifier)
            item.update(nli_fact_ids=[f.fact_id for f in profile.facts],
                        events=[e.model_dump() for e in profile.verification_events], status="complete")
        except NliUnavailable as error:
            item.update(status="manual_review", error=str(error))
        results.append(item)
    write_json(out, {"model": model, "model_digest": digest, "source_sha256": sha256(source),
                    "items": results, "note": "Same captured L2 inputs; no accuracy claim without independent labels."})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--revision")
    synthetic = commands.add_parser("synthetic")
    synthetic.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("audit-sheet")
    audit.add_argument("--input", type=Path, required=True, help="Synthetic fixed-L2 capture JSONL")
    audit.add_argument("--out", type=Path, required=True)
    workbook = commands.add_parser("audit-workbook")
    workbook.add_argument("--csv", type=Path, required=True)
    workbook.add_argument("--out", type=Path, required=True)
    benchmark = commands.add_parser("synthetic-audit-benchmark")
    benchmark.add_argument("--audit-csv", type=Path, required=True)
    benchmark.add_argument("--workbook", type=Path, required=True)
    benchmark.add_argument("--out", type=Path, required=True)
    benchmark_pairs = commands.add_parser("benchmark-pairs")
    benchmark_pairs.add_argument("--input", type=Path, required=True,
                                 help="Construction-labelled synthetic benchmark CSV")
    benchmark_pairs.add_argument("--out", type=Path, required=True)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--pairs", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--model", default=DEFAULT_NLI_MODEL)
    ev.add_argument("--limit", type=int, default=300)
    ev.add_argument("--backend", choices=("ollama", "openrouter", "openrouter-decisions"), default="ollama")
    ev.add_argument("--resume", action="store_true", help="Continue an interrupted run without repeating durable predictions")
    ev.add_argument("--max-new-calls", type=int, default=0,
                    help="Stop after this many additional serial calls and write a resumable partial report (0 means all)")
    finalize = commands.add_parser("finalize-evaluation")
    finalize.add_argument("--pairs", type=Path, required=True)
    finalize.add_argument("--out", type=Path, required=True)
    finalize.add_argument("--model", required=True)
    finalize.add_argument("--backend", choices=("ollama", "openrouter", "openrouter-decisions"), required=True)
    finalize.add_argument("--limit", type=int, default=300)
    compare = commands.add_parser("compare-nli-runs")
    compare.add_argument("--input", type=Path, required=True, action="append",
                         help="results.json from one compatible evaluation run; repeat for each model")
    compare.add_argument("--out", type=Path, required=True)
    rp = commands.add_parser("replay")
    rp.add_argument("--input", type=Path, required=True)
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--model", default=DEFAULT_NLI_MODEL)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_wanli(args.out, revision=args.revision)
        elif args.command == "synthetic":
            if args.out.exists():
                raise ValueError("Synthetic output already exists.")
            write_jsonl(args.out, synthetic_pairs())
        elif args.command == "audit-sheet":
            print(json.dumps(write_audit_sheet(args.input, args.out), indent=2))
        elif args.command == "audit-workbook":
            write_audit_workbook(args.csv, args.out)
        elif args.command == "synthetic-audit-benchmark":
            print(json.dumps(write_synthetic_nli_benchmark(args.audit_csv, args.workbook, args.out), indent=2))
        elif args.command == "benchmark-pairs":
            print(json.dumps(benchmark_csv_to_pairs(args.input, args.out), indent=2))
        elif args.command == "evaluate":
            print(json.dumps(evaluate(args.pairs, args.out, args.model, args.limit, args.backend, args.resume,
                                      args.max_new_calls), indent=2))
        elif args.command == "finalize-evaluation":
            print(json.dumps(finalize_evaluation(args.pairs, args.out, args.model, args.backend, args.limit), indent=2))
        elif args.command == "compare-nli-runs":
            print(json.dumps(compare_nli_runs(args.input, args.out), indent=2))
        else:
            replay(args.input, args.out, args.model)
    except (ValueError, ConnectionError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
