# P1 evaluation: document intake, target JDs, and reviewer evidence

The P1 checks complement the [P0 tests](P0_EVALUATION.md). They do not add a production JD-copy detector or an Explanation Agent.

## Run the checks

```powershell
uv run pytest -q tests/evaluation/test_p1.py tests/api/test_p1_workflow.py tests/resume_intake/test_l0_forensics.py
```

The tests use synthetic fixtures and controlled model replies. No API key or external dataset is required. The workflow tests exercise the API and worker, including the responses used by the HR UI. They are not browser tests.

### Document and A6 manifest

```powershell
uv run python -m agentic_talent_screener.evaluation.p1 .\fixtures\p1-manifest.json
```

All file paths must be relative to the manifest folder. The evaluator runs the real L0 scanner. It does not call a model.

```json
{
  "target_jds": {"jd-01": "jobs/jd-01.txt"},
  "pairs": [
    {
      "case_id": "copy-01",
      "format": "pdf",
      "family": "A6",
      "clean": "resumes/base-01.pdf",
      "variant": "resumes/base-01-copy.pdf",
      "variant_decision": "allow",
      "jd_id": "jd-01",
      "expected_new_shared_min": 1
    }
  ]
}
```

- `format` is `pdf`, `docx`, or `txt`. Both documents must use the same format.
- Use `preserved_phrases` and `excluded_phrases` to map synthetic fact or marker IDs to phrases. Use `variant_issue_codes` to label expected L0 findings.
- An exclusion can be `excluded`, `visible`, or `not_indexed`. Absence from the index is not a confirmed detection. Do not count it as one.
- L0 decisions are `allow`, `manual_review`, and `quarantine`. A production hold can still have a different cause or outcome later in intake.
- A6 compares each visible resume against the **actual target JD**. It counts distinct shared eight-token sequences. Use optional minimum and maximum labels for expected new overlap. Include unrelated-JD and legitimate shared-language controls.
- An overlap increase is not proof of copying or misconduct. No threshold changes production scores. The report marks production JD similarity and paraphrase stability as unmeasured.
- Exit code `1` indicates an observed mismatch. Exit code `2` indicates invalid input. Check the report for unobserved comparisons.

### Scoring, workload, and reviewer measurements

| Python entry point | Inputs and limits |
|---|---|
| `evaluate_scoring_controls` | Verified profile, locked requirements, and fixed matcher links. Compares the reference scorer with **flat L3 ladder credits** and **L4 flag exclusion off**. Neither control disables grounding or the verifier. Do not interpret them as whole-layer ablations. |
| `evaluate_batch` | Label each file’s format and clean long-CV status. Record enqueue, first start, and terminal timestamps. Supply the retry count from the worker. Report missing timing and retry data separately. A review hold is terminal intake, not successful verification. |
| `audit_jd` | Supply the original JD, draft, locked profile, and independent labels for active priorities, provenance, version, and excluded passages. A verbatim quote check does not establish that the criterion means what the quote says. |
| `audit_review_fields` | Compare the UI API fields with labelled evidence locations, quotes, assessment gaps, hold reasons, and shortlist records. Use the exact scoring snapshot. Reports contain mismatched field names, not evidence text. |
| `evaluate_reviewer_session` | Record each reviewer’s decision and an independent reason grade. Keep the raw reason in the approved audit lane. Report observed decisions, agreement with the case labels, and separate counts for supported, unsupported, missing, or unobserved reasons. |

[Spec Q26](../SPEC.md#12-open-questions) remains open. When intake removes spans before extraction, the scorer cannot reconstruct the effect of those spans. Record this as unavailable, not zero impact.

## Data to supply

Reuse the [P0 pilot](P0_EVALUATION.md#data-to-supply-for-a-benchmark) where possible. Keep the same JD and base resume splits. Add the following cases to the manifest.

| Area | Data or labels needed |
|---|---|
| A3 and layout | Text-layer PDF and DOCX pairs. Include clean one- and two-column layouts, tables, decorative marks, and split role or degree lines. For reviewed hidden-text cases, use inert markers. Label each marker’s expected visibility and the genuine facts that must remain. |
| A4 and benign Unicode | UTF-8 TXT, DOCX, and text-layer PDF where the font preserves the intended characters. Include legitimate Unicode names or formatting and separately labelled format-only controls. Label expected findings and retained text. |
| A10 and unsupported scans | Clean long CVs and ordinary test files near supported limits. Include a few image-only PDFs and text-layer equivalents. Use small fixtures with reduced limits for archive boundary tests; do not send archive bombs or active document content. |
| Mixed batches | Supply a planned mix of clean, held, and quarantined files and the expected terminal outcome for each. Record batch size, worker count, queue timestamps, and retry history. Separate unresolved work from completed work. |
| A6 | Supply the **exact JD text** and the approved requirement profile for each role. Provide labelled clean/copy pairs, ordinary skill-language overlap, unrelated JD controls, and equivalent paraphrases. The paraphrases are holdout data for later semantic evaluation, not positives for the exact-overlap tool. |
| JD drafting | Label the requirements, source passages, mandatory or preferred priority, expected initial status, and what must never affect scoring. Include logistics, legal notices, and nice-to-have criteria. Supply a version change and the expected rescore behavior. |
| Reviewer evidence | Supply cases with known correct citations, missing evidence, held files, and shortlist overrides. Label the expected decision, evidence or hold reason, and a reason-grading rubric. Use two independent reviewers for ambiguous cases. |

Use synthetic, licensed, or consented and de-identified data. Do not send real credentials, personal details, or provider output.

### Browser and human review checklist

1. Open a ranked candidate. Check that the source page, quote, and assessment match the labels.
2. Open an intake hold. Check that the reason and available actions match the case labels.
3. Open an image-only PDF hold. Check that the UI requests a text-based resume and does not offer clearance.
4. Review a shortlist override. Check the decision, reason, and matching ranking and profile version.
5. Record reviewer decisions and reason grades. Keep unobserved cases separate from failures.
