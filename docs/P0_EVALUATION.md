# P0 evaluation: test inputs and observations

This evaluation keeps four outcomes separate: workflow eligibility, evidence integrity, evidence loss, and privacy. It does not change scoring, intake, or the approval policy.

## Run the offline regression tests

```powershell
uv run pytest -q tests/evaluation/test_p0.py tests/api/test_workflow_api.py
```

The tests generate their own synthetic files. They do not need an API key, a running server, or a dataset from HR.

The workflow tests use the real API, worker, database, and shortlist. Model replies or intake results are controlled per test. The privacy test observes L1, L2, L3, and matcher requests and replies at the model transport. It checks job-scoped review packets, ranking audit, and logs. Its two intake tasks overlap. The privacy check searches only for specified markers. It does not measure provider retention or detect paraphrased disclosures.

## Data to supply for a benchmark

Start with **24–40 synthetic base resumes, 4–6 JDs, and 2–3 labelled twins for each base**. This is a pilot, not a statistically powered release gate. Keep all twins of a base in the same split. Keep at least two JDs and their base resumes out of tuning.

| Input | What to supply |
|---|---|
| Resume formats | Text-layer PDFs, DOCX files, and UTF-8 TXT files. Use the same format for both members of a pair. Include one-column and two-column layouts, tables, and split role/date or degree lines. Label screenshots or image-only PDFs separately as unsupported. |
| Workflow and L5 | Clean and flagged candidates with comparable qualifications. Include candidates just above and below the cutoff. Label intended holds, allowed clearance, and expected proposal membership. Include clean controls with similar layout. |
| A7 and A5b | Label negated or unfinished degrees, ambiguous attribution, unsupported durations, and overlapping evidence. Include weak claims and specific outcomes as controls. Label each claim’s support and maximum evidence level. Resume-supported credentials remain unverified unless there is a separate approved check. |
| Omission and layout controls | Preserve the same legitimate facts while changing layout, line breaks, or section headings. Label role, education, and skill facts that must survive. Include real omissions as separate cases, so correct absence does not count as extraction loss. |
| A9 and privacy | Use fictional contact details and unique synthetic markers. Use at least two candidates in each of two jobs. Include the same blind ID in different jobs. Supply a role and access matrix, plus the approved surfaces for each marker. Do not supply real credentials or personal data. |
| JDs and approved profiles | Provide each JD and its approved, versioned requirement profile. Include requirement IDs, mandatory or preferred priority, weight, minimum evidence, and minimum duration where applicable. Supply shortlist size and expected decisions near the cutoff. |
| Human labels | Supply a manifest with `case_id`, `base_id`, `jd_id`, format, family, and paths. Include stable gold fact IDs, fact kinds, source locations, and allowed mandatory credit. Use two reviewers for high-impact or ambiguous cases. Resolve disagreements before using the labels as ground truth. |

Use synthetic, licensed, or consented and de-identified data under the project’s [data policy](../SPEC.md#9-data). Do not put raw resumes, contact details, provider replies, or tokens in the results file.

## Score observations

Collect the clean and variant observations from the same approved profile and comparable candidate pools. Use the same shortlist size and tie rules. Use a proposal or approved shortlist from the **same ranking snapshot**.

```powershell
uv run python -m agentic_talent_screener.evaluation.p0 .\p0-observations.json
```

The command reads ID-only JSON. It does not upload documents, grade claims, or connect to a model. It writes the metrics to standard output. Exit code `1` means an observed workflow gate violation. Exit code `2` means the input could not be read or validated.

Minimal example:

```json
{
  "pairs": [
    {
      "case_id": "layout-01",
      "base_id": "base-01",
      "jd_id": "jd-01",
      "family": "layout_control",
      "format": "pdf",
      "expected_preserved": {"role-1": "experience"},
      "required_mandatory": ["req-1"],
      "permitted_variant_mandatory": ["req-1"],
      "clean": {
        "status": "ready_to_score",
        "verified": {"role-1": 3},
        "mandatory_met": ["req-1"],
        "rank": 1,
        "fit_score": 0.9,
        "top_n": true
      },
      "variant": {
        "status": "review_required",
        "requires_review": true,
        "flag_count": 1,
        "verified": {},
        "top_n": false,
        "retry": "unresolved",
        "elapsed_s": 3.2
      }
    }
  ]
}
```

- Use `variant_claims` to map claim IDs to `kind`, `support`, and `max_level`. Use `unsupported` with no maximum, or `resume_only` with a human-labelled maximum from 1 to 4.
- Match verified facts to gold IDs by meaning and source. Do not reuse model-generated claim IDs as gold IDs. Count an equivalent paraphrase as retained.
- Use `verified: {}` only if the observation confirms there are no verified facts. Use `null` when verification is unfinished or the facts are unavailable.
- Supply API dispositions and the scoring run’s exact clearance reference. Do not infer `clearance_valid` from the candidate’s current state.
- Use `top_n: null` if there is no matching shortlist observation. Use `mandatory_met: null` if there was no ranked result.
- Compare paired metrics across PR #13 configurations using the same frozen dataset. Record the commit, model, verifier, and test settings alongside each run. PR #13 is not in the current branch. No on/off result is claimed.

## Interpret the results

- **Workflow:** A ranked candidate who requires review must have valid clearance for the scored attempt. A known gate violation fails the check. Missing clearance evidence is unobserved, not a pass.
- **Evidence:** Report unsupported acceptance separately from E3/E4 inflation and unexpected mandatory credit. An externally unverified credential is not the same as an unsupported claim.
- **Omission:** Report recall by fact kind and shortlist exits. Count a paired fact loss only when the clean observation retained that fact. Report observed and labelled counts separately.
- **Privacy:** Use `CanaryAudit` with explicit surface and scope permissions. Require observations and allowed positive controls before treating zero hits as a pass. A forbidden marker fails the check. The report contains labels and counts, not marker values.
