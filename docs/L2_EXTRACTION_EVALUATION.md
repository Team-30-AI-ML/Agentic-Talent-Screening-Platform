# L2 resume extraction evaluation

**Luna had the highest all-case recall: 40.3%.** It produced L2 output for all
40 resumes. Haiku produced output for 39, and DeepSeek for 27. These results
measure exact-match agreement with the reference labels, not semantic accuracy.

## Held-out results

All three runs used the same dataset hash and 40 synthetic test resumes. The
dataset had 1,182 facts in model-drafted reference labels reviewed before
evaluation. The suite measures L2 proposals after production L0 and L1
preparation. It does not run L3, verify citations, or use a JD.

| Variant | L2 output | Precision | Recall with output | Recall across all 40 | F1 with output |
|---|---:|---:|---:|---:|---:|
| Luna | 40/40 | 25.5% | 40.3% | 40.3% (476/1,182) | 31.2% |
| Haiku | 39/40 | 27.1% | 32.6% | 31.8% (376/1,182) | 29.6% |
| DeepSeek | 27/40 | 28.6% | 53.5% | 25.6% (303/1,182) | 37.2% |

Each match requires the same fact type and normalized wording or an approved
alias. Precision counts all proposals from resumes with output. Recall with
output excludes resumes that produced no output. All-case recall counts their
reference facts as missed. The reports do not identify why those cases did
not produce output. No Qwen run is included.

| Variant | Run report | Browser report | Structured results |
|---|---|---|---|
| Luna | [Markdown](../eval_outputs/extraction-lbt4ajgz/report.md) | [HTML](../eval_outputs/extraction-lbt4ajgz/report.html) | [JSON](../eval_outputs/extraction-lbt4ajgz/results.json) |
| Haiku | [Markdown](../eval_outputs/extraction-ic2_ozh9/report.md) | [HTML](../eval_outputs/extraction-ic2_ozh9/report.html) | [JSON](../eval_outputs/extraction-ic2_ozh9/results.json) |
| DeepSeek | [Markdown](../eval_outputs/extraction-a_n_bahx/report.md) | [HTML](../eval_outputs/extraction-a_n_bahx/report.html) | [JSON](../eval_outputs/extraction-a_n_bahx/results.json) |

## Interpretation

- **Compare recall with output coverage.** DeepSeek had the highest F1 on
  resumes with output. It had the lowest recall across all 40 resumes.
- **Skills matched more often than other types.** Luna matched 64.7% of
  reference skills across all cases. Haiku matched 51.7%, and DeepSeek 42.1%.
- **Audit experience and education mismatches first.** Luna matched 13 of
  296 experience facts and 3 of 111 education facts. Exact matching cannot
  distinguish a correct paraphrase from a missed or incorrect fact.
- **Do not read these scores as citation accuracy.** The suite did not check
  whether source spans support the proposals. It did not measure ranking or
  screening accuracy.

Use the calibration split to inspect a sample of mismatches before changing
the scoring rules. Separate extraction errors from wording, fact boundaries,
and label gaps. Consider field-level checks for role, employer, and dates.
Keep this held-out result as the baseline.

This publication includes the generated reports and interpretation only. It
omits resumes, reference fact values, and individual model outputs.
