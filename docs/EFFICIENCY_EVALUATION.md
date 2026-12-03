# Efficiency evaluation results

The Efficiency suite measures one L0–L3 resume intake call per file and model.
It includes in-pipeline retries. It excludes upload, queue wait, persistence,
durable worker retries, and ranking. All variants use the same L3 verifier and
fallback. The selected model changes L1b and L2 only.

The dataset has 50 synthetic resumes. The calibration split has 10 files. The
held-out split has 40. Groups with matching extracted content stay in one split.
The reports use blind case IDs. The source resumes are not published here.

## Calibration

[Summary](../eval_outputs/efficiency-se3yobcl/report.md) ·
[HTML report](../eval_outputs/efficiency-se3yobcl/report.html) ·
[Results JSON](../eval_outputs/efficiency-se3yobcl/results.json)

| Model | Completed | Median | p95 | Maximum | Completed in <20 s |
|---|---:|---:|---:|---:|---:|
| Luna | 10/10 | 34.9 s | 66.8 s | 66.8 s | 1/10 |
| DeepSeek | 9/10 | 33.4 s | 67.9 s | 67.9 s | 2/10 |
| Qwen | 10/10 | 32.1 s | 44.6 s | 44.6 s | 2/10 |
| Haiku | 10/10 | 25.6 s | 37.1 s | 37.1 s | 1/10 |

## Held-out test

[Summary](../eval_outputs/efficiency-speed/report.md) ·
[HTML report](../eval_outputs/efficiency-speed/report.html) ·
[Results JSON](../eval_outputs/efficiency-speed/results.json)

| Model | Completed | Median | p95 | Maximum | Completed in <20 s |
|---|---:|---:|---:|---:|---:|
| Luna | 40/40 | 38.5 s | 80.8 s | 107.4 s | 4/40 |
| DeepSeek | 29/40 | 36.4 s | 75.2 s | 90.0 s | 4/40 |
| Qwen | 40/40 | 39.4 s | 76.7 s | 108.4 s | 4/40 |
| Haiku | 39/40 | 29.5 s | 63.3 s | 78.8 s | 12/40 |

Latency statistics include only successful, non-degraded intakes. The last
column uses all eligible files, including cases that did not complete. The
generated reports use successful intakes as the denominator for that rate.
For example, Haiku shows 12/39 there and 12/40 here.

## Interpretation

- No model met the strict under-20-second target. Even the lowest median was
  above 20 seconds.
- Haiku had the lowest measured latency and completed 39 of 40 files. Luna
  and Qwen completed all 40.
- DeepSeek sent 11 files to manual review. Its latency excludes those files,
  so its lower median does not show that it is faster on the full workload.
- The dataset has no expected early stops. The early-stop metrics have no
  denominator. The suite does not calculate confidence intervals.
- The reports do not retain the specific reason for each manual-review outcome.
  Add safe stage timings and reason codes before diagnosing the slow cases.

Use calibration to compare Haiku with a model that completed all 40 files.
Keep the held-out results as the baseline. These measurements do not establish
extraction quality or hiring suitability.

## Run with an approved local dataset

Use a dataset directory that contains `manifest.json`, `cases.jsonl`, and the
referenced resume assets. Live runs require hosted approval in the manifest.

```powershell
uv run python -m agentic_talent_screener.evaluation_v2 run --layer efficiency --dataset <dataset-dir> --split calibration --variant haiku --live
```

Repeat `--variant` to compare selected models. Omit the flag to run all four.
