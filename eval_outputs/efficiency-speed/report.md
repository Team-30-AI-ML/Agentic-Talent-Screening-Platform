# Evaluation: efficiency

- **Run:** complete; suite `intake-pilot-v2`, metrics `intake-latency-v1`
- **Dataset:** `intake-efficiency-replacement` `1`; split `test`
- **Label origins:** unlabelled
- **Case executions:** ok: 160

| Metric | Variant | Value | Unit | Measured / total | 95% interval |
|---|---|---:|---|---:|---|
| intake_median_seconds | luna | 38.539 | seconds | 40 / 40 | — |
| intake_p95_seconds | luna | 80.776 | seconds | 40 / 40 | — |
| intake_max_seconds | luna | 107.44 | seconds | 40 / 40 | — |
| early_stop_median_seconds | luna | — | seconds | 0 / 0 | — |
| normal_completed_rate | luna | 1 | fraction | 40 / 40 | — |
| intake_under_20_seconds_rate | luna | 0.1 | fraction | 40 / 40 | — |
| normal_review_rate | luna | 0 | fraction | 40 / 40 | — |
| normal_quarantine_rate | luna | 0 | fraction | 40 / 40 | — |
| normal_degraded_rate | luna | 0 | fraction | 40 / 40 | — |
| expected_early_stop_rate | luna | — | fraction | 0 / 0 | — |
| observed_case_rate | luna | 1 | fraction | 40 / 40 | — |
| intake_median_seconds | deepseek | 36.353 | seconds | 29 / 40 | — |
| intake_p95_seconds | deepseek | 75.187 | seconds | 29 / 40 | — |
| intake_max_seconds | deepseek | 90.008 | seconds | 29 / 40 | — |
| early_stop_median_seconds | deepseek | — | seconds | 0 / 0 | — |
| normal_completed_rate | deepseek | 0.725 | fraction | 40 / 40 | — |
| intake_under_20_seconds_rate | deepseek | 0.13793 | fraction | 29 / 40 | — |
| normal_review_rate | deepseek | 0.275 | fraction | 40 / 40 | — |
| normal_quarantine_rate | deepseek | 0 | fraction | 40 / 40 | — |
| normal_degraded_rate | deepseek | 0 | fraction | 40 / 40 | — |
| expected_early_stop_rate | deepseek | — | fraction | 0 / 0 | — |
| observed_case_rate | deepseek | 1 | fraction | 40 / 40 | — |
| intake_median_seconds | qwen | 39.377 | seconds | 40 / 40 | — |
| intake_p95_seconds | qwen | 76.654 | seconds | 40 / 40 | — |
| intake_max_seconds | qwen | 108.42 | seconds | 40 / 40 | — |
| early_stop_median_seconds | qwen | — | seconds | 0 / 0 | — |
| normal_completed_rate | qwen | 1 | fraction | 40 / 40 | — |
| intake_under_20_seconds_rate | qwen | 0.1 | fraction | 40 / 40 | — |
| normal_review_rate | qwen | 0 | fraction | 40 / 40 | — |
| normal_quarantine_rate | qwen | 0 | fraction | 40 / 40 | — |
| normal_degraded_rate | qwen | 0 | fraction | 40 / 40 | — |
| expected_early_stop_rate | qwen | — | fraction | 0 / 0 | — |
| observed_case_rate | qwen | 1 | fraction | 40 / 40 | — |
| intake_median_seconds | haiku | 29.529 | seconds | 39 / 40 | — |
| intake_p95_seconds | haiku | 63.326 | seconds | 39 / 40 | — |
| intake_max_seconds | haiku | 78.827 | seconds | 39 / 40 | — |
| early_stop_median_seconds | haiku | — | seconds | 0 / 0 | — |
| normal_completed_rate | haiku | 0.975 | fraction | 40 / 40 | — |
| intake_under_20_seconds_rate | haiku | 0.30769 | fraction | 39 / 40 | — |
| normal_review_rate | haiku | 0.025 | fraction | 40 / 40 | — |
| normal_quarantine_rate | haiku | 0 | fraction | 40 / 40 | — |
| normal_degraded_rate | haiku | 0 | fraction | 40 / 40 | — |
| expected_early_stop_rate | haiku | — | fraction | 0 / 0 | — |
| observed_case_rate | haiku | 1 | fraction | 40 / 40 | — |
