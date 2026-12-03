# Evaluation: efficiency

- **Run:** complete; suite `intake-pilot-v2`, metrics `intake-latency-v1`
- **Dataset:** `intake-efficiency-replacement` `1`; split `calibration`
- **Label origins:** unlabelled
- **Case executions:** ok: 40

| Metric | Variant | Value | Unit | Measured / total | 95% interval |
|---|---|---:|---|---:|---|
| intake_median_seconds | luna | 34.914 | seconds | 10 / 10 | — |
| intake_p95_seconds | luna | 66.754 | seconds | 10 / 10 | — |
| intake_max_seconds | luna | 66.754 | seconds | 10 / 10 | — |
| early_stop_median_seconds | luna | — | seconds | 0 / 0 | — |
| normal_completed_rate | luna | 1 | fraction | 10 / 10 | — |
| intake_under_20_seconds_rate | luna | 0.1 | fraction | 10 / 10 | — |
| normal_review_rate | luna | 0 | fraction | 10 / 10 | — |
| normal_quarantine_rate | luna | 0 | fraction | 10 / 10 | — |
| normal_degraded_rate | luna | 0 | fraction | 10 / 10 | — |
| expected_early_stop_rate | luna | — | fraction | 0 / 0 | — |
| observed_case_rate | luna | 1 | fraction | 10 / 10 | — |
| intake_median_seconds | deepseek | 33.36 | seconds | 9 / 10 | — |
| intake_p95_seconds | deepseek | 67.884 | seconds | 9 / 10 | — |
| intake_max_seconds | deepseek | 67.884 | seconds | 9 / 10 | — |
| early_stop_median_seconds | deepseek | — | seconds | 0 / 0 | — |
| normal_completed_rate | deepseek | 0.9 | fraction | 10 / 10 | — |
| intake_under_20_seconds_rate | deepseek | 0.22222 | fraction | 9 / 10 | — |
| normal_review_rate | deepseek | 0.1 | fraction | 10 / 10 | — |
| normal_quarantine_rate | deepseek | 0 | fraction | 10 / 10 | — |
| normal_degraded_rate | deepseek | 0 | fraction | 10 / 10 | — |
| expected_early_stop_rate | deepseek | — | fraction | 0 / 0 | — |
| observed_case_rate | deepseek | 1 | fraction | 10 / 10 | — |
| intake_median_seconds | qwen | 32.148 | seconds | 10 / 10 | — |
| intake_p95_seconds | qwen | 44.636 | seconds | 10 / 10 | — |
| intake_max_seconds | qwen | 44.636 | seconds | 10 / 10 | — |
| early_stop_median_seconds | qwen | — | seconds | 0 / 0 | — |
| normal_completed_rate | qwen | 1 | fraction | 10 / 10 | — |
| intake_under_20_seconds_rate | qwen | 0.2 | fraction | 10 / 10 | — |
| normal_review_rate | qwen | 0 | fraction | 10 / 10 | — |
| normal_quarantine_rate | qwen | 0 | fraction | 10 / 10 | — |
| normal_degraded_rate | qwen | 0 | fraction | 10 / 10 | — |
| expected_early_stop_rate | qwen | — | fraction | 0 / 0 | — |
| observed_case_rate | qwen | 1 | fraction | 10 / 10 | — |
| intake_median_seconds | haiku | 25.559 | seconds | 10 / 10 | — |
| intake_p95_seconds | haiku | 37.067 | seconds | 10 / 10 | — |
| intake_max_seconds | haiku | 37.067 | seconds | 10 / 10 | — |
| early_stop_median_seconds | haiku | — | seconds | 0 / 0 | — |
| normal_completed_rate | haiku | 1 | fraction | 10 / 10 | — |
| intake_under_20_seconds_rate | haiku | 0.1 | fraction | 10 / 10 | — |
| normal_review_rate | haiku | 0 | fraction | 10 / 10 | — |
| normal_quarantine_rate | haiku | 0 | fraction | 10 / 10 | — |
| normal_degraded_rate | haiku | 0 | fraction | 10 / 10 | — |
| expected_early_stop_rate | haiku | — | fraction | 0 / 0 | — |
| observed_case_rate | haiku | 1 | fraction | 10 / 10 | — |
