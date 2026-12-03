# JD-analysis evaluation: results and interpretation

## Results

| Model | Valid drafts | Families passed | Anchor recall | Labelled requirement success | Non-scoring passage recall |
|---|---:|---:|---:|---:|---:|
| Luna | 12/12 (100%) | 3/3 (100%) | 100% | 91.7% | 12/12 (100%) |
| Qwen | 12/12 (100%) | 3/3 (100%) | 100% | 75.0% | 12/12 (100%) |
| DeepSeek | 12/12 (100%) | 3/3 (100%) | 94.4% | 77.8% | 12/12 (100%) |
| Haiku | 11/12 (91.7%) | 2/3 (66.7%) | 97.0% | 93.9% | 11/11 valid drafts (100%) |

## Interpretation

- Luna is the strongest all-round result in this run. It produced valid drafts for every case, found every labelled qualification, and scored well on the stricter requirement checks.
- Haiku had the highest labelled requirement success among valid drafts. One draft failed validation, so its reliability was lower. Case `jd-06` had an invalid source-line range for a non-scoring passage.
- Qwen found every labelled qualification but had lower labelled requirement success. It did not consistently preserve all labelled details, such as priority, minimum years, or option grouping.
- DeepSeek produced valid drafts for every case. Its anchor recall and labelled requirement success were lower than Luna's and Haiku's.

Anchor recall checks whether the draft includes labelled qualification terms in both the requirement text and its cited source excerpt. Labelled requirement success also checks provenance, priority, minimum years, and labelled option details.

## Limits

This pilot has 12 synthetic cases from three fictional role families. Each family has four text conditions. It does not measure real-job-description performance, precision on extra requirements, or PDF extraction. It has no confidence intervals or pass/fail targets.

These results support further testing. They do not establish a definitive model ranking.
