# L3 NLI: 1,101-pair model comparison

This result package contains a complete run over the synthetic,
construction-labelled L3 NLI benchmark:

- 367 `entailed` pairs;
- 367 `contradicted` pairs;
- 367 `insufficient_evidence` pairs.

Every model processed the same 1,101 claim/evidence pairs. The benchmark
measures adherence to this L3 NLI contract, not natural-resume screening
accuracy. The paired dataset hash is
`437be54c55cda2012623f44327f8a0afe0f5feb3fb645413e2eefe0a67355fde`.

| Model | Backend | Accuracy | Macro-F1 | Entailed P/R | Contradicted P/R | Insufficient P/R | Unsupported false acceptance | Mean latency | Exact cost |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| ATS-Qwen 2.5 3B | Ollama | 71.39% | 68.09% | 100.00 / 89.10 | 98.92 / 25.07 | 53.89 / 100.00 | 0.00% | 0.32s | N/A |
| Qwen 3.8 Flash | OpenRouter chat | 91.64% | 91.78% | 100.00 / 89.65 | 94.83 / 89.92 | 82.55 / 95.37 | 0.00% | 0.81s | N/A |
| DeepSeek V4.1 Flash | OpenRouter chat | 93.28% | 93.41% | 100.00 / 89.92 | 100.00 / 89.92 | 83.22 / 100.00 | 0.00% | 0.76s | N/A |
| Claude Haiku 5.5 | OpenRouter chat | 92.92% | 93.05% | 99.70 / 89.10 | 100.00 / 89.92 | 82.62 / 99.73 | 0.14% | 1.06s | N/A |
| GPT-6 Luna | OpenRouter chat | 91.83% | 91.99% | 100.00 / 89.65 | 99.07 / 86.65 | 80.71 / 99.18 | 0.00% | 1.22s | N/A |
| Liquid d1.2-ultra | OpenRouter Decisions | 93.28% | 93.41% | 100.00 / 89.92 | 100.00 / 89.92 | 83.22 / 100.00 | 0.00% | 0.73s | US$0.007849 |

`P/R` means precision / recall. The exact cost is available only for Liquid's
Decisions API, which returns a per-request usage cost; chat-model cost was not
captured by the evaluator.

`comparison.csv` contains the cross-model metrics. `model_results/` contains
the complete metric records, including per-class F1, confusion matrices, Wilson
intervals, latency, and failure counts. Raw per-pair prediction logs are
intentionally excluded from this committed result package.
