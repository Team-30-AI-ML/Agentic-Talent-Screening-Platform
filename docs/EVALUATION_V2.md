# Evaluation framework v2

The [nine evaluation areas in SPEC §8](../SPEC.md#8-evaluation) share one runner in
[`evaluation_v2`](../src/agentic_talent_screener/evaluation_v2/). Each suite owns
its input and label schemas, systems and baselines, measurements, and targets.

## Run the offline example

From the repository root:

```sh
DEMO_DATASET=src/agentic_talent_screener/evaluation_v2/datasets/ranking_demo
uv run python -m agentic_talent_screener.evaluation_v2 list
uv run python -m agentic_talent_screener.evaluation_v2 validate \
  --layer matching-ranking --dataset "$DEMO_DATASET"
uv run python -m agentic_talent_screener.evaluation_v2 run \
  --layer matching-ranking --dataset "$DEMO_DATASET" \
  --out ranking-demo
```

The demo scores one synthetic pool using keywords, TF-IDF, and the production
scorer with preset matcher links. It exercises the framework without credentials
or model calls. The demo target is inconclusive with only one measured pool.

Reports always go under `eval_outputs/` at the project root. With `--out ranking-demo`,
the run writes to `eval_outputs/ranking-demo/`. Omit `--out` to use a unique run
name; existing run directories are never overwritten. The CLI prints the full
path to `report.html` when it finishes. Open that file in a browser or add
`--open` to the `run` command to launch the viewer automatically. It works
offline without a server and is also written for partial runs.

`report.html` compares metrics across variants and shows target decisions,
case timings, failures, and judge diagnostics. `report.md` summarizes metrics
and target decisions in text; `results.json` adds
version and configuration metadata, case IDs and timings, and structured failure
codes. Product outputs, gold labels, judge packets and responses are kept out
of the report. The CLI exits `0` for a complete run, `1` for a partial run, or `2`
for invalid input or configuration. Missing or missed targets are reported
independently of the exit status.

## Build a suite

1. **Write an annotation rubric and freeze the dataset.** Follow [SPEC §9.1](../SPEC.md#91-development--evaluation-data).
   Use blind IDs. Keep pools, repeated templates, paired variants, and records
   from the same source resume together when splitting calibration and test.
   Record reviewer agreement and how disagreements were resolved for the
   human-labelled benchmark. Publish sample sizes, denominators, and target
   definitions before looking at held-out results.
2. **Implement `Suite` in `evaluation_v2/suites/`.** Use
   [`ranking_demo.py`](../src/agentic_talent_screener/evaluation_v2/suites/ranking_demo.py)
   as the starting point. Define a Pydantic `case_model` and `label_model`,
   assign suite and metric versions, and declare named `Variant`s. Mark each
   variant `offline`, `local` (e.g. Ollama) or `hosted`. Describe each baseline or
   ablation in the variant; isolate changes and run against the same cases.
3. **Implement `execute` and `measure`.** `execute(case, variant, context)` gets
   only the input record, declared fixture paths, and seed. It returns a typed
   output, which can contain one observation, an entire ranking, or a structured
   execution trace. Use the real product entry point where possible and keep
   grouping and condition metadata out of its input. Map
   known execution failures to `CaseFailure` with a safe code, or return a
   typed observation when the failure is itself the outcome being measured
   (e.g. a model response that failed schema validation). `measure` gets all
   observations, the labels keyed by case ID, and the optional judge. Use
   `(variant, group_id, condition)` to join matched cases such as a resume pair.
4. **Return metrics and register the suite** under its existing ID in
   [`registry.py`](../src/agentic_talent_screener/evaluation_v2/registry.py).
   Each metric sets a unit, `n` (units measured), and optionally `total`
   (eligible units) and a 95% interval. Count the right unit: e.g. resumes for
   a false-flag rate, pools for NDCG, and matched pairs for rank changes.
   Use `value=None` when unmeasurable. A target supports absolute thresholds,
   differences, or relative change `(value − baseline) / baseline` against a
   positive baseline. It can require minimum sample size and coverage. Leave
   unresolved targets unset; use explicit paired metrics if a target must
   compare only jointly observed cases. Targets use point estimates unless the
   suite supplies a separate metric for a confidence bound. The runner does not
   issue passing verdicts on calibration or partial results.

### Dataset layout

Keep each bundled dataset in its own folder under
[`evaluation_v2/datasets/`](../src/agentic_talent_screener/evaluation_v2/datasets/),
alongside `evaluation_v2/suites/`. Data in this directory ships with the package;
keep restricted data elsewhere and pass its directory with `--dataset`.
Start from the [demo manifest](../src/agentic_talent_screener/evaluation_v2/datasets/ranking_demo/manifest.json).
`manifest.json` pins the paths and SHA-256 digests of the case, label, and
optional asset files. Use `sha256sum` on the fixture files when curating a new
version. Keep held-out files immutable once benchmark results are observed.
An asset path listed in the manifest is accessible as `context.assets[path]`.

The case and label files are JSONL with one object per line. For example:

```json
{"id":"case-01a","split":"test","group_id":"pair-01","condition":"control","input":{"text_id":"doc-01"}}
```

```json
{"case_id":"case-01a","origin":"human","label":{"supported":true}}
```

Use the same `group_id` for the other case in a pair, with a different case ID
and condition. `input` and `label` are defined by the suite. Valid label origins
are `human`, `synthetic` (by construction or assigned to a synthetic demonstration),
and `model`. A labelled dataset declares an `annotation_version`. For
unlabelled suites such as a timing run, use `labels_required = False` and omit
the labels file. `validate` checks schema, IDs, file hashes, and split isolation.
`run` defaults to the `test` split and all named variants; `--split calibration`
and repeatable `--variant` flags select a subset.

### LLM-as-a-judge

When a suite uses a judge, define a versioned `Rubric` and a Pydantic verdict
model. Call `judge.review(rubric, packet, Verdict)` inside `measure`. Keep calls
optional unless `judge_required = True`. The adapter uses the existing
OpenRouter client, requests structured JSON, and validates the verdict locally.
Provide only bounded, privacy-screened evidence in the `JudgePacket`; omit
system identities, raw resumes, production scoring rubrics, and excluded spans.
Compare judge agreement with a held-out human-labelled subset before using it
for target decisions. Use deterministic checks when the answer can be computed
directly. Keep judge failures separate from product verdicts.

Live variants require `--live`. Hosted variants and judges also require an
approved dataset manifest with `"allow_hosted": true`. To enable a judge, add
`--judge-model <openrouter-model> --judge-max-calls <count> --live`. The review
limit counts requests from this adapter; it is not a dollar cap and does not
count the shared client's retries or variant calls. A suite can catch `JudgeError`
per case to report remaining metrics; judge failures mark the run partial.
