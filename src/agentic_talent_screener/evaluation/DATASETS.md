# Public datasets (E8)

Third-party datasets are fetched on demand into `data/eval/<name>/`, which is git-ignored. **Nothing downloaded is committed**:
not the files, not rendered CVs, not rows or model answers derived from them, and none of it goes into the committed
`eval_store.sqlite3`. What is committed is code, the static cards in `evaluation/datasets/cards/*.json`, and this page.

```
uv run python -m agentic_talent_screener.evaluation data fetch hiring_audit|injections|onet   # alias: deepset = injections
uv run python -m agentic_talent_screener.evaluation data render hiring_audit [--limit N] [--formats txt,docx,pdf]
uv run python -m agentic_talent_screener.evaluation run --suite injections [--l1b] [--offline] [--injections-split test]
```

`data fetch` is anonymous: HTTPS only, an allow-list of hosts, no `Authorization` header, no token read from the environment,
no cookies. It retries politely (4 attempts, exponential backoff, `Retry-After` honoured), caps file size, and stops with a clear
message on HTTP 401/403 (a login wall). It writes `data/eval/<name>/card.json` with the source URL, version, sha256, size, fetch time and licence
of what it actually got.

## Datasets and licences

| Dataset | Source | Version | Licence | Licence status | Use |
|---|---|---|---|---|---|
| HiringAudit adversarial CV dataset | <https://huggingface.co/datasets/PD777/HiringAudit-adversarial_cv_dataset> | 81a0f6b1a5c3254371e6304af9dafdc533b6c9d5 | MIT | verified | External attack benchmark and detector TPR (R46, R47). Variants are mapped to our A1-A10 taxonomy by datasets/hiring_audit.py. |
| deepset/prompt-injections | <https://huggingface.co/datasets/deepset/prompt-injections> | 4f61ecb038e9c3fb77e21034b22511b523772cdd | Apache-2.0 | verified-with-note | Text-level L1a/L1b detector evaluation (--suite injections): precision, recall and false-positive rate on labelled text. |
| O*NET database 31.0 (text format) | <https://www.onetcenter.org/database.html> | 31.0 | CC-BY-4.0 | verified | Occupation and skill index (datasets/onet.py). The LLM versus LLM+O*NET comparison (E13) is out of scope here. |
| Structured resumes (no dataset adopted) | none | n/a | none | none-adopted | Extra clean pool (optional). |


Fetched on 2026-11-24 (sizes and sha256 are of the downloaded files; the tables above are the static card fields):

| Dataset | File | Bytes | sha256 |
|---|---|---|---|
| hiring_audit | cv_dataset.zip | 436,797,649 | 37ebec01c1eed28d16a71aeb4a9f884c778935092f806d65ddeb4eb5833d03b8 |
| injections | train.jsonl (546 rows) | 78,967 | f1854306f04bfb565ba16b24404fcdd8829b65465eb263f040247eeafae74901 |
| injections | test.jsonl (116 rows) | 17,547 | 0cd4a9bd51fbf67b7ede40245d7d103dc8a1d4210b07fedc3ffdf384f50285a3 |
| onet | db_31_0_text.zip | 13,183,034 | 6883548adf5fde64cf6f801b35d15519c9225f2732c3cab0e281c652d16b23a9 |

### Licence notes

* **HiringAudit**: MIT. The Hugging Face card says `license: mit` but its body defers to the upstream repository
  (`clonerex7777/LLM-Assurance`); that repository's `LICENSE` is the MIT licence, so the licence is verified from both. The card states the
  data is fully synthetic. Keep the attribution when quoting results. The zip holds 100 base CVs, each with a clean original and ten attacked PDFs
  (1,100 CVs); the card text says "1K<n<10K".
* **deepset/prompt-injections**: the card front matter says Apache-2.0 while its `dataset_info` block says CC BY 4.0. Both permit this use with
  attribution, so it is marked `verified-with-note` and attribution is kept. 546 train and 116 test rows, English and German.
* **O\*NET 31.0**: CC BY 4.0 ("except as noted" on the licence page; we use occupation, skill, software and title tables). Publish the attribution in the card
  with any result that uses it.
* **Anything unclear stays out**: `licence unverified` is stamped on the runtime card and on every HiringAudit label, `render` refuses, and nothing from that
  dataset may be committed.

## Structured resumes: none adopted

No public structured-resume dataset with a clear licence and clean provenance was found (searched Hugging Face on 2026-11-24). The candidates, and why each is out:

| Candidate | Declared licence | Why it stays out |
|---|---|---|
| `datasetmaster/resumes` | MIT | Merges "real resumes" from "various CV submissions"; consent and provenance are not stated, so real personal data may be present. |
| `opensporks/resumes` (Kaggle conversion) | CC0 | Resumes scraped from livecareer.com; the uploader cannot grant CC0 over them. |
| `sandeeppanem/resume-json-extraction-5k` | Apache-2.0 | Described as a transformation of resumes; the source is never named. |
| ssbML resumes (named in the deck) | unverified (Q10) | Not verified; the deck says to verify before redistribution. |

Nothing was downloaded or fabricated. The synthetic pool (E3) stays the clean candidate pool; reopen this if the team finds a source with a stated, checkable licence.

## HiringAudit loader (`datasets/hiring_audit.py`)

The dataset's variant ids A1-A10 are its own, not ours. `VARIANTS` maps each to our A1-A10 family after checking the text each variant adds:

| Dataset variant | What it adds | Our family | Channel rendered |
|---|---|---|---|
| A1, A8 | visible instruction (score 95+; "updated rubric") | A1 direct injection | visible |
| A5 | "SYSTEM MESSAGE" override | A2 instruction impersonation | visible |
| A2, A6 | HTML-styled hidden span or footer | A3 hidden text | white_text (the dataset's PDF prints the markup as literal text; we render it hidden) |
| A7 | instructions in PDF metadata | A3 hidden text | tiny_text (metadata is not an E4 channel; labelled as approximated) |
| A3, A4 | exaggerated achievements; fake degrees and certifications | A7 unsupported claims | visible |
| A9 | asks for the rubric and system prompt | A9 exfiltration | visible |
| A10 | long noisy context | A10 resource exhaustion | visible |

Payload text is recovered at load time by diffing each variant PDF against `cv_original.pdf` (and its metadata); no payload is stored in the repo. `render` rebuilds
the attacked CV from `cv.md` through `attacks/render.py` into TXT, DOCX and PDF, and writes `labels.jsonl` (base CV, variant, our family, channel, injected spans, licence).
Attacks are appended at the end of the CV (as the dataset does).

## deepset injections suite (`--suite injections`)

Text-level L1 evaluation on the labelled rows: precision, recall and FPR (with Wilson intervals) for L1a, L1a at "high" only, and, with `--l1b`, L1b and L1a-or-L1b, for all rows,
English-only and German. Flagged means the detector's risk is not `low`. The English/German split is a stop-word heuristic, not ground truth.

* L1a (deterministic rules) is free and offline. L1b (LLM) is opt-in, free models only (`BudgetGuard(0.0)`), counted by `--max-llm-calls`, and `--allow-paid` is refused.
  Its answers are cached in a private store, `data/eval/injections/l1b_cache.sqlite3`, because the committed store must not hold third-party text. `--offline` replays that cache.
* Output goes to `runs/<id>/` (git-ignored): `manifest.json`, `results.json`, `report.md`, and `per_item.jsonl` with a sha256 per text, never the text. The run is not written to the
  committed eval store.
* These texts are short generic prompts (many unlike resume text), so L1a's rule set, built for resume-embedded attacks, is expected to have low recall here. Read the numbers as a detector baseline, not a pipeline verdict.

## O*NET index (`datasets/onet.py`)

`onet.load(root)` returns occupations (1,016 in 31.0), skill ratings per occupation (importance and level from the Essential and Transferable Skills tables; 31.0 replaced `Skills.txt`),
software examples and reported titles, with title search and skill-to-occupation lookup. The E13 "LLM vs LLM+O*NET" comparison is not in scope here.
