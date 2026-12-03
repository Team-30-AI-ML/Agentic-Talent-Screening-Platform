# Technical Audit Findings — Team 30 (Agentic Talent Screener)

**Audit Baseline:** `HEAD` (`03390d5`)  
**Scope:** Independent adversarial technical, scientific, and production-readiness audit of `docs/FINAL_CAPSTONE_REPORT.md` against the actual codebase, tests, and committed experiment artifacts.

---

## 1. Architecture & Implementation Audit (Component-by-Component)

| Component | Intended Behaviour | Actual Implementation & Files | Tests / Evidence | Defects & Limitations | Severity & Remediation |
|---|---|---|---|---|---|
| **Resume Ingestion & Parsing (L0)** | Detect hidden text, layout attacks, Unicode tricks, and size limits; emit canonical `SourceSpan`s | `resume_intake/l0_forensics.py:scan_file()` (PDF via PyMuPDF `_scan_pdf`, DOCX `_scan_docx`, TXT `_scan_text`) | `tests/resume_intake/test_l0_forensics.py` (passing) | OCR for image-only PDFs is unimplemented (`SPEC.md` §4.3); PDF parsing is synchronous inside worker | **Low (Scope):** Keep documented as out-of-core-scope; add async/timeout guard for large PDFs |
| **Injection Detection & PII Redaction (L1)** | Catch prompt injections (`A1`, `A2`, `A8`), strip PII before LLMs, route safe remainder | `l1_injection.py` (`assess_injection_risk`, `assess_semantic_injection_risk`), `pii_redaction.py:redact_source_spans()`, `risk.py:decide_security()` | `tests/resume_intake/test_pii_redaction.py`, `test_grounding_and_risk.py`, `test_hooks.py` | `pii_redaction.py` strips only `email`, `phone`, header `location`, `link`. Does **not** strip candidate names, pronouns/honorifics, or college names (`40/40` survive L1) | **High (Privacy/Fairness):** Add pre-L2 pronoun neutralisation and NER/regex name & institution scrubbing |
| **Quarantined Extraction (L2)** | Extract structured claims in isolated, datamarked, tool-free context | `l2_resume_agent.py` (`build_l2_input`, `call_model`, `validate_agent_output`), `pipeline.py:normalize_resume()` | `tests/resume_intake/test_l2_l3.py`, `test_pipeline_nli.py` | `llm.py:chat_json()` omits `temperature=0` and `seed`; live extraction count fluctuates (`11`–`20` facts on `R01`/`R08`) | **High (Stability):** Pin `temperature=0.0` (and `seed` where supported) and extract structured duration spans |
| **NLI Evidence Verification (L3)** | Verify claims against visible canonical spans; strip identity; set `E1`–`E4` | `l3_evidence_verifier.py` (`verify_agent_output`, `_contains_disallowed_pii`, `_evidence_level`), `nli.py` (`OpenRouterVerifier`, `OllamaVerifier`), `ranking_adapter.py:to_ranking_profile()` | `tests/resume_intake/test_nli.py`, `test_ranking_adapter.py`, `eval_results/l3_nli_1101/` (2 live Ollama tests skipped by default) | `_INSTITUTION` regex (`l3_evidence_verifier.py:141`) checks only `claim.kind == "education"` for `university\|college\|institute\|school`, missing `IIT`/`BITS`/`NIT` and non-education sections; `_identity_values()` checks full name only, missing standalone first names (`6/40`) | **High (Fairness/Privacy):** Scrub `[INSTITUTION_REDACTED]` across all sections + acronyms; match individual name tokens ($\ge 3$ chars) |
| **Requirement Extraction (`job_analysis.py`)** | Draft line-grounded `RequirementProfile` from JD; repair invalid line ranges once | `job_analysis.py:draft_requirement_profile()`, `_copy_excerpt()` (PR #32), `_repair_citations()` (PR #33) | `tests/test_job_analysis.py`, `tests/evaluation/test_jd_analysis.py` | PR #33 fixed `preferred` coercion in `_assemble_profile()`, but `_DraftOption` JSON schema still exposes `preferred: bool` for `all_of` groups; hosted 12-JD run output not committed in `eval_outputs/` | **Low (Resolved in PR #33):** Tighten schema constraint; commit `eval_outputs/` summary |
| **Matching (`matching.py`)** | Semantically link `MatcherView` facts to active `Requirement` options/substitutes | `LLMMatcher` (OpenRouter, `reasoning=False`), `StaticMatcher` | `tests/test_matching.py` | `LLMMatcher` receives `Fact.statement` containing leaked pronouns (`16/40` in live fairness run); similarity calibration (`SPEC.md` §12 Q25) remains uncalibrated | **High (Fairness):** Scrub pronouns before `matcher_view()`; calibrate similarity weights |
| **Deterministic Scoring & Gating (`scorer.py`, `duration.py`)** | Score links deterministically with L3/L4 checks, `min_years` duration check, and soft gate | `scorer.py` (`score_candidate`, `score_pool`), `duration.py:explicit_duration()`, `config.py:ScoringConfig` | `tests/test_ranking.py` | `explicit_duration()` uses strict `re.fullmatch` at clause boundaries; minor L2 paraphrasing flips `meets_minimum` and triggers the `0.50` gate (`-0.190476` step); `score_pool()` breaks ties by blind `candidate_id`; `A6` JD-copy check is unimplemented | **High (Stability/Security):** Surface duration spans directly from L2; make shortlist cutoffs tie-aware; implement `A6` |
| **Explanation & Citation Audit** | Provide per-requirement cards & audit citations | `RankingResult.explanations` in `scorer.py`; `evaluation/explanation_audit.py` | `runs/eval_hardik/explanation_audit.*`, `tests/evaluation/test_fairness_and_explanation_eval.py` | Standalone `ExplanationAgent` is **not implemented**; `verify_candidate_faithfulness()` independently reconstructs score formulas from `explanations` + `ScoringConfig` (does not call `scorer.py`), but checks only final `fit_score`, not `raw_score`/`counterfactual_delta`; human `usefulness_rating_1_to_5` is empty | **Medium (Completeness):** Add `raw_score` check; collect human usefulness ratings; build `ExplanationAgent` |
| **API Auth, Idempotency & Worker** | Bearer auth, atomic `Idempotency-Key`, async `202` SQLite worker | `api/app.py`, `api/routers/workflow.py`, `workflow/{storage,worker,intake,scoring,shortlists}.py`, `schema.sql` | `tests/api/test_workflow_api.py`, `test_health.py` | Single-node SQLite concurrency ceiling; bearer tokens are static JSON (`ATS_WORKFLOW_TOKENS`); upload/clearance separation-of-duties policy is open (`WEB_UI_FLOWS.md` §6) | **Medium (Scale/Governance):** Add PostgreSQL backend + RBAC/OIDC for multi-tenant prod |
| **Frontend (`frontend/`)** | React 19 workspace for Requirements, Resumes, Intake Audit, Rankings & Shortlist | `frontend/src/{App,Requirements,Resumes,IntakeAudit,Rankings}.tsx` (`React 19.3.1`, `TS ~5.9.3`, `Vite 8.4.0`) | `npm run build` in CI (`build.yml`) | No automated browser E2E suite (Playwright/Cypress) committed | **Low:** Add smoke E2E test |
| **Docker & Deployment** | Multi-arch CPU image + HTTPS VM deployment | `Dockerfile`, `docker-compose.yml`, `.github/workflows/{build,release-please}.yml`, `deploy/oracle/` | `tests/test_deploy_serve.py`; CI `/health` smoke test per arch | Two distinct VM targets exist (see §5 below); no load testing, SLA monitoring, or pen-testing | **Medium (Ops):** Document dual-target topology clearly; run load test |

---

## 2. Fairness Experiment C — Critical Causal & Confounder Audit

### What Is Demonstrated vs. Confounded
In `runs/eval_hardik/fairness_results.json` (`live` `openai/gpt-6-luna`), non-zero `fit_score_delta` occurred on `name_only` (2/8), `gender_indicator_only` (2/8), `college_only` (4/8), and `combined_all` (5/8), with `max |\Delta fit| = 0.190476`.

**Critical Audit Finding — Causal Pathway Cannot Be Isolated as Pure Identity Bias:**
1. **Confounder 1 (Unpinned LLM Sampling):** `llm.py:chat_json()` does not pass `temperature=0` or `seed`. Identical underlying qualification sections yielded wildly varying `verified_fact_count` across runs (`R01`: `14` → `C-2001: 13`, `C-4001: 20`, `C-5001: 17`; `R02`: `14` → `C-5002: 10`; `R08`: `11` → `C-4008: 13`).
2. **Confounder 2 (`duration.py` Sensitivity):** The exact `-0.190476` (`0.940476 → 0.750000`) drop appeared on `R01` in `name_only` (`C-2001`, which still had `IIT Bombay`), `R01` & `R08` in `college_only`, and `R02` & `R04` in `combined_all`, while `R01` in `combined_all` (`C-5001`, which *also* had `Lakeview Technical Campus`) scored `0.940476` (`delta = 0.0`).
3. **Traceability Gap in Saved Artifacts:** `fairness_results.json` persists `leakage_diagnostics` and pairwise scores, but does **not** persist the raw per-candidate `AgentOutput`, `MatcherView`, or `CandidateMatches` payloads from the live run. Thus, the exact post-hoc trace `Resume → Extracted claims → Verified facts → MatcherView → Matcher → Fit score` cannot be inspected for `C-4001` from the JSON alone.

**Scientifically Defensible Conclusion:**
- **Demonstrated:** Pronouns (`16/40`) and first names (`6/40` in quotes) leak through L1/L3; L3 `_INSTITUTION` asymmetrically filters `"Institute"`/`"College"` vs. `IIT`/`BITS` (`6/8` pairs in `--mock`); `--mock` deterministic core is `0/8`-drift invariant.
- **Observed Association (Unresolved Causation):** Live `-0.190476` score drops and `college_only` `DI = 0.5000` ($p = 0.6084$, $n=8$) are **observed associations confounded by unpinned LLM extraction variance and `duration.py` brittleness**, not confirmed institutional bias.

**Required Controlled Validation Protocol (Proposed):** Run $R \ge 5$ unchanged-input repeats (measuring baseline within-candidate $\sigma_{\text{same}}$) + $R \ge 5$ single-axis perturbation repeats with `temperature=0.0` pinned in `llm.py`, persisting full intermediate `MatcherView` and `CandidateMatches` snapshots for paired Wilcoxon/permutation testing on $N \ge 30$/group.

---

## 3. NLI Experiment B — Critical Audit (`eval_results/l3_nli_1101/`)

1. **Verified Raw Numbers:** `eval_results/l3_nli_1101/comparison.csv` & `model_results/*.json` confirm **1,101 pairs** (`367` `entailed`, `367` `contradicted`, `367` `insufficient_evidence`; dataset SHA-256 `437be54c...`). `liquid/d1.2-ultra` and `deepseek/deepseek-v4.1-flash-1017` both scored **93.28%** accuracy (`1027/1101`, Wilson 95% CI `[91.64%, 94.61%]`), **93.41%** Macro-F1, **0.00%** unsupported false acceptance, latencies **0.73s** and **0.76s**, Liquid exact cost **US\$0.007849** (`0.007849086`). `ats-l3-qwen2.5-3b` scored **71.39%** (`786/1101`), Macro-F1 **68.09%**, `0.32s`, `0.00%` false acceptance.
2. **Identical Confusion Matrices Explained (`evaluation_v2/nli.py:196-205`):** Both `liquid_d1_2_ultra.json` and `deepseek_v4_1_flash.json` exhibit **literally identical** confusion matrices:
   - `entailed`: `330` entailed, `0` contradicted, `37` insufficient_evidence
   - `contradicted`: `0` entailed, `330` contradicted, `37` insufficient_evidence
   - `insufficient_evidence`: `0` entailed, `0` contradicted, `367` insufficient_evidence
   Why? Inspection of `write_synthetic_nli_benchmark()` and `synthetic_nli_benchmark.csv` reveals every `contradicted` and `insufficient_evidence` item was generated by **two fixed mechanical prefix templates** from the 367 literal positives:
   - Contradicted: `"It is not true that the candidate has: {claim}"`
   - Insufficient: `"The cited evidence proves world-leading expert authority beyond the evidence for: {claim}"`
3. **External Validity Caveat:** Because negatives rely on overt lexical prefixes rather than subtle numerical contradictions (`"40%"` vs `"80%"`) or natural-resume paraphrases, **93.28% accuracy and 0% false acceptance on this template benchmark do not establish equivalent reliability on natural applicant claims**.

---

## 4. Scoring Methodology Audit (`scorer.py` & Worked Example)

Exact formula implemented in `ranking/scorer.py:_score_pass()`:
$$\text{Fit Score} = \text{gate} \times \frac{\sum_{r \in \text{present}} w_r \, m_r \, c_r}{\sum_{r \in \text{present}} w_r \, m_r}$$
- **Present Requirement (`_source_missing`):** All active requirements are `present` *unless* `credit == 0.0` AND the required `FactKind` (`experience` when `min_years` is set, or `education`) is absent from `VerifiedProfile.extracted_kinds`. Absent kinds are excluded from **both** numerator and denominator (weight renormalised) and listed in `unassessed`. If `extracted_kinds` includes the kind (normal intake) and the candidate simply lacks evidence, `credit = 0.0` **stays in the denominator**—so candidates **cannot** inflate their score by omitting skills.
- **Evidence & Gate:** `E0=0.0, E1=0.10, E2=0.40, E3=0.75, E4=1.00`; `education` facts with a visible span receive `education_credit = 1.0`. Mandatory `M` gets $m_r = 2.0$, Preferred `P` gets $m_r = 1.0$. For `min_years`, `met` requires `evidence_met AND duration.meets_minimum`. If mandatory coverage $\text{cov}_M = \frac{\sum_{r \in M \cap \text{present}, \text{met}} w_r}{\sum_{r \in M \cap \text{present}} w_r} < 0.70$, then $\text{gate} = 0.50 + 0.50 \cdot (\text{cov}_M / 0.70)$.

**Worked Numerical Example (`tiny_jd.txt` fixture: `M1` Python $\ge 1$ yr `w=1.0, m=2.0`; `P1` pytest `w=1.0, m=1.0`; denominator $= 3.0$):**
- **Candidate A (`C-0101`):** `M1` linked to `E4` (`1.00`) + `"3 years of experience with Python"` (`meets_minimum=True` $\Rightarrow$ `met=True`, $\text{cov}_M = 1.0 \ge 0.70 \Rightarrow \text{gate} = 1.0$). `P1` linked to `E3` (`0.75`).
  $$\text{Fit Score} = 1.0 \times \frac{(1.0 \cdot 2.0 \cdot 1.00) + (1.0 \cdot 1.0 \cdot 0.75)}{3.0} = \frac{2.75}{3.0} = \mathbf{0.916667} \text{ (Tier A)}$$
- **Candidate B (`C-0110`):** `M1` linked to `E3` (`0.75`) + `"about 1 year of experience with Python"` (`explicit_duration` returns `lower_bound_months=None`, `meets_minimum=False` $\Rightarrow$ `met=False`, $\text{cov}_M = 0.0 < 0.70 \Rightarrow \text{gate} = 0.50$). `P1` linked to `E3` (`0.75`).
  $$\text{Fit Score} = 0.50 \times \frac{(1.0 \cdot 2.0 \cdot 0.75) + (1.0 \cdot 1.0 \cdot 0.75)}{3.0} = 0.50 \times \frac{2.25}{3.0} = \mathbf{0.375000} \text{ (Tier C)}$$

---

## 5. Deployment Contradiction Resolution & Production-Readiness Verdict

- **DigitalOcean SSH vs. Oracle Cloud + Caddy:** Inspection of `.github/workflows/build.yml` (`deploy-droplet` job) and `deploy/oracle/{setup.sh,compose.yml,Caddyfile,ats-update.timer}` confirms these are **two separate, parallel deployment configurations**, not a contradiction:
  1. `build.yml` pushes multi-arch (`amd64`/`arm64`) images to GHCR and SSH-deploys `:edge` to a DigitalOcean droplet (`DROPLET_HOST`) on `main` merges.
  2. `deploy/oracle/` is a standalone, pull-based Oracle Cloud Always Free VM kit running Caddy HTTPS (`https://143.110.248.109.sslip.io/jobs`) that polls GHCR every 5 minutes via `ats-update.timer`.
- **Production-Readiness Verdict:** Calling the platform *"Production-Ready"* is **not defensible**. Due to unresolved pronoun/name/institution leakage, unpinned LLM sampling causing `-0.19` score swings, single-node SQLite locking, unimplemented `A6` JD-copy defense, static bearer tokens, and zero load/penetration/real-applicant testing, the accurate classification is:
  > **"Deployment-capable research prototype, not yet cleared for real-applicant production use pending resolution of identified fairness, privacy, and scoring-stability risks."**
