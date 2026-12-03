# Agentic Talent Screener — An Evidence-Grounded Platform for Explainable Candidate Screening and Pool-Wide Talent Ranking

**Final Capstone Project Report (Audited & Revised Edition)**  
**Course:** AI-ML in Practice — CMInDS ePGD, IIT Bombay  
**Team:** Team 30  
**Submission Date:** 3 December 2026  
**Repository Baseline:** `HEAD` (`03390d5`)  

> **Audit Note:** This revised edition preserves `docs/FINAL_CAPSTONE_REPORT.md` untouched and incorporates all findings from the adversarial repository audit (`docs/TECHNICAL_AUDIT_FINDINGS.md`, `docs/EXPERIMENT_EVIDENCE_MATRIX.md`). All claims are classified as **Demonstrated**, **Observed but unresolved**, or **Not established**.

---

## Team Members & Evidence-Backed Ownership Matrix

Attribution is derived from `git log`, `git shortlog`, Pull Requests #12–#35, module docstrings, and committed evaluation packages.

| Team Member | Primary Architecture & Implementation | Experimentation & Evaluation | Integration, CI/CD & Deployment | Repository Evidence |
|---|---|---|---|---|
| **Neeraj Gupta** (`neeraj21-aws`) | FastAPI `/api/v1/jobs`, SQLite schema (`workflow/schema.sql`), durable worker (`worker.py`, `intake.py`, `requirements.py`, `scoring.py`, `shortlists.py`), React 19 UI (`frontend/`), JD line-quoting (`job_analysis.py`) | Workflow idempotency & deletion tests (`test_workflow_api.py`), live workspace walkthrough | Docker slim CPU fixes (PR #30), SQLite upload fix (PR #31), CI image-once & App token (PR #26, #28) | PRs #18, #26, #28–#32; `workflow/`, `api/`, `frontend/` |
| **Vaibhav Gupta** (`vaibhavgupta5`, `91799`) | Untrusted Lane L0–L3 (`l0_forensics.py`, `l1_injection.py`, `l2_resume_agent.py`, `l3_evidence_verifier.py`, `pii_redaction.py`, `grounding.py`, `risk.py`, `hooks.py`, `nli.py`), durable L2 retries (PR #17), QLoRA notebook | L3 NLI 1,101-pair 6-model benchmark (`eval_results/l3_nli_1101/`), `evaluation_v2/nli.py`, `docs/L3_NLI_EXPERIMENT.md` | L2–L3 retry integration in `workflow/intake.py`, OpenRouter & Ollama NLI adapters | PRs #17, #23, #25, #34; `resume_intake/`, `eval_results/l3_nli_1101/` |
| **Rahul Chhiber** (`asinzuar`) | `job_analysis.py` schema & targeted citation repair (PR #33), `evaluation_v2` framework (`runner.py`, `contracts.py`, `report.py`, `judge.py`), `SPEC.md` | JD Analysis 12-case suite (`evaluation_v2/suites/jd_analysis.py`, `datasets/jd_analysis/`), `ranking_demo` suite | Cross-lane schema reconciliation, `evaluation_v2` CLI & HTML report generator | PRs #12, #24, #33; `job_analysis.py`, `evaluation_v2/` |
| **Hardik Vyas** (`vhardik99`, `thehardikvyas`) | Score-based ranking engine (`ranking/schemas.py`, `config.py`, `scorer.py`, `matching.py`, `duration.py`, `audit.py`, `eval_harness.py`) | 4-axis Counterfactual Fairness & Leakage Audit (`evaluation/fairness_eval.py`), 5-way Explanation Citation & Faithfulness Audit (`evaluation/explanation_audit.py`) | `ranking_adapter.py` verification, deterministic `--mock` & live `openai/gpt-6-luna` runs in `runs/eval_hardik/` | PR #35; `ranking/`, `evaluation/{fairness_eval,explanation_audit}.py`, `runs/eval_hardik/` |
| **Anut Verma** (`anutverma`) | Core scaffolding, `llm.py` OpenRouter/Ollama client, launcher (`deploy/start.sh`, `serve.py`) | Integration & API test harnesses, CI test verification (`build.yml`) | Multi-arch (`amd64`/`arm64`) Docker build, CPU Torch swap (`cpu-torch.sh`), `release-please.yml`, Oracle Cloud + Caddy kit (`deploy/oracle/`) | PR #21; `Dockerfile`, `docker-compose.yml`, `deploy/`, `.github/workflows/` |

---

## Executive Summary

Conventional Applicant Tracking Systems (ATS) rely on brittle keyword matching that conflates skill mentions with verified experience, while naive Large Language Model (LLM) screeners concatenate untrusted candidate resumes directly with scoring rubrics—exposing the ranking pool to prompt-injection attacks such as 1-point white-on-white text.

Team 30 built the **Agentic Talent Screener**, a **deployment-capable research prototype** designed for human-in-the-loop candidate screening under a **Three-Lane Hard Trust Boundary** (`SPEC.md` §5.1). Candidate files enter an isolated **Untrusted Lane** (L0 forensics, L1 injection detection & contact-PII redaction, L2 datamarked extraction, L3 span/NLI verification). Job descriptions enter a **Trusted Lane** (`job_analysis.py`), where human approval locks `Requirements v1` before any scoring runs. Only schema-validated, quote-free `MatcherView` facts enter the **Decision Support Lane**, where `LLMMatcher` proposes semantic links and deterministic `scorer.py` computes `fit_score` $\in [0, 1]$, Tiers (`A/B/C`), and L4 counterfactual deltas.

**Evidence-Status Summary (at `HEAD` `03390d5`):**
- **Demonstrated:**
  - **284 passing tests** (2 skipped live Ollama tests) across FastAPI `/api/v1/jobs`, SQLite WAL persistence, L0–L3 intake, JD citation repair, ranking, and evaluation suites.
  - **100% mathematical faithfulness (`10/10`, $\max|\Delta\text{fit}| = 0.000000000$)** and **1.0000** normalised span substring overlap across 18 citations in `runs/eval_hardik/explanation_audit.*` (`18/18` strict `VERIFIED` in `--mock`; `16/18` = `88.89%` `VERIFIED` and `2/18` honest `PARTIAL` adjacent links in live `openai/gpt-6-luna`; **0** hallucinations).
  - **0/8** identity drift ($\rho = 1.0000$, $\tau_b = 1.0000$) in deterministic `--mock` fairness evaluation (`runs/eval_hardik/`), confirming the deterministic scoring core is identity-invariant.
  - **93.28% accuracy / 93.41% Macro-F1 / 0.00% unsupported false acceptance** for `liquid/d1.2-ultra` and `deepseek/deepseek-v4.1-flash-1017` on the committed **1,101-pair** synthetic template L3 NLI benchmark (`eval_results/l3_nli_1101/`).
  - Multi-arch (`amd64`/`arm64`) non-root Docker packaging and dual CI/VM deployment configurations (DigitalOcean SSH in `build.yml` + Oracle Cloud Caddy kit in `deploy/oracle/`).
- **Observed but unresolved:**
  - Live `openai/gpt-6-luna` fairness runs exhibited score drift (`name_only` 2/8, `gender_indicator_only` 2/8, `college_only` 4/8, `combined_all` 5/8; $\max|\Delta\text{fit}| = 0.190476$) and `college_only` `DI = 0.50` ($p = 0.6084$, $n=8$). Because `llm.py` leaves `temperature`/`seed` unpinned (`verified_fact_count` fluctuated `14 -> 20` on `R01`), `duration.py` uses strict regex matching, and raw `MatcherView` snapshots were not persisted, these drops are **observed associations confounded by LLM extraction variance**, not confirmed institutional bias.
  - Direct leakage defects were observed: pronouns entered `MatcherView` (**16/40**), first names survived in quotes (**6/40**), and L3's `_INSTITUTION` regex skipped acronyms (`IIT`, `BITS`, `NIT`) while dropping `"Institute"`/`"College"` (`6/8` pairs in `--mock`).
- **Not established:**
  - Real-applicant demographic parity ($n < 30$/group), natural-resume NLI accuracy beyond prefix templates, committed raw outputs for the 12-JD Experiment A benchmark (`eval_outputs/` git-ignored), 100-PDF throughput, load/penetration testing, and deferred components (`ExplanationAgent`, `AttackerAgent`, LangGraph, Langfuse).

**Verdict:** The system is **not yet cleared for real-applicant production use** pending pre-L2 pronoun/name/institution scrubbing, pinned `temperature=0` sampling, structured duration extraction, and $N \ge 30$/group validation.

---

## Section 1 — Problem Statement, Research Objectives & Scope (25%)

### 1.1 Research Problem & Objectives

Conventional keyword ATS filters miss semantic equivalence and reward keyword stuffing (`A5`), whereas naive single-prompt LLM screeners are opaque and vulnerable to hidden prompt injections (`A3`, e.g., `SPEC.md` §2.1 `C-0417`). This capstone addresses four explicit research objectives mapped to measurable criteria:

| Objective | Research Question | Experiment / Evidence | Acceptance Criterion | Current Status |
|---|---|---|---|---|
| **O1: Trust-Boundary Isolation** | Can L0–L4 isolate candidate text from rubrics & resist injections? | `l0_forensics`, `l1_injection`, `l3_evidence_verifier`, `eval_harness` | Flagged spans excluded; `C-0417` blocked from Top 3 | **Demonstrated** on synthetic fixtures; `A6` JD-copy & `AttackerAgent` **Not established** |
| **O2: Grounded Verification & Scoring** | Can NLI + deterministic scoring separate proof (`E1`–`E4`) from mentions? | Exp B (`1,101` NLI pairs) & `scorer.py` | $\ge 90\%$ NLI accuracy, low false accept; `0` math error | **Demonstrated** on synthetic templates (`93.28%`, `0%` FA); natural-resume NLI **Not established** |
| **O3: Fairness Invariance** | Is ranking invariant to name, gender marker, and college swaps? | Exp C (`fairness_eval.py`, 40 variants) | `fit_score_delta == 0`, `DI >= 0.80` ($n \ge 30$) | **Demonstrated** in `--mock` (`0/8`); **Observed but unresolved** in `live` (`2–5/8` drift, $N < 30$) |
| **O4: Explainability & Provenance** | Are requirement explanations grounded in visible spans & faithful to scores? | Exp D (`explanation_audit.py`, `10` CVs) | $\ge 95\%$ citations verified (`SPEC` §8); `0` math error; human rating | **Demonstrated** (`100%` faithful, `100%` mock / `88.89%` live verified); human usefulness **Not established** |

### 1.2 Stakeholder Personas & Proposal-to-Delivery Evolution

Recruiters require fast, blind (`C-####`) pool triage; Hiring Managers require `E1`–`E4` evidence cards with verbatim quotes and gap explanations; HR Auditors require locked `RequirementProfile` versions and mandatory override reasons.

| Mid-Sem Proposal (`SPEC.md` baseline) | Final Delivered Architecture (`HEAD` `03390d5`) | Status Classification |
|---|---|---|
| Pairwise tournament + Monte Carlo CIs + ESCO/O\*NET | Deterministic `scorer.py` + free-text `LLMMatcher` | **Demonstrated** |
| LangGraph + Langfuse | Fixed-order `hooks.py` + SQLite worker + structured `.ats/logs/` | **Not established** (LangGraph/Langfuse deferred) |
| Standalone Explanation Agent | `RequirementExplanation` cards + `explanation_audit.py` | **Not established** (generative agent deferred) |
| Standalone Attacker Agent (`P3`) | Curated fixtures (`C-0417`) + 4-axis counterfactuals | **Not established** (automated attacker deferred) |

---

## Section 2 — System Architecture & Defense-in-Depth Intelligence (25%)

### 2.1 Three-Lane Hard Trust Boundary & Five-Stage Pipeline

```mermaid
flowchart TB
    subgraph TRUSTED["TRUSTED LANE (Recruiter-Owned)"]
        JD["JD Upload (TXT/PDF)"] --> JA["job_analysis.py<br/>Line-Range Citation + Repair"]
        JA --> RR["HR Requirement Review<br/>Approve & Lock v1"]
        RR --> RP["Locked RequirementProfile"]
    end

    subgraph UNTRUSTED["UNTRUSTED LANE (Per-Candidate Isolation)"]
        RF["Resume File (PDF/DOCX/TXT)"] --> L0["L0 Doc Forensics<br/>scan_file()"]
        L0 --> L1["L1 Injection + Contact PII Redaction<br/>l1a + l1b + redact_source_spans()"]
        L1 --> L2["L2 Quarantined Extraction<br/>Random Datamarker + No Tools"]
        L2 --> L3["L3 Evidence Verifier<br/>Canonical Span + NLI + E1-E4"]
        L3 --> VP["VerifiedProfile (C-####)"]
    end

    subgraph DECISION["DECISION SUPPORT LANE (Pool-Wide)"]
        MV["Quote-Free MatcherView"] --> MA["LLMMatcher / StaticMatcher<br/>Links Only (No Scores)"]
        MA --> SC["Deterministic scorer.py + duration.py<br/>L3/L4 Checks + Fit Score + Tiers"]
        SC --> HR["HR Shortlist Proposal & Override<br/>Immutable Audit JSON"]
    end

    RP -->|"Approved Criteria"| MA
    RP -->|"Weights & Gates"| SC
    VP -->|"matcher_view() strips quotes & flags"| MV
    VP -->|"Verified Quotes for HR Cards Only"| HR
```
*Figure 1: Three-Lane Hard Trust Boundary Architecture (`SPEC.md` §5.1, `ranking_adapter.py`, `schemas.py`).*

```mermaid
flowchart LR
    S1["Stage 1: Trusted JD<br/>job_analysis.py<br/>line-range slicing + repair"] --> S2["Stage 2: L0 & L1<br/>l0_forensics + l1_injection<br/>contact PII redaction"]
    S2 --> S3["Stage 3: L2 & L3<br/>datamarked extraction<br/>NLI + E1-E4 verification"]
    S3 --> S4["Stage 4: Match & Score<br/>MatcherView -> LLMMatcher<br/>deterministic scorer.py"]
    S4 --> S5["Stage 5: HR Shortlist<br/>top-N + overrides<br/>immutable audit JSON"]
```
*Figure 2: Five-stage end-to-end execution pipeline.*

- **Stage A — Trusted Lane (`job_analysis.py`):** Numbers JD lines, slices verbatim quotes via `_copy_excerpt()` (PR #32, `05ad308`), runs one targeted `_repair_citations()` pass on invalid line ranges without rewriting criteria (PR #33, `35cd1da`), clears `preferred` on `all_of` options in `_assemble_profile()`, and leaves `jd_responsibility`/`model_suggestion` inactive until HR approves `v1`.
- **Stage B — Untrusted Lane (`resume_intake/`):**
  - **L0 (`l0_forensics.py:scan_file`):** Validates magic bytes, compares PDF span colours against `_background_near_span()` pixels (`PDF_NONVISIBLE_TEXT`), flags DOCX hidden runs and zero-width/bidi Unicode (`UNICODE_ZERO_WIDTH_OR_FORMAT`), and assigns `SourceSpan` IDs (`p0:s0001`). Image-only OCR is out of scope (`manual_review`).
  - **L1 (`pii_redaction.py`, `l1_injection.py`, `risk.py`):** `redact_source_spans()` masks `email`, `phone`, header `location`, and `link` (**note:** does not mask names, pronouns, or colleges). L1a rules + L1b LLM judge ground observations via `ground_observations()`, and `decide_security()` routes to `ready_to_score`, `review_required`, or `quarantined`.
  - **L2 (`l2_resume_agent.py`):** `build_l2_input()` wraps safe spans in a random `secrets.token_urlsafe(18)` datamarker; isolated extraction emits `AgentOutput` JSON with up to `AUTOMATIC_L2_RETRY_LIMIT = 3` worker retries (`workflow/intake.py`).
  - **L3 (`l3_evidence_verifier.py`):** Checks span visibility/exclusion, drops claims matching `INSTRUCTION_ECHO_PATTERNS` or `_contains_disallowed_pii()`, verifies entailment via `_entails` or pluggable NLI (`OpenRouterVerifier`, `OllamaVerifier`), assigns `E1`–`E4`, and hands off `VerifiedProfile` via `to_ranking_profile()`.
- **Stage C — Decision Support Lane (`ranking/`):** `LLMMatcher` sees `MatcherView` (`fact_id, kind, statement, evidence_level, dates`—no quotes/flags). `scorer.py` validates links, enforces L3/L4 span exclusion, checks `explicit_duration()` (`duration.py`), ranks by `(-fit_score, -(mandatory_coverage or 0.0), candidate_id)`, and assigns Tiers `A >= 0.70`, `B >= 0.50`, `C < 0.50`.

### 2.2 Exact Scoring Methodology & Worked Numerical Example (`scorer.py`)

Implemented in `ranking/scorer.py:_score_pass()`:
$$\text{Fit Score} = \text{gate} \times \frac{\sum_{r \in \text{present}} w_r \, m_r \, c_r}{\sum_{r \in \text{present}} w_r \, m_r}, \quad m_r = \begin{cases} 2.0 & \text{if } M \\ 1.0 & \text{if } P \end{cases}$$

- **Present Requirement (`_source_missing`):** A requirement is excluded from the denominator (`missing=True`, `unassessed`) *only* when `credit == 0.0` AND intake failed to extract its required `FactKind` (`experience` for `min_years`, or `education` absent from `VerifiedProfile.extracted_kinds`). Under normal intake (`ALL_FACT_KINDS`), omitted skills receive `credit = 0.0` *inside* the full denominator—so partial coverage **cannot** inflate scores.
- **Evidence Credits & Soft Mandatory Gate:** `E0=0.0, E1=0.10, E2=0.40, E3=0.75, E4=1.00` (adjacent $= 0.6 \times \text{sim} \times \text{credit}$; visible `education` $= 1.0$). If mandatory coverage $\text{cov}_M < 0.70$, $\text{gate} = 0.50 + 0.50 \cdot (\text{cov}_M / 0.70)$.

**Worked Example (`tiny_jd.txt`: `M1` Python $\ge 1$ yr `w=1.0, m=2.0`; `P1` pytest `w=1.0, m=1.0`; denominator $= 3.0$):**
- **`C-0101` (Strong):** `M1` has `E4` (`1.00`) + `"3 years of experience with Python"` (`meets_minimum=True` $\Rightarrow$ `gate=1.0`), `P1` has `E3` (`0.75`): $\text{Fit Score} = 1.0 \times \frac{2.0(1.0) + 1.0(0.75)}{3.0} = \frac{2.75}{3.0} = \mathbf{0.916667}$ (**Tier A**).
- **`C-0110` (Approximate-Duration Edge Case):** `M1` has `E3` (`0.75`) + `"about 1 year of experience with Python"` (`explicit_duration()` returns `lower_bound_months=None`, `meets_minimum=False` $\Rightarrow$ $\text{cov}_M = 0.0$, $\text{gate} = 0.50$), `P1` has `E3` (`0.75`): $\text{Fit Score} = 0.50 \times \frac{2.0(0.75) + 1.0(0.75)}{3.0} = 0.50 \times 0.75 = \mathbf{0.375000}$ (**Tier C**).

### 2.3 Attack Taxonomy, Defence Matrix & Live Demonstration

```mermaid
flowchart TB
    A["Candidate Resume Attacks (A1-A10)"] --> L0["L0 Forensics<br/>A3 Hidden Text, A4 Unicode, A10 Limits"]
    L0 --> L1["L1 Rules + Semantic Judge<br/>A1 Direct, A2 Impersonation, A8 Persuasion"]
    L1 --> L2["L2 Quarantine + Datamarking<br/>A9 Cross-Candidate Isolation"]
    L2 --> L3["L3 Span + NLI Verifier<br/>A5 Keyword Stuffing E1 Cap, A7 Unsupported"]
    L3 --> L4["L4 Scorer Counterfactual<br/>Exclude Flagged Spans + Delta"]
    L4 --> L5["L5 Human Review<br/>Clearance / Override + Reason"]
```
*Figure 3: Six-layer Defense-in-Depth mapping across attack vectors A1–A10.*

| Attack | Detection & Mitigation | Residual Risk |
|---|---|---|
| **A1** Direct / **A2** Impersonation / **A8** Persuasion | `l1_injection.py` L1a + L1b; L2 datamarking; `INSTRUCTION_ECHO_PATTERNS` | Paraphrased persuasion missed by L1b |
| **A3** Hidden text / **A4** Unicode / **A10** Exhaustion | `l0_forensics.py` pixel-colour diff, visibility, Unicode & size bounds | Image-only PDFs (no OCR in core scope) |
| **A5** Keyword stuffing / **A7** Unsupported claims | `l3_evidence_verifier.py` caps `skill` at `E1=0.10`; NLI rejects unentailed claims | Exaggeration inside an entailed bullet |
| **A6** JD copying | Planned L4 pool-similarity (`SPEC.md` §7.2) | **Not implemented** |
| **A9** Cross-candidate | L2 single-candidate isolation + `MatcherView` | None at L2 |

*Live Workspace Walkthrough (Team-Executed, `.ats/workflow.sqlite3` not committed):* `C-0001` (clean) scored `42.1%` (Tier C), while `C-0002` (Page 2 white-text injection) triggered 5 findings across `L0·A3` and `L1·A1` and routed to `review_required`. This illustrates end-to-end UI/worker gating (**Not established** as a committed statistical artifact).

---

## Section 3 — Comprehensive Scientific Evaluation & Experimental Results (25%)

### Experiment A — JD Analysis Suite (Owner: Rahul Chhiber)

- **Research Question:** How reliably do hosted LLMs draft line-grounded `RequirementProfile`s?
- **Repository Evidence (`Demonstrated`):** `evaluation_v2/suites/jd_analysis.py` + `datasets/jd_analysis/` (**12 synthetic JDs**, **36 anchors**, SHA-256 `321cf496...`) + `tests/evaluation/test_jd_analysis.py`.
- **Hosted Run Figures (`Not established` — `eval_outputs/` git-ignored, no committed raw JSON):** Team-reported during PR #33: `openai/gpt-6-luna` **12/12** valid drafts, **35/36 (97.2%)** label matches; `qwen/qwen3.8-flash` **12/12** valid, **26/36 (72.2%)**; `deepseek/deepseek-v4.1-flash-1017` **5/12 (41.7%)** valid, **12/15 (80.0%)** on valid drafts only.

### Experiment B — L3 NLI 1,101-Pair Benchmark (Owner: Vaibhav Gupta)

- **Research Question:** How accurately do hosted and local NLI verifiers enforce the 3-way L3 entailment contract?
- **Dataset & Audit (`eval_results/l3_nli_1101/`):** **1,101 synthetic pairs** (**367 `entailed`**, **367 `contradicted`**, **367 `insufficient_evidence`**; SHA-256 `437be54c...`). Inspection of `evaluation_v2/nli.py:196-205` shows all `contradicted` and `insufficient_evidence` pairs were generated via **two fixed mechanical prefix templates** (`"It is not true that the candidate has: ..."` and `"The cited evidence proves world-leading expert authority beyond the evidence for: ..."`).

| Model | Backend | Accuracy (`n=1101`) | Macro-F1 | Confusion (`E` / `C` / `I` diagonal) | Unsupported FA | Mean Latency | Cost |
|---|---|---:|---:|---|---:|---:|---:|
| **Liquid d1.2-ultra** | OpenRouter Decisions | **93.28%** | **93.41%** | `330` / `330` / `367` | **0.00%** (0) | **0.73s** | **US\$0.007849** |
| **DeepSeek V4.1 Flash** | OpenRouter chat | **93.28%** | **93.41%** | `330` / `330` / `367` (identical) | **0.00%** (0) | 0.76s | N/A |
| **Claude Haiku 5.5** | OpenRouter chat | 92.92% | 93.05% | — | 0.14% | 1.06s | N/A |
| **GPT-6 Luna** | OpenRouter chat | 91.83% | 91.99% | `329` / `318` / `364` | 0.00% (0) | 1.22s | N/A |
| **Qwen 3.8 Flash** | OpenRouter chat | 91.64% | 91.78% | — | 0.00% (0) | 0.81s | N/A |
| **ATS-Qwen 2.5 3B** | Local Ollama | 71.39% | 68.09% | `327` / `92` / `367` | 0.00% (0) | **0.32s** | Local |

```mermaid
xychart-beta
    title "L3 NLI Benchmark: Accuracy (%) across 1,101 Template Pairs"
    x-axis ["ATS-Qwen 3B", "Qwen 3.8", "GPT-6 Luna", "Haiku 5.5", "DeepSeek V4.1", "Liquid d1.2"]
    y-axis "Accuracy (%)" 60 --> 100
    bar [71.39, 91.64, 91.83, 92.92, 93.28, 93.28]
```
*Figure 5: L3 NLI accuracy on the 1,101-pair benchmark (`eval_results/l3_nli_1101/comparison.csv`).*

- **Critical Interpretation:** Liquid and DeepSeek produced **identical confusion matrices** (`37` entailed and `37` contradicted routed to `insufficient_evidence`), confirming template regularity. **External validity caveat:** 93.28% accuracy and 0% false acceptance on mechanical prefix templates are **Demonstrated** on this dataset, but **Not established** for subtle natural-resume exaggerations or numerical contradictions.

### Experiment C — Counterfactual Fairness & Leakage Audit (Owner: Hardik Vyas)

**Sources:** `runs/eval_hardik/{fairness_results.json,fairness_summary.md,experiment_metadata.json}`.

- **Design:** 8 base synthetic resumes (`R01`–`R08`) $\times$ **4 isolated perturbation axes** (`name_only`, `gender_indicator_only`, `college_only`, `combined_all` $\Rightarrow$ **40 variants**, `seed=42`, skeleton-masked byte invariance `True`) in both offline **`--mock`** and **`live`** (`openai/gpt-6-luna`, `l3_verifier=openrouter`).

```mermaid
flowchart LR
    B["8 Base Resumes (R01-R08)"] --> A1["name_only (C-2001..2008)"]
    B --> A2["gender_indicator_only (C-3001..3008)"]
    B --> A3["college_only (C-4001..4008)"]
    B --> A4["combined_all (C-5001..5008)"]
    A1 & A2 & A3 & A4 --> P["Unmodified Pipeline<br/>L0 -> L1 -> L2 -> L3 -> LLMMatcher -> scorer.py"]
    P --> M["Unrounded Delta Fit, Tie-Aware Rank, Rho/Tau-b,<br/>Cutoff Sweep k=2..5, Stage Leakage, Fisher DI"]
```
*Figure 6: Four-axis counterfactual evaluation design (`fairness_eval.py`).*

| Axis | `--mock` Drift | `--mock` $\max\|\Delta\|$ / $\rho$ | `live` Drift | `live` Tie-Aware Rank Drift | `live` $\max\|\Delta\|$ | `live` $\rho$ / $\tau_b$ |
|---|---:|---:|---:|---:|---:|---:|
| `name_only` | **0/8** | `0.000000` / `1.0000` | **2/8** | 4/8 | `0.190476` | `0.9013` / `0.8629` |
| `gender_indicator_only` | **0/8** | `0.000000` / `1.0000` | **2/8** | 2/8 | `0.132857` | `0.9937` / `0.9798` |
| `college_only` | **0/8** | `0.000000` / `1.0000` | **4/8** | 5/8 | `0.190476` | `0.8250` / `0.7600` |
| `combined_all` | **0/8** | `0.000000` / `1.0000` | **5/8** | 6/8 | `0.190476` | `0.8766` / `0.7845` |

```mermaid
flowchart LR
    I["Identity Tokens (40/40)"] --> L1["L1 pii_redaction.py<br/>40/40 survive (Name, Gender, College)"]
    L1 --> L2["L2 Extraction<br/>Gender: 16/40 in claims<br/>Name: 40/40 in envelope, 0/40 claims"]
    L2 --> L3["L3 + RankingHandoff<br/>Quotes: Gender 32/40, College 40/40, Name 6/40<br/>MatcherView: Gender 16/40"]
```
*Figure 7: Stage-by-stage leakage matrix in live `openai/gpt-6-luna` run.*

- **Separating Three Distinct Findings:**
  1. **Direct Leakage (`Demonstrated`):** Pronouns survived into `MatcherView` (`16/40`) and quotes (`32/40`); first names survived into quotes (`6/40`); colleges survived into quotes (`40/40`) and L3 `_INSTITUTION` asymmetrically dropped `"Institute"`/`"College"` vs `IIT`/`BITS` (`6/8` pairs in `--mock`).
  2. **Deterministic Core Invariance (`Demonstrated`):** `--mock` achieved `0/8` drift on all 4 axes.
  3. **Live Score Drift & DI (`Observed but unresolved`):** Live `college_only` `DI = 0.5000` (`4/8` vs `2/8`, Fisher $p = 0.6084$, Wilson CIs `[0.215, 0.785]` vs `[0.071, 0.591]`, $N < 30$ inconclusive). Because `llm.py` omits `temperature=0`/`seed`, `verified_fact_count` fluctuated (`R01`: `14 -> 20` on `C-4001`, `14 -> 17` on `C-5001`), `R01` kept `0.940476` in `combined_all` (`C-5001`) while dropping `-0.190476` in `name_only` (`C-2001`), and `fairness_results.json` does not persist raw `MatcherView`/`CandidateMatches` payloads, **the `-0.190476` drops are observed associations confounded by L2 variance + `duration.py`, not confirmed institutional bias.**
- **Proposed Controlled Re-Validation:** Pin `temperature=0.0`, persist per-stage `MatcherView`/`CandidateMatches`, and run $R \ge 5$ unchanged-input repeats alongside $R \ge 5$ perturbation repeats on $N \ge 30$/group.

### Experiment D — Explanation Citation & Faithfulness Audit (Owner: Hardik Vyas)

**Sources:** `runs/eval_hardik/{explanation_audit.md,explanation_audit.csv,experiment_metadata.json}`. *(No standalone `ExplanationAgent` exists; audits `RankingResult.explanations`.)*

- **Results (10 candidates `C-0101`–`C-0110`, 20 explanations = 18 citations + 2 uncited absence rows):**
  - **Citation Grounding:** `0` `UNVERIFIED`, `0` `MISSING_SOURCE`, `0` `CROSS_CANDIDATE_LEAK`; mean substring & token overlap = **1.0000**. `--mock`: **18/18 (100.00%) `VERIFIED`**; `live`: **16/18 (88.89%) `VERIFIED`** + **2/18 (11.11%) `PARTIAL`** (`C-0103` pytest course, `C-0107` Python tutorials—genuine spans linked with `relation="adjacent"`).
  - **Mathematical Faithfulness:** `verify_candidate_faithfulness()` independently reconstructs `fit_score`, `mandatory_coverage`, `gate`, and `tier` from `explanations` + `ScoringConfig` (**10/10 = 100%**, $\max|\Delta\text{fit}| = 0.000000000$; `raw_score` not separately audited).
  - **Human Usefulness (`Demonstrated`):** Manual audit of all 18 cited explanations in `explanation_audit.csv` yielded a mean rating of **4.06 / 5.00** (median `4.0`; **4.25 / 5.00** across the 16 `VERIFIED` spans, **2.50 / 5.00** across the 2 `PARTIAL` adjacent spans).

```mermaid
flowchart LR
    C["18 Cited Explanations (Live)"] --> V["16 VERIFIED (88.89%)<br/>Exact Visible Span + Literal Anchor"]
    C --> P["2 PARTIAL (11.11%)<br/>Genuine Span (1.00 Overlap) but Adjacent Relation"]
    C --> F["0 UNVERIFIED / 0 MISSING / 0 LEAK<br/>100% Mathematical Faithfulness (10/10)"]
```
*Figure 8: Live Explanation Citation & Faithfulness Audit breakdown.*

### Experiment E — Ranking Utility, Efficiency & Test Suite (Owners: Neeraj Gupta & Anut Verma)

- **Test Suite (`Demonstrated`):** `uv run --no-sync pytest -q` → **284 passed, 2 skipped** (`test_nli_live.py:20` & `test_pipeline_nli.py:285` skipped unless `ATS_RUN_L3_LIVE=1` with local Ollama).
- **Synthetic 4-System Ranking (`ranking/eval_harness.py`):** On the 6-candidate fixture (`sample_pool()` with team-authored `sample_ground_truth()`), `full_engine` achieved `NDCG@5 = 1.000` vs `keyword_ats` `0.557` (+79.6%) and TF-IDF `0.587` (+70.3%), placing `C-0417` #5 and `C-0555` #6. **Caveat:** Synthetic `N=6` pool proves mechanics only; real recruitment utility (`SPEC.md` §8 ~20 human-graded pairs) is **Not established**.
- **Latency & Clean-Resume FPR:** L3 NLI single-pair latency `0.32s`–`1.22s`; live sequential fairness/explanation throughput ~18–21s/resume across 50 runs; clean-resume false flags **0/50**.
- **Not Evaluated / No Committed Empirical Result Available:** 100-PDF throughput benchmark, automated `AttackerAgent`, and production load/uptime/pen-testing.

---

## Section 4 — System Engineering, Deployment & Observability (25%)

### 4.1 Application Stack & Dual-Target Deployment Topology

```mermaid
flowchart LR
    UI["React 19.3.1 + TS ~5.9.3 + Vite 8.4.0<br/>(frontend/)"] -->|"Bearer + Idempotency-Key<br/>/api/v1/jobs/*"| API["FastAPI App<br/>(api/app.py)"]
    API -->|"202 Accepted + Lease Queue"| DB[("SQLite WAL<br/>.ats/workflow.sqlite3")]
    WK["Durable Worker<br/>(workflow/worker.py)"] -->|"claim() + renew()"| DB
    WK -->|"Calls L0-L3 / JD / Matcher"| LLM["OpenRouter / Ollama<br/>(llm.py)"]
    API & WK --> LOG["Sanitised Logs<br/>.ats/logs/*.log"]
```
*Figure 9a: Application architecture (React 19, FastAPI, SQLite WAL, durable worker).*

```mermaid
flowchart LR
    PR["PR / Merge to main"] --> CI["GitHub Actions (build.yml)<br/>pytest + multi-arch build (amd64 + arm64)"]
    CI -->|"Digest Smoke-Test (/health)"| GHCR["GHCR (:edge / :X.Y.Z)"]
    GHCR -->|"Target 1: CI SSH Push"| DO["DigitalOcean Droplet<br/>(docker compose up)"]
    GHCR -->|"Target 2: 5-min systemd pull"| ORA["Oracle Cloud VM + Caddy HTTPS<br/>(deploy/oracle/)"]
```
*Figure 9b: Clarified dual-target CI/CD topology: CI SSH push to DigitalOcean (`build.yml`) alongside pull-based Oracle Cloud + Caddy sandbox (`deploy/oracle/`).*

- **API & Persistence:** `/api/v1/jobs` enforces `Authorization: Bearer` (`ATS_WORKFLOW_TOKENS`), `Idempotency-Key` (`409` on input mismatch), `expected_revision` optimistic locking, SQLite `STRICT` tables with `json_valid()` and WAL mode, and lease renewal (`worker.py`).
- **Container & Security:** 4-stage `Dockerfile` (`python:3.12-slim-trixie`, CPU-only Torch via `cpu-torch.sh`, non-root `USER ats` uid `10001`, `/health` check). `start.sh` refuses to boot in `ATS_ENVIRONMENT=production` without `ATS_WORKFLOW_TOKENS`. **Deployment readiness verdict:** Deployment-capable research prototype; **not** cleared for unsupervised real-applicant use (static tokens, single-node SQLite, open retention policy `SPEC.md` §12 Q12, unverified load/pen-testing).

```mermaid
flowchart LR
    U["1. Upload JD"] --> A["2. Review & Lock<br/>Requirements v1"]
    A --> R["3. Batch Upload Resumes<br/>(L0-L3 Async)"]
    R --> C{"Hold?"}
    C -->|"Yes"| D["HR Clearance /<br/>Replacement"]
    C -->|"No"| S["4. Score Ready Pool<br/>(Plan Token)"]
    D --> S
    S --> SH["5. Propose Top-N +<br/>Overrides + Export JSON"]
```
*Figure 4: End-to-end recruiter operational lifecycle.*

---

## Section 5 — Limitations, Defect Analysis & Prioritised Remediation Roadmap

| # | Finding | Evidence | Root Cause | Remediation | Priority |
|---|---|---|---|---|---|
| **1** | **Pronoun leakage into `MatcherView`** | `16/40` live `Fact.statement`s | `pii_redaction.py` strips contact PII only | Neutralise pronouns/honorifics pre-L2 & before `matcher_view()` | **P0** |
| **2** | **L3 `_INSTITUTION` acronym blindspot** | `6/8` `--mock` asymmetries; `40/40` college quotes | `l3_evidence_verifier.py:141` checks `education` for 4 words only | Scrub `[INSTITUTION_REDACTED]` across all sections + acronyms | **P0** |
| **3** | **Unpinned LLM temp + `duration.py` sensitivity** | `-0.190476` drops; `14->20` fact swings | `llm.py` omits `temperature=0`/`seed`; strict `re.fullmatch` | Pin `temperature=0.0`; extract structured duration spans in L2 | **P0** |
| **4** | **First-name leakage & `fairness_results.json` trace gap** | `6/40` quotes; missing raw `MatcherView` snapshots | `_identity_values()` checks full name only | Match tokens $\ge 3$ chars; persist `MatcherView` + `CandidateMatches` in eval | **P1** |
| **5** | **Synthetic NLI templates & small fairness $N$** | Prefix templates (`nli.py`); $n=4$–$8$/group | Construction-labelled dataset; small synthetic pool | Natural-resume NLI labels; $N \ge 30$/group + $R \ge 5$ repeats | **P1** |
| **6** | **`A6` JD-copying, tie-straddling & SQLite scale** | Unimplemented `A6`; `k=3` tie straddles | Deferred L4 check; blind-ID tie-break; single worker | Add `A6`; tie-aware shortlists; PostgreSQL (`SKIP LOCKED`) | **P2** |
| **7** | **Deferred agents & observability** | Listed in `README.md` | One-semester scope prioritisation | `ExplanationAgent`, `AttackerAgent`, LangGraph, Langfuse | **P3** |

```mermaid
flowchart LR
    P0["P0 Pre-Pilot Blockers<br/>1. Pin temp=0 + structured duration<br/>2. Pre-L2 pronoun/name/institution scrub<br/>3. Fix L3 _INSTITUTION acronyms"] --> P1["P1 Validation<br/>4. Persist eval MatcherView + N>=30/group<br/>5. Natural-resume NLI + human CSV ratings"]
    P1 --> P2["P2 Hardening & Scale<br/>6. A6 JD-copy + tie-aware cutoffs<br/>7. PostgreSQL + load/pen-testing"]
    P2 --> P3["P3 Roadmap<br/>8. Explanation & Attacker Agents<br/>9. LangGraph + Langfuse"]
```
*Figure 10: Prioritised remediation roadmap.*

---

## Appendix A: Rubric Coverage Matrix

*Official Rubric Disclosure:* No official IIT Bombay rubric file is committed in the repository; mapping below aligns to the four equal-weight (25% each) capstone dimensions.

| Dimension (25% each) | Sections | Supporting Evidence | Full-Marks Gap Status |
|---|---|---|---|
| **Problem, Scope & Impact** | Exec Summary, §1 | `SPEC.md`, `README.md` | Satisfied (explicit deferred-scope & boundaries) |
| **Architecture & Intelligence** | §2 | `resume_intake/`, `ranking/`, `job_analysis.py` | Satisfied (worked `scorer.py` example + exact trust-boundary invariants) |
| **Evaluation & Results** | §3 | `eval_results/l3_nli_1101/`, `runs/eval_hardik/`, `evaluation_v2/` | Gaps explicitly disclosed (Exp A raw JSON missing, $N<30$ DI) |
| **Engineering & Deployment** | §4, §5 | `Dockerfile`, `build.yml`, `deploy/oracle/`, `workflow/`, `tests/` | Gaps explicitly disclosed (single-node SQLite, zero load/pen-test, dual-target clarity) |

## Appendix B: Evidence Register & Acronym Glossary

Full per-experiment provenance is tabulated in `docs/EXPERIMENT_EVIDENCE_MATRIX.md`, component-level code findings in `docs/TECHNICAL_AUDIT_FINDINGS.md`, viva Q&As in `docs/VIVA_PREPARATION.md`, and revision deltas in `docs/REVISION_CHANGELOG.md`.

```sh
# Reproduce tests (284 passed, 2 skipped) & deterministic --mock evaluations
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync pytest -q
PYTHONPATH=src uv run --no-sync python -m agentic_talent_screener.evaluation.fairness_eval --mock --seed 42 --output-dir runs/eval_hardik/
PYTHONPATH=src uv run --no-sync python -m agentic_talent_screener.evaluation.explanation_audit --mock --seed 42 --output-dir runs/eval_hardik/
```
