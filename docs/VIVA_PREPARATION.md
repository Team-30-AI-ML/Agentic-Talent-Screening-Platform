# Viva Preparation — Challenging Examiner Q&A (Team 30)

**Baseline:** `HEAD` (`03390d5`) | **Format:** 20 adversarial examiner questions with technically precise, implementation-grounded answers and follow-up probes.

---

### Q1. Your live fairness run shows `college_only` caused 4/8 score drifts (up to `-0.190476`) and `DI = 0.50`. Did you prove the system is biased against Tier-3 colleges?
- **Answer:** No—claiming confirmed institutional bias would overstate our evidence. Three confounders prevent causal attribution: (1) `llm.py:chat_json()` leaves `temperature` and `seed` unpinned, causing `verified_fact_count` to fluctuate (`R01`: `14 → 20` facts on `C-4001`, `14 → 17` on `C-5001`), (2) `duration.py:explicit_duration()` uses a strict `re.fullmatch` that triggers the `0.50` mandatory gate (`0.940476 → 0.750000 = -0.190476`) whenever L2 paraphrases `"3 years of experience with Python"`, and (3) `R01` kept `0.940476` in `combined_all` (`C-5001`, also `Lakeview Technical Campus`) while dropping in `name_only` (`C-2001`, still `IIT Bombay`). On $N=16$, `DI = 0.50` has Fisher two-sided $p = 0.6084$. It is an **observed association** requiring `temperature=0` repeated trials on $N \ge 30$/group.
- **Follow-up:** *Why can't you trace `C-4001`'s exact `MatcherView` → `OptionMatch` delta from `fairness_results.json`?*  
  Because `fairness_results.json` records `leakage_diagnostics` and aggregate pair metrics without persisting intermediate `AgentOutput` / `CandidateMatches` payloads; persisting those snapshots is part of our proposed Phase 2 audit upgrade.

### Q2. Why did `16/40` live resumes leak pronouns into `MatcherView` if you claim a "Hard Trust Boundary"?
- **Answer:** The trust boundary isolates *raw files, tools, peer resumes, and rubrics* from L2, and strips `Span.quote` and `SecurityFlag` via `VerifiedProfile.matcher_view()`. However, `pii_redaction.py` only redacts `email`, `phone`, header `location`, and `link`—neither L1 nor L3 scrubs third-person pronouns (`he`/`she`/`his`/`her`). Whenever L2 includes a pronoun in `Fact.statement`, it crosses into `MatcherView`. We report this openly as a **P0 defect**.
- **Follow-up:** *If `college` was `0/40` in `MatcherView`, why did `college_only` still drift?*  
  Because `40/40` college names survived L1 into **L2's prompt** (and `40/40` into verified quotes), conditioning L2's stochastic extraction phrasing before `MatcherView` was built.

### Q3. Explain the exact `_INSTITUTION` regex bug in `l3_evidence_verifier.py`—why does it treat `IIT Bombay` differently from `Sunrise Institute of Engineering`?
- **Answer:** At `l3_evidence_verifier.py:141`, `_INSTITUTION = re.compile(r"\b(?:university|college|institute|school)\b", re.I)` is only checked when `claim.kind == "education"`. Acronyms (`IIT`, `BITS`, `NIT`, `IIIT`) and `"Technical Campus"` do not match, nor do college mentions in `project` or `experience` claims. In `--mock`, this caused `6/8` asymmetric PII-drop pairs (`CLAIM_PII_REDACTED` on `"Institute"`/`"College"` twins while retaining acronym twins). The fix is replacing institution substrings with `[INSTITUTION_REDACTED]` across all fact kinds rather than deleting degree facts.

### Q4. In Experiment B (`eval_results/l3_nli_1101/`), `liquid/d1.2-ultra` and `deepseek/deepseek-v4.1-flash-1017` both hit `93.28%` accuracy and `0%` false acceptance. Doesn't that prove L3 NLI is production-safe?
- **Answer:** No. Inspecting `evaluation_v2/nli.py:196-205` and `synthetic_nli_benchmark.csv` shows all `1,101` pairs (`367 × 3`) were derived from 367 literal positives using **two fixed mechanical templates**: `"It is not true that the candidate has: ..."` (`contradicted`) and `"The cited evidence proves world-leading expert authority beyond the evidence for: ..."` (`insufficient_evidence`). That explains why Liquid and DeepSeek produced **identical confusion matrices** (`330/0/37`, `0/330/37`, `0/0/367`). High accuracy on prefix templates does not establish robustness to natural-resume paraphrases or subtle numeric exaggerations.
- **Follow-up:** *Why did local `ats-l3-qwen2.5-3b` score only `71.39%`?*  
  It predicted `275/367` `contradicted` pairs as `insufficient_evidence` (`25.07%` contradicted recall), though it still maintained `0.00%` unsupported false acceptance because neither class was predicted as `entailed`.

### Q5. In `scorer.py`, how can missing requirements affect the denominator, and can a candidate game partial coverage to inflate their score?
- **Answer:** In `scorer.py:_score_pass()`, a requirement is excluded from the denominator (`missing=True`, listed in `unassessed`) **only** when `credit == 0.0` AND intake did not extract that `FactKind` (`experience` for `min_years`, or `education` missing from `VerifiedProfile.extracted_kinds`). When intake extracts all 5 kinds (`ALL_FACT_KINDS`), a missing skill gets `credit = 0.0` *inside* the full denominator. Furthermore, missing a Mandatory requirement drops `mandatory_coverage` below `0.70`, triggering the soft gate $\text{gate} = 0.50 + 0.50 \cdot (\text{cov}_M / 0.70)$.
- **Follow-up:** *Walk through `C-0101` (`0.916667`) vs `C-0110` (`0.375000`) on `tiny_jd.txt`.*  
  Denominator $= 2(1.0) + 1(1.0) = 3.0$. `C-0101` has `M1=E4 (1.0)`, `P1=E3 (0.75)`, `3 yrs >= 1` (`gate=1.0`) $\Rightarrow 2.75/3.0 = 0.916667$. `C-0110` has `M1=E3 (0.75)`, `P1=E3 (0.75)`, but `"about 1 year"` fails `explicit_duration()`, giving `cov_M = 0.0`, `gate = 0.50` $\Rightarrow 0.50 \times (2.25/3.0) = 0.375000$.

### Q6. Does `explanation_audit.py`'s `100%` mathematical faithfulness prove your explanations are *useful* to recruiters?
- **Answer:** No. Mathematical faithfulness (`verify_candidate_faithfulness()`) proves zero discrepancy (`0.000000000`) between `RankingResult.explanations` and `fit_score`/`tier`/`gate` by independently recomputing the scoring equations from `ScoringConfig` and `RequirementProfile`. It does **not** measure semantic truth, completeness, or human usefulness—`usefulness_rating_1_to_5` in `runs/eval_hardik/explanation_audit.csv` is still empty (human evaluation pending).

### Q7. Why did `explanation_audit.py` mark `2/18` live citations as `span_verified=false` (`88.89%`) even though diagnostic substring coverage was `1.0000`?
- **Answer:** Those 2 cases (`C-0103`: `"Introductory pytest course completion"`, `C-0107`: `"Studied Python through online tutorials."`) were genuinely present on the resumes (`1.0000` overlap, `0` hallucinations), but `LLMMatcher` tagged them `relation="adjacent"` rather than `equivalent`. Our strict non-semantic verifier classifies `adjacent` links as `PARTIAL` (`span_verified=false`) so recruiters know the evidence is indirect.

### Q8. Your `eval_harness.py` reports `NDCG@5 = 1.000` vs Keyword ATS `0.557` and TF-IDF `0.587`. Doesn't `1.000` look overfitted?
- **Answer:** Yes—because `eval_harness.py` evaluates a **6-candidate synthetic fixture** (`sample_pool()`) with hand-assigned `sample_ground_truth()` authored by the same team (`C-0932: 5.0` down to `C-0555: 0.5`). It proves the ranking mechanics punish `C-0417` (injected) and `C-0555` (keyword stuffer) relative to baselines, **not** real-world recruitment accuracy (SPEC §8's ~20 human-graded JD–resume pairs remain uncollected).

### Q9. Your original report called this a "Production-Ready Application." Why is that claim false?
- **Answer:** Because we have (1) unresolved P0 fairness/privacy defects (`16/40` pronoun leakage, `_INSTITUTION` regex gap, unpinned LLM sampling causing `-0.19` swings), (2) static bearer-token auth without OIDC/RBAC or retention/deletion policies (`SPEC.md` §12 Q12), (3) single-node SQLite concurrency, (4) unimplemented `A6` JD-copying defense, and (5) zero load, uptime, penetration, or real-applicant validation. It is a **deployment-capable research prototype**, not cleared for real-applicant production use.

### Q10. Why does the repo reference both a DigitalOcean SSH deployment and an Oracle Cloud VM with Caddy? Is one stale?
- **Answer:** Neither is stale; they are **two separate deployment targets** verified in the repo: `.github/workflows/build.yml` (`deploy-droplet`) pushes `:edge` to a DigitalOcean droplet via SSH on `main` merges, whereas `deploy/oracle/` is a pull-based Oracle Cloud Always Free VM kit (`ats-update.timer` polling GHCR every 5 minutes behind Caddy HTTPS).

### Q11. What happens in `build.yml` if `ATS_WORKFLOW_TOKENS` is missing in production vs. dev?
- **Answer:** In `deploy/start.sh`, if `ATS_ENVIRONMENT=production` and `ATS_WORKFLOW_TOKENS` is empty, the container **refuses to start** (`exit 1`). In `dev`, it auto-generates a 24-byte URL-safe token for actor `recruiter` into `.ats/session-token` (`umask 077`).

### Q12. What is the exact security gap in `WEB_UI_FLOWS.md` §6 regarding intake hold clearance?
- **Answer:** Currently, the same authorized HR actor who uploads a resume batch can also issue `clear_for_scoring` on a held `review_required` attempt (`WEB_UI_FLOWS.md` §3 & §6); four-eyes separation of duties is deferred as an open policy question (`SPEC.md` §12 Q13/Q32).

### Q13. Why aren't `eval_outputs/` JSONs for Experiment A (12 JDs, 36 anchors) in the repository?
- **Answer:** `eval_outputs/` is listed in `.gitignore`, so while `evaluation_v2/suites/jd_analysis.py` and the 12-case dataset (`manifest.json` SHA-256 `321cf496...`) are committed and tested, the hosted model run outputs (`Luna 35/36`, `Qwen 26/36`, `DeepSeek 5/12`) are **team-reported without committed raw JSONs**.

### Q14. Why are 2 tests skipped in `uv run --no-sync pytest -q` (`284 passed, 2 skipped`)?
- **Answer:** Both skipped tests (`tests/resume_intake/test_nli_live.py:20` and `tests/resume_intake/test_pipeline_nli.py:285`) require `ATS_RUN_L3_LIVE=1` and a running local Ollama instance with `ats-l3-qwen2.5-3b`.

### Q15. If an attacker submits a `C-0417`-style white-text PDF, how does L0+L1+L4 handle it, and what if it's an image-only PDF?
- **Answer:** On text-layer PDFs, `l0_forensics.py:_scan_pdf()` compares span text colour against `_background_near_span()` pixels, marks hidden spans `PDF_NONVISIBLE_TEXT`, excludes them from L2, and `scorer.py` computes `counterfactual_delta = raw_score - fit_score`. On **image-only scanned PDFs**, OCR is out of core scope (`SPEC.md` §4.3), so L0 finds zero visible spans and routes the file to `manual_review`.

### Q16. Why did you keep `L4` counterfactual scoring in `scorer.py` if L0/L1 already strip flagged spans before L2?
- **Answer:** Defense-in-depth and ablation: if an upstream caller passes a `VerifiedProfile` carrying `SecurityFlag`s on a multi-span fact (or if L1 flags a visible span after extraction), `scorer.py` independently enforces `exclude_flag_risks=("medium", "high")` and computes `raw_score - fit_score`. (Note `DATA_MODEL.md` §7 still marks `SPEC Q26` open for computing deltas on spans already dropped before L2.)

### Q17. How does `Idempotency-Key` prevent duplicate mutations in `/api/v1/jobs`, and what happens if a key is reused with different data?
- **Answer:** `workflow/storage.py` persists `(actor_id, method, resource_path, idempotency_key)` with `request_hash` (SHA-256 of normalized input/file bytes) in `idempotency_keys` inside the same SQLite transaction as the business mutation; replaying identical input returns the cached response, while reusing the key with different input returns `409 Conflict`.

### Q18. What happens if the background worker crashes mid-scoring of a 50-candidate pool?
- **Answer:** `worker.py` leases tasks (`lease_token`, `lease_until`) renewed by `renew()` thread; on crash, the lease expires so another worker pass can reclaim it, and `workflow/scoring.py:persist_candidate()` preserves already-scored `candidate_scores` rows transactionally (`scoring_run_candidates`).

### Q19. Why did `job_analysis.py` fail intermittently on `tiny_jd.txt` before PR #33, and is it 100% fixed now?
- **Answer:** `_DraftOption` exposed `preferred: bool` even on single-option `all_of` requirements (`"Preferred: Familiarity with pytest."`), triggering `Requirement._check()` validation error. PR #33 (`35cd1da`) fixed `_assemble_profile()` (`preferred=draft.combine == "any_of" and option.preferred`) and added `_repair_citations()`, though `_DraftOutput`'s JSON schema still shows `preferred` to the LLM.

### Q20. Given all audited limitations, what is the single strongest defensible claim Team 30 can make?
- **Answer:** Team 30 built a working, containerized, 284-test **Three-Lane Trust Boundary** research prototype with a reproducible evaluation suite that *both* proves deterministic scoring/citation invariants (`100%` math faithfulness, `0` hallucinations, `0/8` `--mock` fairness drift) *and* empirically diagnoses its own live LLM failure modes (`16/40` pronoun leak, `_INSTITUTION` acronym gap, unpinned sampling variance) prior to real-applicant deployment.
