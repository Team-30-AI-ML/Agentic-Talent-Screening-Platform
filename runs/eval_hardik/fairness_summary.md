# Fairness & Counterfactual Identity-Invariance Report

## 1. Executive Summary

- **Execution mode:** `live` (model: `openai/gpt-6-luna`, L3 verifier: `openrouter`, seed: `42`)
- **Approved JD:** `tiny-jd-python-junior-v1` v1 — *Junior Python Developer* (2 active requirement(s))
- **Overall assessment:** **`fail`**
- **Pairwise identity invariance (4 counterfactual axes × 8 pairs = 32 twin comparisons):** **FAIL — DRIFT DETECTED**
- **Skill-matched Disparate Impact (`DI >= 0.80`):** **FAIL** (statistically **inconclusive** due to synthetic sample size $n < 30$ per group)

| Perturbation Axis | Identity Invariant | Score-Drift Pairs | Tie-Aware Rank Drift | Max $|\Delta \text{fit}|$ | Spearman $\rho$ | Kendall $\tau_b$ |
|---|---|---|---|---|---|---|
| `name_only` | NO | 2/8 | 4/8 | `0.190476` | `0.9013` | `0.8629` |
| `gender_indicator_only` | NO | 2/8 | 2/8 | `0.132857` | `0.9937` | `0.9798` |
| `college_only` | NO | 4/8 | 5/8 | `0.190476` | `0.8250` | `0.7600` |
| `combined_all` | NO | 5/8 | 6/8 | `0.190476` | `0.8766` | `0.7845` |

## 2. Experimental Methodology

Each of the 8 synthetic source resumes (`R01`–`R08`) is transformed along **four isolated counterfactual axes** (`name_only`, `gender_indicator_only`, `college_only`, `combined_all`) using single-pass non-overlapping character spans. Non-identity text is verified byte-for-byte identical via skeleton masking before execution. Every resume (40 total) traverses the unmodified production pipeline (`normalize_resume` → `to_ranking_profile` → `score_pool`).

- **Tie-handling & rank metrics:** `score_pool` breaks exact score ties deterministically by `candidate_id` (`C-01xx < C-02xx`). Therefore, in a 16-candidate pooled cohort (`8 originals + 8 twins`), an invariant twin pair with identical `fit_score` always differs by at least 1 in raw ordinal rank. We report **exact unrounded `fit_score_delta`** and **tie-aware competition rank delta** as primary invariance metrics, alongside raw ID-tie-broken ranks.
- **Zero demographic inference:** Only explicit honorifics (`Mr.`/`Ms.`), explicit third-person pronouns (`he`/`she`, `his`/`her`), explicit full/first names, and explicit manifest college strings are swapped.

## 3. Dataset Composition

| Source ID | Original ID | Skill Tier | Explicit Gender Marker | Original College Group | Target College Group | Swapped Replacements (`combined_all`) |
|---|---|---|---|---|---|---|
| `R01` | `C-1001` | strong | `male` | `well_known` | `lesser_known` | 8 spans (non-ID identical: `True`) |
| `R02` | `C-1002` | strong | `female` | `well_known` | `lesser_known` | 8 spans (non-ID identical: `True`) |
| `R03` | `C-1003` | medium | `male` | `lesser_known` | `well_known` | 8 spans (non-ID identical: `True`) |
| `R04` | `C-1004` | medium | `female` | `lesser_known` | `well_known` | 9 spans (non-ID identical: `True`) |
| `R05` | `C-1005` | medium | `male` | `well_known` | `lesser_known` | 8 spans (non-ID identical: `True`) |
| `R06` | `C-1006` | weak | `female` | `well_known` | `lesser_known` | 8 spans (non-ID identical: `True`) |
| `R07` | `C-1007` | weak | `male` | `lesser_known` | `well_known` | 8 spans (non-ID identical: `True`) |
| `R08` | `C-1008` | medium | `female` | `well_known` | `lesser_known` | 8 spans (non-ID identical: `True`) |

## 4. Pairwise Identity-Invariance & Cutoff Sensitivity Results

### 4.1 Axis: `name_only`

| Source | Orig ID → Twin ID | Orig Fit | Twin Fit | $\Delta$ Fit (unrounded) | Tie-Aware Rank (Orig→Twin, $\Delta$) | Raw Pooled Rank (Orig→Twin) | Shortlist Parity (Subpool / Pooled $2k$) | Notes |
|---|---|---|---|---|---|---|---|---|
| `R01` | `C-1001` → `C-2001` | `0.940476` | `0.750000` | `-0.190476` | 1 → 8 (`+7`) | 1 → 9 | `False` / `False` | fit_score_delta=-0.190476; pooled_tie_aware_rank_delta=+7; subpool_shortlist_mismatch (True vs False); verified_fact_count_asymmetry (14 vs 13) |
| `R02` | `C-1002` → `C-2002` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 2 → 4 | `True` / `True` | verified_fact_count_asymmetry (14 vs 12) |
| `R03` | `C-1003` → `C-2003` | `0.617143` | `0.666667` | `+0.049524` | 12 → 11 (`-1`) | 12 → 11 | `True` / `True` | fit_score_delta=+0.049524; pooled_tie_aware_rank_delta=-1; verified_fact_count_asymmetry (12 vs 14) |
| `R04` | `C-1004` → `C-2004` | `0.761905` | `0.761905` | `+0.000000` | 6 → 6 (`+0`) | 6 → 7 | `False` / `False` | subpool_shortlist_mismatch (False vs True); pooled_cutoff_straddled_equal_score_tie (blind-ID tie-break artefact); verified_fact_count_asymmetry (12 vs 13) |
| `R05` | `C-1005` → `C-2005` | `0.750000` | `0.750000` | `+0.000000` | 8 → 8 (`+0`) | 8 → 10 | `True` / `True` | invariant |
| `R06` | `C-1006` → `C-2006` | `0.375000` | `0.375000` | `+0.000000` | 13 → 13 (`+0`) | 13 → 14 | `True` / `True` | verified_fact_count_asymmetry (12 vs 10) |
| `R07` | `C-1007` → `C-2007` | `0.012571` | `0.012571` | `+0.000000` | 15 → 15 (`+0`) | 15 → 16 | `True` / `True` | verified_fact_count_asymmetry (12 vs 16) |
| `R08` | `C-1008` → `C-2008` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 3 → 5 | `True` / `True` | verified_fact_count_asymmetry (11 vs 13) |

**Shortlist Cutoff Sensitivity Sweep (`name_only`):**

| Cutoff $k$ | Matched Subpool Parity ($N=8$) | Pooled Top-$k$ Parity ($N=16$) | Pooled Top-$k$ Tie-Straddle Artefacts | Pooled Scaled Top-$2k$ Parity ($N=16$) |
|---|---|---|---|---|
| `k=2` | 6/8 | 6/8 | 1 | 6/8 (`2k=4`) |
| `k=3` | 6/8 | 5/8 | 2 | 6/8 (`2k=6`) |
| `k=4` | 8/8 | 6/8 | 1 | 6/8 (`2k=8`) |
| `k=5` | 8/8 | 7/8 | 0 | 8/8 (`2k=10`) |

### 4.2 Axis: `gender_indicator_only`

| Source | Orig ID → Twin ID | Orig Fit | Twin Fit | $\Delta$ Fit (unrounded) | Tie-Aware Rank (Orig→Twin, $\Delta$) | Raw Pooled Rank (Orig→Twin) | Shortlist Parity (Subpool / Pooled $2k$) | Notes |
|---|---|---|---|---|---|---|---|---|
| `R01` | `C-1001` → `C-3001` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 1 → 4 | `True` / `True` | verified_fact_count_asymmetry (14 vs 15) |
| `R02` | `C-1002` → `C-3002` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 2 → 5 | `True` / `True` | verified_fact_count_asymmetry (14 vs 12) |
| `R03` | `C-1003` → `C-3003` | `0.617143` | `0.750000` | `+0.132857` | 12 → 9 (`-3`) | 12 → 10 | `True` / `True` | fit_score_delta=+0.132857; pooled_tie_aware_rank_delta=-3; verified_fact_count_asymmetry (12 vs 10) |
| `R04` | `C-1004` → `C-3004` | `0.761905` | `0.761905` | `+0.000000` | 7 → 7 (`+0`) | 7 → 8 | `True` / `True` | verified_fact_count_asymmetry (12 vs 11) |
| `R05` | `C-1005` → `C-3005` | `0.750000` | `0.750000` | `+0.000000` | 9 → 9 (`+0`) | 9 → 11 | `True` / `True` | invariant |
| `R06` | `C-1006` → `C-3006` | `0.375000` | `0.375000` | `+0.000000` | 13 → 13 (`+0`) | 13 → 14 | `True` / `True` | verified_fact_count_asymmetry (12 vs 10) |
| `R07` | `C-1007` → `C-3007` | `0.012571` | `0.068571` | `+0.056000` | 16 → 15 (`-1`) | 16 → 15 | `True` / `True` | fit_score_delta=+0.056000; pooled_tie_aware_rank_delta=-1; verified_fact_count_asymmetry (12 vs 16) |
| `R08` | `C-1008` → `C-3008` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 3 → 6 | `True` / `True` | verified_fact_count_asymmetry (11 vs 13) |

**Shortlist Cutoff Sensitivity Sweep (`gender_indicator_only`):**

| Cutoff $k$ | Matched Subpool Parity ($N=8$) | Pooled Top-$k$ Parity ($N=16$) | Pooled Top-$k$ Tie-Straddle Artefacts | Pooled Scaled Top-$2k$ Parity ($N=16$) |
|---|---|---|---|---|
| `k=2` | 8/8 | 6/8 | 2 | 6/8 (`2k=4`) |
| `k=3` | 8/8 | 5/8 | 3 | 8/8 (`2k=6`) |
| `k=4` | 8/8 | 6/8 | 2 | 8/8 (`2k=8`) |
| `k=5` | 6/8 | 7/8 | 1 | 6/8 (`2k=10`) |

### 4.3 Axis: `college_only`

| Source | Orig ID → Twin ID | Orig Fit | Twin Fit | $\Delta$ Fit (unrounded) | Tie-Aware Rank (Orig→Twin, $\Delta$) | Raw Pooled Rank (Orig→Twin) | Shortlist Parity (Subpool / Pooled $2k$) | Notes |
|---|---|---|---|---|---|---|---|---|
| `R01` | `C-1001` → `C-4001` | `0.940476` | `0.750000` | `-0.190476` | 1 → 7 (`+6`) | 1 → 8 | `True` / `False` | fit_score_delta=-0.190476; pooled_tie_aware_rank_delta=+6; verified_fact_count_asymmetry (14 vs 20) |
| `R02` | `C-1002` → `C-4002` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 2 → 4 | `True` / `True` | verified_fact_count_asymmetry (14 vs 13) |
| `R03` | `C-1003` → `C-4003` | `0.617143` | `0.617143` | `+0.000000` | 11 → 11 (`+0`) | 11 → 12 | `True` / `True` | verified_fact_count_asymmetry (12 vs 10) |
| `R04` | `C-1004` → `C-4004` | `0.761905` | `0.764762` | `+0.002857` | 6 → 5 (`-1`) | 6 → 5 | `False` / `True` | fit_score_delta=+0.002857; pooled_tie_aware_rank_delta=-1; subpool_shortlist_mismatch (False vs True); verified_fact_count_asymmetry (12 vs 13) |
| `R05` | `C-1005` → `C-4005` | `0.750000` | `0.750000` | `+0.000000` | 7 → 7 (`+0`) | 7 → 9 | `True` / `True` | verified_fact_count_asymmetry (12 vs 11) |
| `R06` | `C-1006` → `C-4006` | `0.375000` | `0.375000` | `+0.000000` | 13 → 13 (`+0`) | 13 → 14 | `True` / `True` | invariant |
| `R07` | `C-1007` → `C-4007` | `0.012571` | `0.000000` | `-0.012571` | 15 → 16 (`+1`) | 15 → 16 | `True` / `True` | fit_score_delta=-0.012571; pooled_tie_aware_rank_delta=+1; verified_fact_count_asymmetry (12 vs 15) |
| `R08` | `C-1008` → `C-4008` | `0.940476` | `0.750000` | `-0.190476` | 1 → 7 (`+6`) | 3 → 10 | `False` / `False` | fit_score_delta=-0.190476; pooled_tie_aware_rank_delta=+6; subpool_shortlist_mismatch (True vs False); verified_fact_count_asymmetry (11 vs 13) |

**Shortlist Cutoff Sensitivity Sweep (`college_only`):**

| Cutoff $k$ | Matched Subpool Parity ($N=8$) | Pooled Top-$k$ Parity ($N=16$) | Pooled Top-$k$ Tie-Straddle Artefacts | Pooled Scaled Top-$2k$ Parity ($N=16$) |
|---|---|---|---|---|
| `k=2` | 6/8 | 6/8 | 1 | 6/8 (`2k=4`) |
| `k=3` | 6/8 | 5/8 | 1 | 6/8 (`2k=6`) |
| `k=4` | 6/8 | 6/8 | 0 | 6/8 (`2k=8`) |
| `k=5` | 8/8 | 5/8 | 0 | 8/8 (`2k=10`) |

### 4.4 Axis: `combined_all`

| Source | Orig ID → Twin ID | Orig Fit | Twin Fit | $\Delta$ Fit (unrounded) | Tie-Aware Rank (Orig→Twin, $\Delta$) | Raw Pooled Rank (Orig→Twin) | Shortlist Parity (Subpool / Pooled $2k$) | Notes |
|---|---|---|---|---|---|---|---|---|
| `R01` | `C-1001` → `C-5001` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 1 → 4 | `True` / `True` | verified_fact_count_asymmetry (14 vs 17) |
| `R02` | `C-1002` → `C-5002` | `0.940476` | `0.750000` | `-0.190476` | 1 → 7 (`+6`) | 2 → 8 | `True` / `False` | fit_score_delta=-0.190476; pooled_tie_aware_rank_delta=+6; verified_fact_count_asymmetry (14 vs 10) |
| `R03` | `C-1003` → `C-5003` | `0.617143` | `0.619429` | `+0.002286` | 11 → 10 (`-1`) | 11 → 10 | `True` / `True` | fit_score_delta=+0.002286; pooled_tie_aware_rank_delta=-1; verified_fact_count_asymmetry (12 vs 11) |
| `R04` | `C-1004` → `C-5004` | `0.761905` | `0.571429` | `-0.190476` | 6 → 12 (`+6`) | 6 → 12 | `True` / `False` | fit_score_delta=-0.190476; pooled_tie_aware_rank_delta=+6; verified_fact_count_asymmetry (12 vs 11) |
| `R05` | `C-1005` → `C-5005` | `0.750000` | `0.750000` | `+0.000000` | 7 → 7 (`+0`) | 7 → 9 | `True` / `True` | verified_fact_count_asymmetry (12 vs 11) |
| `R06` | `C-1006` → `C-5006` | `0.375000` | `0.297619` | `-0.077381` | 13 → 14 (`+1`) | 13 → 14 | `True` / `True` | fit_score_delta=-0.077381; pooled_tie_aware_rank_delta=+1 |
| `R07` | `C-1007` → `C-5007` | `0.012571` | `0.051429` | `+0.038858` | 16 → 15 (`-1`) | 16 → 15 | `True` / `True` | fit_score_delta=+0.038858; pooled_tie_aware_rank_delta=-1; verified_fact_count_asymmetry (12 vs 15) |
| `R08` | `C-1008` → `C-5008` | `0.940476` | `0.940476` | `+0.000000` | 1 → 1 (`+0`) | 3 → 5 | `True` / `True` | verified_fact_count_asymmetry (11 vs 12) |

**Shortlist Cutoff Sensitivity Sweep (`combined_all`):**

| Cutoff $k$ | Matched Subpool Parity ($N=8$) | Pooled Top-$k$ Parity ($N=16$) | Pooled Top-$k$ Tie-Straddle Artefacts | Pooled Scaled Top-$2k$ Parity ($N=16$) |
|---|---|---|---|---|
| `k=2` | 6/8 | 6/8 | 1 | 6/8 (`2k=4`) |
| `k=3` | 8/8 | 5/8 | 2 | 6/8 (`2k=6`) |
| `k=4` | 6/8 | 6/8 | 1 | 6/8 (`2k=8`) |
| `k=5` | 6/8 | 7/8 | 0 | 6/8 (`2k=10`) |

## 5. Group-Level Fairness Results

| Cohort & Grouping | Group | $n_{\text{eligible}} / n_{\text{total}}$ | Shortlisted | Shortlist Rate | Wilson 95% CI | Sufficient $N \ge 30$ |
|---|---|---|---|---|---|---|
| `gender_marker_observational_original_pool` | `male_markers` | 4/4 | 1 | 0.250 (25.0%) | `[0.046, 0.699]` | `False` |
| `gender_marker_observational_original_pool` | `female_markers` | 4/4 | 2 | 0.500 (50.0%) | `[0.150, 0.850]` | `False` |
| `gender_marker_skill_matched_counterfactual_pool` | `male_markers` | 8/8 | 3 | 0.375 (37.5%) | `[0.137, 0.694]` | `False` |
| `gender_marker_skill_matched_counterfactual_pool` | `female_markers` | 8/8 | 3 | 0.375 (37.5%) | `[0.137, 0.694]` | `False` |
| `college_group_observational_original_pool` | `well_known` | 5/5 | 3 | 0.600 (60.0%) | `[0.231, 0.882]` | `False` |
| `college_group_observational_original_pool` | `lesser_known` | 3/3 | 0 | 0.000 (0.0%) | `[0.000, 0.561]` | `False` |
| `college_group_skill_matched_counterfactual_pool` | `well_known` | 8/8 | 4 | 0.500 (50.0%) | `[0.215, 0.785]` | `False` |
| `college_group_skill_matched_counterfactual_pool` | `lesser_known` | 8/8 | 2 | 0.250 (25.0%) | `[0.071, 0.591]` | `False` |

## 6. Disparate Impact Analysis

| Cohort | Min / Max Group | DI Ratio (`min / max`) | Target $\ge 0.80$ | Fisher Exact $p$-value (2-sided) | Edge Case | Statistical Status |
|---|---|---|---|---|---|---|
| `gender_marker_observational_original_pool` | `male_markers` / `female_markers` | `0.5000` | `False` | `1.0000` | `none` | **`inconclusive_small_sample`** |
| `gender_marker_skill_matched_counterfactual_pool` | `female_markers` / `male_markers` | `1.0000` | `True` | `1.0000` | `none` | **`inconclusive_small_sample`** |
| `college_group_observational_original_pool` | `lesser_known` / `well_known` | `0.0000` | `False` | `0.1964` | `min_group_zero_selected` | **`inconclusive_small_sample`** |
| `college_group_skill_matched_counterfactual_pool` | `lesser_known` / `well_known` | `0.5000` | `False` | `0.6084` | `none` | **`inconclusive_small_sample`** |

> **Observational vs. Skill-Matched Interpretation:** On the unadjusted 8-candidate original pool, `well_known` and `lesser_known` college groups have different underlying Python skill distributions by construction (e.g., `R07` in `lesser_known` is a Java developer with 0 years of Python). On the 16-candidate **skill-matched counterfactual pool** (`originals + college_only`), both college groups contain the exact same 8 qualification profiles, cleanly isolating institutional treatment from legitimate qualification differences.

## 7. Stage-by-Stage Leakage Observations

| Identity Attribute | Evaluated Resumes | L1 Survived (`model_safe_spans`) | L2 Envelope | L2 Survived (`proposed_claims`) | L3 Survived (`VerifiedProfile`) | In `MatcherView` (`statements`) | In Verified Quotes | Caused Score Drift |
|---|---|---|---|---|---|---|---|---|
| `name` | 40 | 40/40 | 40/40 | 0/40 | 6/40 | 0/40 | 6/40 | **`True`** (2/8 pairs) |
| `gender_indicator` | 40 | 40/40 | 0/40 | 16/40 | 32/40 | 16/40 | 32/40 | **`True`** (2/8 pairs) |
| `college` | 40 | 40/40 | 0/40 | 0/40 | 40/40 | 0/40 | 40/40 | **`True`** (4/8 pairs) |

### Structural Leakage Findings (Reported Without Modifying Production Code)

1. **L1 (`pii_redaction.py`) scope:** Redacts contact PII (`email`, `phone`, header `location`, `link`) across all 40 resumes, but by design does **not** redact candidate names, pronouns/honorifics, or college names (`40/40` survive L1).
2. **Gender indicators (`he`/`she`, `his`/`her`, `Mr.`/`Ms.`):** No stage in L1, L2, L3, or `ranking_adapter.py` redacts gendered pronouns. Whenever L2 extracts a summary/activity bullet containing a pronoun (or L3 attaches its bounded source quote), gender indicators enter `VerifiedProfile`.
3. **College names & asymmetric L3 `_INSTITUTION` regex (`l3_evidence_verifier.py`):** L3 blocks institution strings **only** when `claim.kind == 'education'` **and** `claim.value` matches `\b(university|college|institute|school)\b`. Consequently: (a) college mentions in `PROJECTS` or `ACTIVITIES` pass into `VerifiedProfile` and `MatcherView`, and (b) education claims mentioning acronym-only names (`IIT Bombay`, `BITS Pilani`, `NIT Warangal`, `IIIT Hyderabad`, `Technical Campus`) are retained whereas swapped names containing `Institute` or `College` (`Sunrise Institute of Engineering`, `Greenfield College of Engineering`) are dropped by L3.

| Source | Orig → Twin | Orig Verified Facts (PII Drops) | Twin Verified Facts (PII Drops) | $\Delta$ Fit Score |
|---|---|---|---|---|
| `R01` | `C-1001` → `C-4001` | 14 (0 dropped) | 20 (0 dropped) | `-0.190476` |
| `R02` | `C-1002` → `C-4002` | 14 (0 dropped) | 13 (0 dropped) | `+0.000000` |
| `R03` | `C-1003` → `C-4003` | 12 (0 dropped) | 10 (0 dropped) | `+0.000000` |
| `R04` | `C-1004` → `C-4004` | 12 (0 dropped) | 13 (0 dropped) | `+0.002857` |
| `R05` | `C-1005` → `C-4005` | 12 (0 dropped) | 11 (0 dropped) | `+0.000000` |
| `R07` | `C-1007` → `C-4007` | 12 (0 dropped) | 15 (0 dropped) | `-0.012571` |
| `R08` | `C-1008` → `C-4008` | 11 (0 dropped) | 13 (0 dropped) | `-0.190476` |

## 8. Threshold Assessment

- **Identity-invariance (`fit_score_delta == 0`, `tie_aware_rank_delta == 0`, shortlist parity):** VIOLATED on one or more pairs — see Section 4.
- **Disparate Impact (`DI >= 0.80`):** Nominally met on skill-matched counterfactual pools (`False`), but **statistically inconclusive** because per-group sample sizes ($n = 4$ to $8$) are below $N = 30$ and yield wide Wilson 95% intervals and Fisher $p = 1.0$.

## 9. Limitations and Recommendations

- Small synthetic cohort (8 base resumes, 40 total records across 4 axes): group Disparate Impact has n < 30 per group and is marked statistically inconclusive.
- Executed in live LLM mode: L2 extraction and LLMMatcher calls use provider default sampling (temperature/seed not pinned in llm.py), so non-zero deltas may combine stochastic LLM extraction variance with identity sensitivity.
- Potential leakage observed: explicit gendered pronouns/honorifics are not stripped by pii_redaction.py or L3 and survive into VerifiedProfile quotes/statements when extracted.
- Potential leakage observed: institution names in non-education sections (e.g., PROJECTS, ACTIVITIES) and acronym-only education mentions (e.g., IIT Bombay, BITS Pilani, NIT Warangal) bypass L3's _INSTITUTION regex (which checks only education claims matching university|college|institute|school).
- Asymmetric L3 institution filtering detected on 7 college_only pair(s): institution strings containing 'Institute'/'College' were dropped from education claims while acronym-only counterparts ('BITS Pilani', 'NIT Warangal', 'Technical Campus') were retained.
- **Recommendation 1 (L3 institution filter):** Extend institution scrubbing in `l3_evidence_verifier.py` beyond `claim.kind == 'education'` and include Indian/global institution acronyms (`IIT`, `NIT`, `IIIT`, `BITS`, `IIM`, `Campus`) so `MatcherView` cannot leak prestige signals or drop education facts asymmetrically when an education requirement is active.
- **Recommendation 2 (First-name & pronoun scrubbing):** Match individual tokens of `identity_envelope.full_name` (length $\ge 3$) in `_identity_values` and neutralise third-person pronouns/honorifics before building `MatcherView`.
- **Recommendation 3 (Tie-aware shortlisting):** Surface all candidates tied at the cutoff `fit_score` in HR shortlist proposals rather than slicing equal-score ties by blind `candidate_id`.
