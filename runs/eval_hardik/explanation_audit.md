# Explanation Citation Grounding & Faithfulness Audit Report

## 1. Audit Scope and Methodology

- **Architectural scope:** As documented in `README.md` and `AGENTS.md`, the standalone Explanation Agent is not yet implemented. This audit evaluates the requirement-level explanations, span citations, and gap statements emitted by the production matching & scoring pipeline (`RankingResult.explanations`).
- **Execution mode:** `live` (model: `openai/gpt-6-luna`, L3 verifier: `openrouter`, seed: `42`)
- **Approved JD:** `tiny-jd-python-junior-v1` v1 — *Junior Python Developer* (2 active requirement(s))
- **Verification rules (strictly non-semantic):** Every cited criterion is checked against the candidate's canonical L0 `SourceSpan`s and L3 `VerifiedCandidateProfile`: (1) non-empty `evidence_fact`, `location`, and `quote`, (2) candidate ownership & cross-candidate leak screen across the full pool, (3) visible & non-sanitised L0 span status, (4) ordered normalised literal substring containment in the L0 span, and (5) direct (`equivalent`) matcher relation plus literal requirement anchor presence (plus explicit duration span verification when `min_years` is marked met). **Semantic similarity is never used to mark a citation verified.**

## 2. Summary Counts & SPEC §8 Target Assessment

- **Target candidates requested:** `10`
- **Ranked candidates evaluated:** **`10`** (shortfall: `0`)
- **Total requirement-level explanations inspected:** `20` (`18` cited evidence claims + `2` uncited absence/gap rows)
- **Verified citations (`VERIFIED`):** **`16 / 18` (`88.89%`)** — SPEC §8 target (`~95%`): **NOT MET — SEE FAILURE PATTERNS**
- **Score-Explanation Mathematical Faithfulness:** **`10 / 10` candidates (`100%` exact within floating-point rounding; max $|\Delta \text{fit}| = 0.000000000`)**

| Grounding Taxonomy Status | Count | Share of Citations | `span_verified` / `citation_verified` | Meaning |
|---|---|---|---|---|
| `VERIFIED` | 16 | 88.9% | `true` | Canonical visible span exists on this candidate, quote is literally grounded, and literal requirement support holds |
| `PARTIAL` | 2 | 11.1% | `false` | Span is genuine on this resume, but support is `adjacent` or lacks literal requirement anchor tokens (semantic-only match) |
| `UNVERIFIED` | 0 | 0.0% | `false` | Span ID missing from L0, hidden/excluded, unlinked in L3, or quote text not literally in canonical span |
| `MISSING_SOURCE` | 0 | 0.0% | `false` | Credit or claim asserted without `location`, `quote`, or `evidence_fact` |
| `CROSS_CANDIDATE_LEAK` | 0 | 0.0% | `false` | Cited quote/fact matches another candidate's resume in the pool |

### Diagnostic Overlap Metrics (Separated from Boolean Verification)

- **Mean normalised substring coverage ratio:** `1.0000`
- **Mean normalised token overlap ratio:** `1.0000`

## 3. Candidate-Level Audit & Faithfulness Summary

| Rank | Blind ID | Fit Score | Tier | Shortlisted | Citations | `VERIFIED` | `PARTIAL` | `UNVERIFIED` | `MISSING` | `CROSS_LEAK` | Uncited Gaps | Faithfulness OK ($|\Delta \text{fit}|$) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `C-0109` | `1.000000` | `A` | `True` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 2 | `C-0101` | `0.972222` | `A` | `True` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 3 | `C-0102` | `0.972222` | `A` | `True` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 4 | `C-0108` | `0.972222` | `A` | `True` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 5 | `C-0105` | `0.750000` | `A` | `False` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 6 | `C-0103` | `0.689333` | `B` | `False` | 2 | 1 | 1 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 7 | `C-0104` | `0.666667` | `B` | `False` | 1 | 1 | 0 | 0 | 0 | 0 | 1 | `True` (`0.000000000`) |
| 8 | `C-0106` | `0.375000` | `C` | `False` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 9 | `C-0110` | `0.375000` | `C` | `False` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `True` (`0.000000000`) |
| 10 | `C-0107` | `0.009333` | `C` | `False` | 1 | 0 | 1 | 0 | 0 | 0 | 1 | `True` (`0.000000000`) |

## 4. Detailed Requirement-Level Citation Audit

| Blind ID | Requirement | Fact / Span | Level | Status | `span_verified` | Substring Cov | Anchor Ov | Audit Finding / Gap Note |
|---|---|---|---|---|---|---|---|---|
| `C-0109` | r1: At least 1 year of Python development experience | `c7` @ `p0:s0008` | `E4` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0109` | r2: Familiarity with pytest | `c9` @ `p0:s0009` | `E4` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0101` | r1: At least 1 year of Python development experience | `c5` @ `p0:s0009` | `E4` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0101` | r2: Familiarity with pytest | `c8` @ `p0:s0010` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0102` | r1: At least 1 year of Python development experience | `c3` @ `p0:s0009` | `E4` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0102` | r2: Familiarity with pytest | `c5` @ `p0:s0010` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0108` | r1: At least 1 year of Python development experience | `c2` @ `p0:s0009` | `E4` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0108` | r2: Familiarity with pytest | `c3` @ `p0:s0010` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0105` | r1: At least 1 year of Python development experience | `c1` @ `p0:s0008` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0105` | r2: Familiarity with pytest | `c4` @ `p0:s0010` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0103` | r1: At least 1 year of Python development experience | `c1` @ `p0:s0005` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0103` | r2: Familiarity with pytest | `c8` @ `p0:s0016` | `E2` | **`PARTIAL`** | `false` | `1.00` | `1.00` | span is grounded in resume, but matcher relation is 'adjacent' (indirect support) (gap: only adjacent evidence (c8)) |
| `C-0104` | r1: At least 1 year of Python development experience | `c5` @ `p0:s0008` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum supported as reported) |
| `C-0106` | r1: At least 1 year of Python development experience | `c2` @ `p0:s0009` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum not established) |
| `C-0106` | r2: Familiarity with pytest | `c4` @ `p0:s0010` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0110` | r1: At least 1 year of Python development experience | `c5` @ `p0:s0007` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support (gap: 1-year minimum not established) |
| `C-0110` | r2: Familiarity with pytest | `c8` @ `p0:s0009` | `E3` | **`VERIFIED`** | `true` | `1.00` | `1.00` | exact normalised span grounded in candidate's visible L0/L3 record with literal requirement support |
| `C-0107` | r1: At least 1 year of Python development experience | `c4` @ `p0:s0010` | `E1` | **`PARTIAL`** | `false` | `1.00` | `1.00` | span is grounded in resume, but matcher relation is 'adjacent' (indirect support) (gap: only adjacent evidence (c4); 1-year minimum not established) |

## 5. Observed Citation Failure & Partial-Support Patterns

- **2 citation(s):** `PARTIAL` — span is grounded in resume, but matcher relation is 'adjacent' (indirect support)
- **Duration qualifier edge case (`C-0110`):** When a candidate states `about 1 year of experience with Python`, `ranking/duration.py` treats `about` as an approximate qualifier (`lower_bound_months = None`, `meets_minimum = False`), emitting `evidence_met = True`, `met = False`, `gap = '1-year minimum not established'` while still citing the exact verified span.
- **Uncited gap rows:** Requirements where a candidate had zero matching facts (`evidence_fact = None`, `credit = 0.0`, `gap = 'no matching evidence'`) make no evidence claim and are audited via the Score-Explanation Faithfulness check rather than penalised as broken citations.

## 6. Recommendations for Improving Explanation Grounding

1. **Dual-span citation in `CriterionResult` when duration comes from a second fact:** In `ranking/scorer.py` (`_criterion`), `quote` and `location` come from the highest-credit fact (`best`), while `duration` may come from a separate `equivalent` fact with lower ladder credit. Surfacing `duration.spans` directly in the top-level evidence card avoids hiding the duration citation one level deep.
2. **Preserve character offsets through `_bounded_quote`:** Recording `(quote_char_start, quote_char_end)` within the canonical L0 span alongside `span_id` will make audit verification O(1) even when 300-character ellipsis truncation occurs.
3. **Distinguish semantic-adjacent links in recruiter UI:** When `LLMMatcher` links an adjacent skill or a paraphrased statement without literal keyword overlap (`PARTIAL` under strict lexical audit), label the card explicitly with the matcher's `relation` and `rationale` so recruiters see why the evidence was linked.
4. **Human usefulness review:** Populate `usefulness_rating_1_to_5` (1 = unhelpful/confusing, 5 = clear, decision-ready evidence & gap explanation) in `explanation_audit.csv` across all reviewed rows.
