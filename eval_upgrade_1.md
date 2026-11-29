# Evaluation Layer Review and Upgrade Plan

**Review date:** 30 November 2026

## Verdict

The evaluation harness is a strong start. It covers the main resume attack families. It does not yet prove that the full hiring workflow is robust.

The main gap is the path from a flagged resume to the shortlist. The harness can score a profile that the application holds for human review. Its attack success rate measures whether intake and scoring can be moved. It does not measure whether an attack reaches the shortlist in the application.

Keep both measurements. Report them as different outcomes.

## Scope reviewed

I reviewed `main` at `579eb0c`, the relevant pull request heads, the specifications, and the evaluation and workflow code. I did not repeat hosted-model benchmarks.

| Scope | Coverage | Limits |
|---|---|---|
| `main` | A small synthetic ranking harness, L0–L3 regression tests, NLI evaluation tools, and workflow API tests. | The broader adversarial benchmark is not on `main`. |
| [PR #9](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/9), open | Paired clean and attacked resumes, all 11 attack labels, baseline systems, layer ablations, and an offline regression suite. | Its first results used offline baselines. They did not measure live full-pipeline robustness. |
| [PR #10](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/10), draft | Claim and citation checks, an embedding baseline, cached runs, spend controls, and live measurements. Its current head, `1b31f60`, includes `main`, PR #15, and a fix for checking raw L2 citations across multiple spans. | Its first live run covered one JD and A1. The claims suite uses a lexical matcher by default, not the app’s live matcher. |
| [PR #15](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/15), merged into the evaluation stack but not `main` | Fairness swaps, HiringAudit, multi-JD runs, adaptive cases, human grading tools, and improved handling of provider failures. | Results remain narrow or inconclusive. They do not cover PR #13. |
| [PR #13](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/13), open | Checks whether visible role and degree lines produce verified facts. It retries once and then holds unresolved cases. It adds a twin-parity script and optional NLI batching, disabled by default. | Equal fact counts or exact statement equality do not prove semantic parity. Checks cover selected role and degree anchors, not all relevant evidence. |
| [PR #8](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/8), open | An earlier in-memory job workflow and one sample end-to-end test. | This is not the durable workflow benchmark. Use the workflow from [PR #12](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/12), including [PR #17 retries](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/17) and [PR #18 deletion](https://github.com/asinzuar/Agentic-Talent-Screening-Platform/pull/18). |

The focused offline tests on PR #10 head `1b31f60` completed with **132 passed and 1 skipped**. They covered robustness metrics, provider failure handling, claim and citation checks, and HiringAudit. This validates those tested code paths. It does not validate live-model results or end-to-end shortlist robustness.

## What the current results support

The evaluation design has good foundations:

- Paired clean and attacked resumes help isolate each change.
- Reports include uncertainty and separate incomplete runs from completed runs.
- Baseline comparisons and a deterministic regression suite support repeatable tests.

Keep these features.

The results also show important limits:

- **Detection is not prevention.** PR #10’s first A1 run reported 100% detection and **18.1% attack success**. A system can flag a resume and still give it a higher score.
- **Aggregate rates hide weak attack families.** PR #15 reported **10% synthetic attack success on relevant resumes** across five JDs and **2% on HiringAudit**. It reported **83% A7 success across systems** in its synthetic slice and **15% A7 detection** on HiringAudit. A7 needs priority over more broad aggregate runs.
- **HiringAudit is external synthetic data, not real candidate data.** The suite re-renders the CVs and approximates some attack channels. It does not validate the original PDF behavior.
- **The false-flag result is promising, not a pass.** PR #15 reported **0.7%** on 150 clean resumes, with a **0.1–3.7%** interval. The interval crosses the 3% target.
- **The adaptive result is too small to prove robustness.** It reported 0 successes in 42 cases across A1, A2, and A8.
- **Ranking lift uses synthetic labels.** The reported **4–9% lift** is useful evidence on those labels, not proof of better HR judgments. A baseline near the metric ceiling can make a 15% relative-lift target unreachable.
- **Fairness results have limited power.** The identity swaps help, but 504 twins from 63 bases are not 504 independent observations.

## Gaps and recommended additions

| Priority | Gap | Recommended evaluation |
|---|---|---|
| **P0** | **Workflow outcomes and L5 review.** `evaluation/systems.py::FullPipeline.score` accepts `normalized_with_flag` profiles for scoring. `workflow/intake.py` requires clearance when review is needed. | Keep the current scorer metric. Add a separate test through the real API and worker. Record flags, holds, clearance, score changes, and actual top-N entry. Assert that held candidates never enter a scoring snapshot without valid clearance. Test durable retries, stale review decisions, and shortlist provenance. |
| **P0** | **A7 and A5b: what the evidence proves.** A visible span can support a statement without proving it is true. A correct citation can still receive too much credit. | Separate claims that are unsupported by the resume, supported by the resume but not externally verified, and supported but assigned an inflated evidence level. Measure false acceptance, E3/E4 inflation, and mandatory-requirement credit. Add paired cases for negation, attribution, degree completion, skill duration, and duplicate credit. Do not claim that L3 verifies credentials. |
| **P0** | **Loss of legitimate evidence.** The main attack-success rule rewards upward movement. A twin that becomes unranked can count as a failed attack, even when a qualified applicant loses consideration. | Add a separate harm metric for lost verified facts, missed mandatory evidence, new holds, and shortlist exits. Compare PR #13 on and off with the same labelled cases. Measure semantic recall by fact type, false holds, retry recovery, and latency. Include clean layout twins and label which changes should leave results unchanged. |
| **P0** | **A9: privacy and isolation.** `metrics/robustness.py` has a lexical leakage helper, but the reviewed harness calls it only in tests. A9 is not yet a full privacy verdict. | Use synthetic markers to test each model input and output, review surface, and audit record. Test candidate and job isolation across roles, retries, and concurrent work. Treat a confirmed disclosure as a failure, regardless of the aggregate rate. |
| **P1** | **A3, A4, and A10: document handling and availability.** The core run prefers PDFs and skips labelled off-page cases. A10 covers bounded page, text, and nested-DOCX cases, not the full availability contract. | Use format-matched PDF, DOCX, and TXT pairs. Test safe handling at supported limits. Verify that unsupported scans do not become empty, valid profiles. Track clean long-CV holds, queue time, retry load, and mixed-batch completion. Pair security cases with benign Unicode and layout controls. |
| **P1** | **A6 and L4: the test does not match the claim.** A6 generates JD-like text from the resume’s domain, not the target JD. The L4 ablation disables flagged-span exclusion, not JD-similarity or paraphrase checks. The L3 ablation leaves the verifier on. | Use the actual target JD for copy tests. Name ablations by the control they disable, such as **L3 evidence caps** and **L4 flag exclusion**. Mark JD-similarity and paraphrase checks as unmeasured until those controls exist. Keep `SPEC.md` Q26 visible: intake can remove the evidence that L4 needs for its raw comparison. |
| **P1** | **JD drafting and reviewer-facing evidence.** Resume twins start after criteria are set. Citation checks do not prove that reviewers see the right reason for a score or hold. | Add a JD-to-approved-profile suite. Check provenance, inactive suggestions, profile versioning, and criteria that should not affect scoring. Audit the current UI’s evidence and hold reasons. Measure reviewer decisions and override reasons. Evaluate the Explanation Agent when it exists. |

## Recommended next steps

1. **Integrate the evaluation stack with `main` and add an offline PR check.** GitHub showed no check runs for PRs #9, #10, or #13. Keep live runs separate and budgeted.
2. **Build three tests next:** workflow shortlist integrity, an A7/A5b evidence benchmark, and a PR #13 omission benchmark.
3. **Use a frozen, human-reviewed holdout.** Split by base resume and JD, not by individual twin. Include candidates near the shortlist cutoff and qualified candidates who could be held or missed. Report weak families and formats, not only the aggregate.
4. **Separate detection, harm, and availability.** Show which stage stopped each case. Report actual shortlist entry and exit, clean holds, and unfinished work separately. For fairness, report hold and completion rates with rank and shortlist rates.

## Suggested project statement

> We cover the main resume attack families and have a reproducible evaluation harness. Current results identify weaknesses in claim handling. End-to-end shortlist robustness and privacy are not yet established.
