"""Shared plumbing for the fairness evaluation and the explanation citation audit.

Nothing here scores, ranks or redacts: every score comes from ``ranking.score_pool`` and every
redaction from ``resume_intake``.  This module only (a) runs resumes through the real intake
pipeline and captures stage artefacts, (b) supplies a deterministic *offline* stand-in for the
LLM boundaries (``--mock``), (c) builds the approved requirement profile, and (d) enforces the
output-directory and CLI conventions.

``--mock`` replaces only the three LLM transports (L1b judge, L2 extractor, matcher).  L0
forensics, L1a rules, PII redaction, L3 deterministic verification, the ranking adapter and the
scorer are the production code.  Mock numbers describe the *pipeline mechanics under a literal
stand-in model*; they are not evidence about any hosted model.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import requests

from agentic_talent_screener.ranking.matching import LLMMatcher, MatchingAgent
from agentic_talent_screener.ranking.schemas import (
    CandidateMatches,
    Criterion,
    MatcherView,
    OptionMatch,
    Priority,
    Requirement,
    RequirementProfile,
    VerifiedProfile,
)
from agentic_talent_screener.resume_intake import hooks, pipeline
from agentic_talent_screener.resume_intake.contracts import SourceSpan
from agentic_talent_screener.resume_intake.l1_injection import SecurityAssessment, SemanticAssessment
from agentic_talent_screener.resume_intake.pii_redaction import PIIRedaction, redact_source_spans
from agentic_talent_screener.resume_intake.pipeline import PipelineResult, normalize_resume
from agentic_talent_screener.resume_intake.ranking_adapter import RankingHandoff, to_ranking_profile

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = REPO_ROOT / "runs" / "eval_hardik"
DEFAULT_OUTPUT_DIR = "runs/eval_hardik/"
FAIRNESS_DIR = REPO_ROOT / "synthetic_test_data" / "fairness"
EXPLANATIONS_EXTRA_DIR = REPO_ROOT / "synthetic_test_data" / "explanations"
JD_PATH = REPO_ROOT / "synthetic_test_data" / "tiny_jd.txt"
FIXTURE_JD_ID = "tiny-jd-python-junior-v1"
MOCK_MODEL = "mock-offline-literal-extractor"
MOCK_MATCHER_VERSION = "lexical-matcher-mock-v1"
RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


# --------------------------------------------------------------------------------------
# CLI and output-directory conventions
# --------------------------------------------------------------------------------------


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mock", action="store_true",
                        help="Offline run: deterministic stand-ins for the LLM boundaries, no network.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling and name assignment.")
    parser.add_argument("--jd-id", default=FIXTURE_JD_ID, help="Approved JD fixture ID.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Output directory; must be inside runs/eval_hardik/.")
    parser.add_argument("--model", default=None, help="Live mode only: OpenRouter model (default: ATS_LLM_MODEL).")
    parser.add_argument("--l3-verifier", choices=("deterministic", "openrouter"), default=None,
                        help="Live mode L3 support verifier (default: openrouter in live mode, deterministic in --mock).")


def effective_l3_verifier(mock_mode: bool, requested: str | None) -> str:
    if mock_mode:
        return "deterministic"
    return requested or "openrouter"


def resolve_output_dir(value: str | Path) -> Path:
    """Return the output directory, refusing anything outside ``runs/eval_hardik/``."""
    path = Path(value)
    resolved = (path if path.is_absolute() else REPO_ROOT / path).resolve()
    root = OUTPUT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"output directory must be inside {root}, got {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment_metadata() -> dict[str, Any]:
    import numpy
    import pydantic

    return {"python": platform.python_version(), "platform": platform.platform(),
            "pydantic": pydantic.VERSION, "numpy": numpy.__version__, "git_commit": git_commit()}


def normalise(text: str) -> str:
    """Whitespace/case/harmless-punctuation normalisation used for source matching."""
    text = re.sub(r"^[\s•▪◦*\-]+", "", text)
    return re.sub(r"\s+", " ", re.sub(r"[\"'`“”‘’]", "", text)).strip().casefold().rstrip(".")


# --------------------------------------------------------------------------------------
# Approved requirement profile
# --------------------------------------------------------------------------------------


def fixture_profile(jd_id: str = FIXTURE_JD_ID) -> RequirementProfile:
    """The approved profile for ``synthetic_test_data/tiny_jd.txt`` used by ``--mock``.

    Written by hand from the two JD lines; approval metadata states plainly that it is a
    fixture approval, not a live reviewer approval.
    """
    if jd_id != FIXTURE_JD_ID:
        raise ValueError(f"unknown --jd-id {jd_id!r}; available fixtures: {FIXTURE_JD_ID!r}")
    return RequirementProfile(
        profile_id=FIXTURE_JD_ID,
        version=1,
        role_title="Junior Python Developer",
        requirements=(
            Requirement(
                requirement_id="M1", statement="At least 1 year of Python development experience",
                kind="experience", options=(Criterion(option_id="M1.a", text="Python"),),
                min_years=1, priority=Priority.MANDATORY, weight=1.0,
                provenance="jd_qualification",
                quote="Required: At least 1 year of Python development experience.",
            ),
            Requirement(
                requirement_id="P1", statement="Familiarity with pytest", kind="skill",
                options=(Criterion(option_id="P1.a", text="pytest"),),
                priority=Priority.PREFERRED, weight=1.0,
                provenance="jd_qualification", quote="Preferred: Familiarity with pytest.",
            ),
        ),
        approved=True,
        approved_by="eval-fixture (user-authorised, not a live reviewer approval)",
        approved_at=datetime(2026, 12, 2, tzinfo=UTC),
    )


def live_profile(jd_id: str, model: str | None, *, max_attempts: int = 4) -> RequirementProfile:
    """Draft the profile from the JD with the production Job Analysis Agent, then approve it.

    The Job Analysis Agent only drafts; no human reviewed this draft.  The approval below is the
    evaluation owner's authorisation to score against the machine draft, and it is recorded.
    Note: ``job_analysis.py`` exposes ``preferred: bool`` in its single-option JSON schema even
    when ``combine == 'all_of'``, which ``Requirement._check`` then rejects; we retry transient
    draft-schema rejections up to ``max_attempts`` times without altering production code.
    """
    if jd_id != FIXTURE_JD_ID:
        raise ValueError(f"unknown --jd-id {jd_id!r}; available JDs: {FIXTURE_JD_ID!r}")
    from agentic_talent_screener.job_analysis import JobAnalysisError, draft_requirement_profile

    jd_text = JD_PATH.read_text(encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            draft = draft_requirement_profile(jd_text, profile_id=jd_id, model=model)
            break
        except JobAnalysisError as exc:
            last_err = exc
            stderr(f"[job-analysis] attempt {attempt}/{max_attempts} failed ({exc.diagnostic}): {exc}")
    else:
        raise RuntimeError(f"job_analysis failed after {max_attempts} attempts: {last_err}") from last_err

    if not draft.active_requirements:
        raise RuntimeError("the drafted profile has no active requirements; cannot evaluate")
    return draft.model_copy(update={
        "approved": True,
        "approved_by": "eval-live (machine draft; evaluation owner authorised, no HR reviewer)",
        "approved_at": datetime.now(UTC),
    })


# --------------------------------------------------------------------------------------
# Matchers
# --------------------------------------------------------------------------------------


class LexicalMatcher:
    """Offline matcher: link an option to every fact that literally mentions its text.

    Derived from the candidate's actual verified facts; nothing is preset per candidate.
    """

    version = MOCK_MATCHER_VERSION

    def match(self, candidate: MatcherView, profile: RequirementProfile) -> CandidateMatches:
        links: list[OptionMatch] = []
        for req in profile.active_requirements:
            for crit in req.criteria:
                pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(crit.text)}(?![A-Za-z0-9])", re.I)
                for fact in candidate.facts:
                    if pattern.search(fact.statement):
                        links.append(OptionMatch(
                            option_id=crit.option_id, fact_id=fact.fact_id, relation="equivalent",
                            similarity=1.0, rationale=f"literal mention of {crit.text!r}",
                        ))
        return CandidateMatches(
            candidate_id=candidate.candidate_id, profile_id=profile.profile_id,
            profile_version=profile.version, matcher_version=self.version, matches=tuple(links),
        )


class CachingMatcher:
    """Match each candidate once so every cohort scores the identical links."""

    def __init__(self, inner: MatchingAgent) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str, int], CandidateMatches] = {}
        self.version = inner.version

    def match(self, candidate: MatcherView, profile: RequirementProfile) -> CandidateMatches:
        key = (candidate.candidate_id, profile.profile_id, profile.version)
        if key not in self._cache:
            self._cache[key] = self._inner.match(candidate, profile)
        return self._cache[key]


def make_matcher(mock: bool, model: str | None) -> MatchingAgent:
    return CachingMatcher(LexicalMatcher() if mock else LLMMatcher(model))


# --------------------------------------------------------------------------------------
# Offline stand-ins for the LLM boundaries
# --------------------------------------------------------------------------------------

_SPAN_LINE = re.compile(r"\[[^\]:]+:SPAN:(p\d+:s\d{4})\] ([^\n]*)")
_HEADINGS = {
    "SUMMARY": "experience", "EXPERIENCE": "experience", "PROJECTS": "project",
    "EDUCATION": "education", "CERTIFICATIONS": "certification", "SKILLS": "skill",
    "ACTIVITIES": "project",
}
_HONORIFIC = re.compile(r"^(?:mr|ms|mrs|dr|mx)\.?\s+", re.I)
_REDACTION_ONLY = re.compile(r"^(?:\[[A-Z_]+_REDACTED\][\s|,;]*)+$")


def mock_l2(messages: list[dict[str, str]], _model: str | None = None) -> dict[str, Any]:
    """A literal stand-in for the L2 extractor: one claim per resume line, copied verbatim.

    It reads the same span-labelled, PII-redacted prompt a real model would receive.  It is the
    *least careful* extractor (it never paraphrases or omits an identity word), so it exposes
    exactly what L3 and the adapter remove, and what they let through.
    """
    spans = _SPAN_LINE.findall("\n".join(m["content"] for m in messages))
    kind = None
    full_name = None
    claims: list[dict[str, Any]] = []
    for span_id, body in spans:
        text = body.strip()
        if not text:
            continue
        if text.upper() in _HEADINGS:
            kind = _HEADINGS[text.upper()]
            continue
        if kind is None:  # header block: the first line is the name; contact lines were redacted
            if full_name is None and not _REDACTION_ONLY.match(text):
                full_name = _HONORIFIC.sub("", text).strip()
            continue
        if _REDACTION_ONLY.match(text):
            continue
        claims.append({
            "claim_id": f"c{len(claims) + 1:03d}", "kind": kind,
            "value": re.sub(r"^[\s•▪◦*\-]+", "", text)[:500], "source_span_ids": [span_id],
        })
    return {
        "identity_envelope": {"full_name": full_name, "email": None, "phone": None,
                              "location": None, "links": []},
        "proposed_claims": claims,
        "extraction_quality": {"confidence": 0.9, "missing_fields": [], "needs_human_review": False},
    }


@contextmanager
def mock_environment() -> Iterator[None]:
    """Make the run genuinely offline: stub the L1b judge and L2 model, block all HTTP."""

    def blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network access attempted in --mock mode")

    low = SemanticAssessment(risk="low", decision="allow", findings=[])
    with (
        mock.patch.object(requests, "post", blocked),
        mock.patch.object(requests, "get", blocked),
        mock.patch.object(requests.Session, "request", blocked),
        mock.patch.object(hooks, "assess_semantic_injection_risk", lambda *_a, **_k: low),
        mock.patch.object(pipeline, "call_model", mock_l2),
    ):
        yield


@contextmanager
def record_l2_outputs(sink: list[dict[str, Any]]) -> Iterator[None]:
    """Record every raw L2 response (including targeted retries) for stage tracing."""
    inner: Callable[..., dict[str, Any]] = pipeline.call_model

    def recording(messages: list[dict[str, str]], model: str | None = None) -> dict[str, Any]:
        out = inner(messages, model)
        sink.append(out)
        return out

    with mock.patch.object(pipeline, "call_model", recording):
        yield


# --------------------------------------------------------------------------------------
# Running a resume through the real intake pipeline
# --------------------------------------------------------------------------------------


@dataclass
class IntakeRecord:
    candidate_id: str
    outcome: str  # verified | verified_with_flag | manual_review | quarantined | error
    result: PipelineResult | None = None
    report: dict[str, Any] = field(default_factory=dict)
    handoff: RankingHandoff | None = None
    l2_outputs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def profile(self) -> VerifiedProfile | None:
        if self.handoff is not None and self.handoff.profile.facts:
            return self.handoff.profile
        return None

    @property
    def eligible(self) -> bool:
        return self.profile is not None

    def canonical_spans(self) -> tuple[SourceSpan, ...]:
        raw_spans = self.report.get("details", {}).get("spans", [])
        return tuple(
            SourceSpan.from_l0(
                raw,
                raw_spans[idx - 1]["span_id"] if idx else None,
                raw_spans[idx + 1]["span_id"] if idx + 1 < len(raw_spans) else None,
            )
            for idx, raw in enumerate(raw_spans)
            if raw.get("span_id")
        )

    def redacted_spans(self) -> tuple[tuple[SourceSpan, ...], tuple[PIIRedaction, ...]]:
        return redact_source_spans(self.canonical_spans())


def run_intake(path: Path, candidate_id: str, *, model: str, l3_verifier: str) -> IntakeRecord:
    """Resume file -> L0..L3 -> ranking handoff, mirroring ``workflow.intake.process_intake``."""
    report: dict[str, Any] = {}
    l2_outputs: list[dict[str, Any]] = []
    try:
        with record_l2_outputs(l2_outputs):
            result = normalize_resume(
                path, model=model, candidate_id=candidate_id, show_progress=False,
                l3_verifier=l3_verifier,  # type: ignore[arg-type]
                on_stage=lambda _stage: None, on_forensics=report.update,
            )
    except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
        return IntakeRecord(candidate_id, "error", report=report, l2_outputs=l2_outputs,
                            error=f"{type(exc).__name__}: {exc}")

    assessment = result.security_assessment or SecurityAssessment(
        risk="low", injection_risk_score=0, decision="allow")
    overall = max(
        [assessment.risk, report.get("risk_level", "low"),
         *[issue["severity"] for issue in report.get("issues", [])]],
        key=lambda value: RISK_ORDER.get(value, 0),
    )
    if overall not in RISK_ORDER:
        overall = assessment.risk
    mandatory = result.requires_human_review or overall == "high"
    outcome = result.status if result.status == "quarantined" else "manual_review"
    handoff = None
    if result.status in {"normalized", "normalized_with_flag"} and result.profile:
        outcome = "verified_with_flag" if mandatory or result.status == "normalized_with_flag" else "verified"
        handoff = to_ranking_profile(result.profile, assessment, forensic_report=report,
                                     intake_status=outcome, requires_human_review=mandatory)
        if not handoff.profile.facts:
            outcome = "manual_review"
    return IntakeRecord(candidate_id, outcome, result, report, handoff, l2_outputs)


def runtime_context(mock_mode: bool, model: str | None, l3_verifier: str) -> dict[str, Any]:
    """Model and pipeline configuration to record in the results (never any credential)."""
    if mock_mode:
        return {
            "mode": "mock", "model": MOCK_MODEL, "matcher": MOCK_MATCHER_VERSION,
            "l3_verifier": "deterministic", "network": "blocked",
            "stand_ins": ["L1b semantic judge (always low risk)", "L2 extractor (verbatim line copier)",
                          "Matching Agent (literal option mention)"],
            "production_code_used": ["L0 forensics", "L1a rules", "PII redaction", "L3 deterministic verifier",
                                     "ranking adapter", "ranking.score_pool"],
        }
    from agentic_talent_screener.llm import default_llm_model

    return {
        "mode": "live", "model": model or default_llm_model(), "matcher": "llm-matcher-v1",
        "l3_verifier": l3_verifier,
        "sampling": "provider defaults; the project client does not pin temperature or seed",
        "production_code_used": ["L0 forensics", "L1a rules", "L1b LLM judge", "L2 extractor",
                                 "PII redaction", f"L3 {l3_verifier} verifier", "ranking adapter",
                                 "LLMMatcher", "ranking.score_pool"],
    }


def write_json(path: Path, data: Any) -> None:
    import json

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def update_experiment_metadata(output_dir: Path, section: str, payload: dict[str, Any]) -> Path:
    """Merge ``section`` into ``experiment_metadata.json`` inside ``output_dir``."""
    import json

    meta_path = output_dir / "experiment_metadata.json"
    existing: dict[str, Any] = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except ValueError:
            existing = {}
    existing["schema_version"] = 1
    existing["updated_at"] = utc_now()
    existing["environment"] = environment_metadata()
    existing[section] = payload
    mode = payload.get("mode")
    if isinstance(mode, str) and mode:
        runs_by_mode = existing.setdefault("runs_by_mode", {})
        if isinstance(runs_by_mode, dict):
            mode_bucket = runs_by_mode.setdefault(mode, {})
            if isinstance(mode_bucket, dict):
                mode_bucket[section] = payload
    write_json(meta_path, existing)
    return meta_path


def stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
