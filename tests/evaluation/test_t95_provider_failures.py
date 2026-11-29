"""T95: a provider failure (empty or truncated reply) is infrastructure, never a screening outcome.

Paid run m2-planA-1 scored three clean resumes as L2 false positives because one L2 call came back empty
(finish_reason=length): the intake turns that into a manual review, the failed call is never cached, so the replay
(where a later pass had cached the call) scored them instead and missed their matcher prompts. The eval adapter now
retries the candidate (cache hits make that cheap) and, if the provider keeps failing, leaves it unfinished.
"""

from __future__ import annotations

import socket

import pytest
from test_e11_claims import FREE
from test_t93_intake_adapter import NliFake, chat_for, pdf

from agentic_talent_screener import llm
from agentic_talent_screener.evaluation.jds import synthetic_jds
from agentic_talent_screener.evaluation.systems import PROVIDER_RETRIES, UNFINISHED, FullPipeline
from agentic_talent_screener.ranking import matching


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.chdir(tmp_path)


class Flaky(NliFake):
    """Fails the first ``fail`` calls of one schema with the error llm.py raises for an empty reply."""

    def __init__(self, schema: str, fail: int) -> None:
        super().__init__()
        self.flaky_schema, self.left, self.matcher_calls = schema, fail, 0

    def __call__(self, messages, *, schema, schema_name, model=None, **kw):
        if schema_name == "semantic_matches":
            self.matcher_calls += 1
            if self.flaky_schema == schema_name and self.left > 0:
                self.left -= 1
                raise RuntimeError("OpenRouter response had no message content")
            return {"matches": []}
        if schema_name == self.flaky_schema and self.left > 0:
            self.left -= 1
            raise RuntimeError("OpenRouter response had no message content")
        return super().__call__(messages, schema=schema, schema_name=schema_name, model=model, **kw)


def run(tmp_path, fake):
    chat, store = chat_for(tmp_path, fake)
    out = FullPipeline(chat, matcher=matching.LLMMatcher(FREE), model=FREE, l3="deterministic").score(
        [pdf(tmp_path)], synthetic_jds(1, 0)[0])
    store.close()
    return out


def test_an_empty_l2_reply_is_retried_not_scored_as_an_l2_flag(tmp_path):
    out = run(tmp_path, Flaky("l2_resume_extraction", 1))
    assert not out.unranked and out.scores, out.unranked
    assert not out.flags  # no L2 false positive from a transient failure


def test_a_retried_run_equals_a_run_without_the_failure(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    clean = run(tmp_path / "a", Flaky("l2_resume_extraction", 0))
    flaky = run(tmp_path / "b", Flaky("l2_resume_extraction", 1))
    assert clean.scores == flaky.scores and clean.unranked == flaky.unranked


def test_a_persistent_provider_failure_is_unfinished_not_a_flag(tmp_path):
    out = run(tmp_path, Flaky("l2_resume_extraction", 99))
    (why,) = out.unranked.values()
    assert why.startswith(UNFINISHED) and "provider failure" in why
    assert not out.scores and not out.records and not out.flags
    assert out.unfinished_ids() == list(out.unranked)


def test_a_matcher_provider_failure_is_retried_not_a_scoring_error(tmp_path):
    fake = Flaky("semantic_matches", 1)
    out = run(tmp_path, fake)
    assert out.scores and not out.unranked
    assert fake.matcher_calls == 2


def test_a_persistent_matcher_failure_stops_the_run_as_infrastructure(tmp_path):
    from agentic_talent_screener.evaluation.systems import InfrastructureError

    with pytest.raises(InfrastructureError, match="matcher provider failure"):
        run(tmp_path, Flaky("semantic_matches", 99))


def test_retries_are_bounded(tmp_path):
    fake = Flaky("l2_resume_extraction", 99)
    run(tmp_path, fake)
    assert 99 - fake.left == PROVIDER_RETRIES + 1
