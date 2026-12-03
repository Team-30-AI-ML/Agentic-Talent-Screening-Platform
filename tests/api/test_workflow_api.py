import logging
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pymupdf
import pytest
from fastapi.testclient import TestClient

from agentic_talent_screener import job_analysis, llm
from agentic_talent_screener.api import create_app
from agentic_talent_screener.api.config import Settings
from agentic_talent_screener.ranking.config import ScoringConfig
from agentic_talent_screener.ranking.schemas import CandidateMatches, RequirementProfile
from agentic_talent_screener.resume_intake.pipeline import PipelineResult
from agentic_talent_screener.workflow import intake, requirements, scoring, worker
from agentic_talent_screener.workflow.storage import Store
from agentic_talent_screener.workflow.worker import LeaseLost, claim, run_once

JOBS = "/api/v1/jobs"


def post(client, path, status=202, **kwargs):
    headers = {"Idempotency-Key": uuid4().hex, **kwargs.pop("headers", {})}
    result = client.post(path, headers=headers, **kwargs)
    assert result.status_code == status, result.text
    return result


def get(client, path):
    result = client.get(path)
    assert result.status_code == 200, result.text
    return result.json()


def save(client, path, data):
    result = client.put(path, json=data)
    assert result.status_code == 200, result.text
    return result.json()


@pytest.fixture
def clients(tmp_path, monkeypatch):
    settings = Settings(
        workflow_db=tmp_path / "workflow.sqlite3",
        log_dir=tmp_path / "logs",
        workflow_tokens={"hr": "fixture-token", "other": "fixture-other"},
    )
    client = TestClient(create_app(settings), headers={"Authorization": "Bearer fixture-token"})
    store = Store(settings.workflow_db)

    def draft(text, *, profile_id, reasoning):
        assert "Python" in text
        assert reasoning is False
        return RequirementProfile.model_validate({
            "profile_id": profile_id, "version": 1, "role_title": "Python engineer", "requirements": [{
                "requirement_id": "r1", "statement": "Python", "kind": "skill",
                "options": [{"option_id": "r1.o1", "text": "Python"}], "priority": "M", "weight": 5,
                "provenance": "jd_qualification", "quote": "Python", "flags": ["Check scope"],
            }, {
                "requirement_id": "r2", "statement": "Testing", "kind": "skill",
                "options": [{"option_id": "r2.o1", "text": "Testing"}], "priority": "P", "weight": 2,
                "provenance": "model_suggestion", "rationale": "Testing helps maintain the service.",
            }],
        })

    def normalize(path, *, model, candidate_id, show_progress, on_stage, on_forensics):
        case = path.read_text()
        on_stage("document_safety")
        if case == "invalid":
            on_forensics({"issues": [{"code": "UNSUPPORTED_FILE_TYPE", "severity": "high"}]})
            return PipelineResult(status="quarantined", stopped_at="L0_DOC_FORENSICS", resume_sha256="x")
        excluded = "Never use this excluded span as evidence"
        if case in ("short_duration", "enough_duration"):
            amount = "5+ years" if case == "short_duration" else "12+ years"
            duration_quotes = (amount, "of experience in", "Python")
            duration_spans = [
                {"span_id": f"p1:s{i:04d}", "quote": quote}
                for i, quote in enumerate(duration_quotes, start=1)
            ]
            on_forensics({"details": {"spans": [
                {"span_id": span["span_id"], "page": 1, "visibility": "visible", "text": span["quote"]}
                for span in duration_spans
            ]}})
            return PipelineResult.model_validate({
                "status": "normalized", "stopped_at": "L3_EVIDENCE_VERIFIER", "resume_sha256": "x",
                "profile": {
                    "blind_candidate_id": candidate_id, "extraction_confidence": 1,
                    "facts": [{"fact_id": "f1", "kind": "experience", "statement": " ".join(duration_quotes),
                               "evidence_level": "E3", "source_spans": duration_spans}],
                },
            })
        on_forensics({
            "details": {"spans": [
                {"span_id": "p1:s0001", "page": 1, "visibility": "visible", "text": "Built Python tools"},
                {"span_id": "p1:s0002", "page": 1, "visibility": "hidden" if case == "hold" else "visible", "text": excluded},
            ]},
            "issues": [{"code": "PDF_NONVISIBLE_TEXT", "severity": "medium"}] if case == "hold" else [],
        })
        for stage in ("injection_detection", "extraction", "evidence_verification"):
            on_stage(stage)
        return PipelineResult.model_validate({
            "status": "normalized_with_flag" if case == "hold" else "normalized",
            "stopped_at": "L3_EVIDENCE_VERIFIER", "resume_sha256": "x",
            "requires_human_review": case == "hold",
            "sanitised_span_ids": ["p1:s0002"] if case == "hold" else [],
            "profile": {
                "blind_candidate_id": candidate_id, "extraction_confidence": 1,
                "facts": [{"fact_id": "f1", "kind": "skill", "statement": "Python", "evidence_level": "E4" if case == "hold" else "E3",
                           "source_spans": [{"span_id": "p1:s0001", "quote": "Built Python tools"}]}],
            },
        })

    class Matcher:
        def __init__(self, model):
            self.version = f"fixture-matcher:{model}"

        def match(self, candidate, profile):
            assert "quote" not in candidate.facts[0].model_dump()
            if candidate.candidate_id == "C-0003":
                raise RuntimeError("Provider diagnostic must stay private")
            return CandidateMatches.model_validate({
                "candidate_id": candidate.candidate_id, "profile_id": profile.profile_id,
                "profile_version": profile.version, "matcher_version": self.version,
                "matches": [{"option_id": "r1.o1", "fact_id": "f1", "relation": "equivalent"}],
            })

    monkeypatch.setattr(requirements, "draft_requirement_profile", draft)
    monkeypatch.setattr(intake, "normalize_resume", normalize)
    monkeypatch.setattr(scoring, "LLMMatcher", Matcher)
    return client, store, settings


def create(client, store):
    files = {"file": ("job.txt", b"Python developer")}
    headers = {"Idempotency-Key": "new-job"}
    created = post(client, JOBS, files=files, headers=headers)
    assert post(client, JOBS, files=files, headers=headers).json() == created.json()
    post(client, JOBS, status=409, files={"file": ("job.txt", b"Another role")}, headers=headers)
    job = f"{JOBS}/{created.json()['job_id']}"
    assert get(client, created.headers["location"])["status"] == "queued"
    assert run_once(store)
    draft = get(client, f"{job}/requirement-draft")
    assert draft["status"] == "ready"
    assert get(client, f"{job}/job-descriptions/{draft['jd_id']}")["text"] == "Python developer"
    return job, draft


def approve(client, job, draft):
    return post(client, f"{job}/requirement-draft/approve", status=201,
                json={"expected_revision": draft["revision"]}).json()


def acknowledged(client, job, draft):
    flags = [flag for criterion in draft["requirements"] for flag in criterion["flags"]]
    return save(client, f"{job}/requirement-draft", {
        "expected_revision": draft["revision"], "role_title": draft["role_title"],
        "requirements": draft["requirements"], "flag_reviews": [
            {"flag_id": flag["flag_id"], "disposition": "acknowledged"} for flag in flags
        ],
    })


def upload(client, job, *cases, **fields):
    return post(client, f"{job}/resume-batches", data={"profile_version": 1, **fields},
                files=[("files", ("resume.txt", case.encode())) for case in cases])


def score(client, job):
    plan = get(client, f"{job}/score-plan")
    return post(client, f"{job}/scoring-runs", json={"plan_token": plan["plan_token"]}).headers["location"]


def test_workflow_preserves_ranking_and_shortlist_history(clients):
    client, store, settings = clients
    job, draft = create(client, store)
    post(client, f"{job}/resume-batches", status=409, data={"profile_version": 1},
         files={"files": ("resume.txt", b"clean")})
    post(client, f"{job}/requirement-draft/approve", status=422, json={"expected_revision": draft["revision"]})
    assert approve(client, job, acknowledged(client, job, draft))["version"] == 1

    batch = upload(client, job, "clean", "hold", "clean")
    assert [item["status"] for item in batch.json()["files"]] == ["processing"] * 3
    assert run_once(store)
    plan = get(client, f"{job}/score-plan")
    assert (plan["mode"], plan["to_score_count"], plan["excluded_counts"]) == ("full", 1, {"processing": 2})
    first_run = score(client, job)
    assert get(client, first_run)["status"] == "queued"
    assert all(run_once(store) for _ in range(3))
    first = get(client, job)
    rank_v1 = f"{job}/rankings/{first['current_ranking_id']}"
    assert get(client, rank_v1)["unranked_counts"] == {"processing": 2}

    candidate = f"{job}/candidates/C-0002"
    held = get(client, candidate)
    assert held["status"] == "review_required"
    attempt = f"{candidate}/intake-attempts/{held['attempt_id']}"
    packet = get(client, f"{attempt}/audit")
    assert packet["findings"][0]["spans"][0]["span_id"] == "p1:s0002"
    assert "excluded span" in get(client, packet["findings"][0]["spans"][0]["excerpt_href"])["excerpt"]
    post(client, f"{candidate}/review-dispositions", status=201, json={
        "expected_revision": held["revision"], "attempt_id": held["attempt_id"],
        "action": "clear_for_scoring", "reason": "Reviewed the retained evidence.",
    })
    assert get(client, candidate)["status"] == "ready_to_score"

    proposal = f"{job}/shortlist-proposals/{first['current_proposal_id']}"
    saved = save(client, proposal, {
        "expected_revision": get(client, proposal)["revision"], "size": 1,
        "overrides": [{"candidate_id": "C-0001", "action": "include", "reason": "Keep this verified applicant."}],
    })
    approval = post(client, f"{proposal}/approve", status=201, json={"expected_revision": saved["revision"]})
    approved_href = approval.headers["location"]
    assert approval.json()["approved_member_ids"] == ["C-0001"]
    assert get(client, f"{approved_href}/export?format=json")["ranking_id"] == first["current_ranking_id"]

    plan = get(client, f"{job}/score-plan")
    assert (plan["mode"], plan["to_score_count"], plan["reuse_count"]) == ("incremental", 2, 1)
    second_run = score(client, job)
    assert run_once(store)
    assert get(client, second_run)["status"] == "completed_with_errors"
    restarted = TestClient(create_app(settings), headers=client.headers)
    second = get(restarted, job)
    assert second["last_approved_shortlist_id"] == approval.json()["shortlist_id"]
    new_rank = f"{job}/rankings/{second['current_ranking_id']}"
    rows = get(restarted, f"{new_rank}/candidates")["items"]
    assert [row["candidate_id"] for row in rows] == ["C-0002", "C-0001", "C-0003"]
    assert rows[-1]["reason_code"] == "scoring_failed" and "fit_score" not in rows[-1]
    evidence = get(client, f"{new_rank}/candidates/C-0002")
    assert evidence["assessments"][0]["assessment"] == "met" and "counterfactual_delta" not in evidence
    assert evidence["assessments"][0]["deciding"]["page"] == 1
    assert get(client, rank_v1)["unranked_count"] == 2

    next_proposal = f"{job}/shortlist-proposals/{second['current_proposal_id']}"
    view = get(client, next_proposal)
    assert view["effective_member_ids"] == ["C-0002"]
    assert view["comparison"]["computed_top_n"]["entered"] == [
        {"candidate_id": "C-0002", "old_rank": None, "new_rank": 1}
    ]
    post(client, f"{next_proposal}/approve", status=409, json={"expected_revision": view["revision"]})
    view = save(client, next_proposal, {
        "expected_revision": view["revision"], "size": 1,
        "prior_override_decisions": [{"override_id": view["prior_overrides"][0]["override_id"], "decision": "drop"}],
    })
    approved = post(client, f"{next_proposal}/approve", status=201, json={"expected_revision": view["revision"]}).json()
    assert approved["supersedes_shortlist_id"] == approval.json()["shortlist_id"]
    assert approved["approved_member_ids"] == ["C-0002"]
    assert get(client, approved_href)["approved_member_ids"] == ["C-0001"]

    draft = post(client, f"{job}/requirement-draft", status=201, json={"base_version": 1}).json()
    assert get(client, job)["current_ranking_id"] == second["current_ranking_id"]
    assert approve(client, job, draft)["version"] == 2
    assert get(client, job)["ranking_state"] == "rescore_required"
    plan = get(client, f"{job}/score-plan")
    assert plan["mode"] == "full" and plan["reuse_count"] == 0
    assert get(client, new_rank)["profile_version"] == 1


def test_delete_job_is_owner_only_and_removes_only_that_jobs_data(clients):
    client, store, _ = clients
    job, draft = create(client, store)
    job_id = job.rsplit("/", 1)[-1]
    approve(client, job, acknowledged(client, job, draft))
    upload(client, job, "clean")
    assert run_once(store)
    run_location = score(client, job)
    assert run_once(store)
    assert get(client, run_location)["status"] == "completed"

    with store.transaction(write=True) as db:
        db.execute("INSERT INTO actors VALUES ('other', 'workflow_bearer', 'other', NULL)")
        db.execute("INSERT INTO job_permissions VALUES (?, 'other', 'read')", (job_id,))

    other = TestClient(client.app, headers={"Authorization": "Bearer fixture-other"})
    denied = other.delete(job)
    assert denied.status_code == 403
    assert get(other, job)["job_id"] == job_id

    deleted = client.delete(job)
    assert deleted.status_code == 200
    assert deleted.json() == {"job_id": job_id, "deleted": True}
    assert client.get(job).status_code == 404

    with store.transaction() as db:
        tables = db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for row in tables:
            table = row["name"]
            columns = {column["name"] for column in db.execute(f'PRAGMA table_info("{table}")')}
            if "job_id" in columns:
                assert db.execute(f'SELECT 1 FROM "{table}" WHERE job_id = ? LIMIT 1', (job_id,)).fetchone() is None


def test_job_delete_waits_for_running_intake(clients):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    upload(client, job, "clean")
    assert claim(store) is not None

    denied = client.delete(job)
    assert denied.status_code == 409
    assert denied.json()["code"] == "JOB_PROCESSING"
    assert get(client, job)["job_id"] == job.rsplit("/", 1)[-1]


def test_delete_resumes_singly_and_in_bulk_before_scoring(clients):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    batch = upload(client, job, "clean", "hold", "clean")
    for _ in batch.json()["files"]:
        assert run_once(store)
    candidate_ids = [row["candidate_id"] for row in batch.json()["files"]]

    single = client.request("DELETE", f"{job}/candidates", json={"candidate_ids": [candidate_ids[0]]})
    assert single.status_code == 200, single.text
    assert single.json()["deleted_candidate_ids"] == [candidate_ids[0]]
    bulk = client.request("DELETE", f"{job}/candidates", json={"candidate_ids": candidate_ids[1:]})
    assert bulk.status_code == 200, bulk.text
    assert bulk.json()["deleted_count"] == 2
    assert get(client, f"{job}/candidates")["items"] == []
    assert get(client, f"{job}/resume-batches")["items"] == []

    with store.transaction() as db:
        for table_row in db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ):
            table = table_row["name"]
            columns = {column["name"] for column in db.execute(f'PRAGMA table_info("{table}")')}
            if {"job_id", "candidate_id"} <= columns:
                for candidate_id in candidate_ids:
                    assert db.execute(
                        f'SELECT 1 FROM "{table}" WHERE (job_id, candidate_id) = (?, ?) LIMIT 1',
                        (job.rsplit("/", 1)[-1], candidate_id),
                    ).fetchone() is None


def test_delete_ranked_resume_redacts_history_and_reranks_with_saved_scores(clients, monkeypatch):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    batch = post(client, f"{job}/resume-batches", data={"profile_version": 1},
                 files=[("files", ("resume.txt", b"clean"))] * 2, headers={"Idempotency-Key": "initial-batch"})
    assert run_once(store) and run_once(store)
    removed, remaining = [file["candidate_id"] for file in batch.json()["files"]]
    run_location = score(client, job)
    assert run_once(store)
    ranking_id = get(client, run_location)["ranking_id"]
    ranking = f"{job}/rankings/{ranking_id}"
    assert get(client, f"{ranking}/candidates/{removed}")["rank"] == 1
    assert get(client, f"{ranking}/candidates/{remaining}")["rank"] == 2
    assert get(client, f"{job}/candidates/{removed}")["actions"]["delete_resume"]["allowed"]
    proposal = f"{job}/shortlist-proposals/{get(client, job)['current_proposal_id']}"
    reason = "Private reviewer reason for the removed candidate."
    edited = save(client, proposal, {"expected_revision": get(client, proposal)["revision"], "size": 1,
                                     "overrides": [{"candidate_id": removed, "action": "include", "reason": reason}]})
    approval_body = {"expected_revision": edited["revision"]}
    approval_headers = {"Idempotency-Key": "initial-approval"}
    approval = post(client, f"{proposal}/approve", status=201, headers=approval_headers, json=approval_body)
    shortlist = approval.headers["location"]
    assert approval.json()["approved_member_ids"] == [removed]
    next_proposal = post(client, f"{ranking}/shortlist-proposals", status=201, json={})
    draft_path = next_proposal.headers["location"]
    prior_id = next_proposal.json()["prior_overrides"][0]["override_id"]
    draft_view = save(client, draft_path, {"expected_revision": next_proposal.json()["revision"], "size": 1,
                                          "prior_override_decisions": [{"override_id": prior_id, "decision": "reconfirm"}]})

    reply = client.delete(f"{job}/candidates/{removed}")
    assert reply.status_code == 200 and reply.json()["ranking_invalidated"]
    assert client.get(f"{job}/candidates/{removed}").status_code == 404
    assert client.get(f"{ranking}/candidates/{removed}").status_code == 404
    assert get(client, f"{ranking}/candidates/{remaining}")["rank"] == 2
    assert get(client, ranking)["redacted"]
    assert get(client, job)["ranking_state"] == "rerank_required"
    assert get(client, job)["current_ranking_id"] is None
    assert get(client, draft_path)["status"] == "superseded"
    assert get(client, draft_path)["prior_override_decisions"] == []
    post(client, f"{draft_path}/approve", status=409, json={"expected_revision": draft_view["revision"]})

    snapshot = get(client, shortlist)
    assert snapshot["approved_member_ids"] == snapshot["top_n_ids"] == snapshot["overrides"] == []
    assert snapshot["redacted"]
    assert get(client, f"{shortlist}/export?format=json")["redacted"]
    audit_packet = get(client, f"{shortlist}/audit")
    assert reason not in str(audit_packet)
    assert any(event["event_type"] == "resumes_deleted" for event in audit_packet["events"])
    replay = post(client, f"{proposal}/approve", status=409, headers=approval_headers, json=approval_body)
    assert replay.json()["code"] == "RESPONSE_REDACTED" and reason not in replay.text
    replay = post(client, f"{job}/resume-batches", status=409, data={"profile_version": 1},
                  files=[("files", ("resume.txt", b"clean"))] * 2, headers={"Idempotency-Key": "initial-batch"})
    assert replay.json()["code"] == "RESPONSE_REDACTED"
    assert [item["candidate_id"] for item in get(client, f"{job}/candidates")["items"]] == [remaining]

    plan = get(client, f"{job}/score-plan")
    assert (plan["can_start"], plan["rerank_required"], plan["reuse_count"], plan["to_score_count"]) == (True, True, 1, 0)
    monkeypatch.setattr(scoring.LLMMatcher, "match", lambda *_: pytest.fail("Re-rank must reuse the saved score"))
    rerank_location = score(client, job)
    assert run_once(store)
    rerank = get(client, rerank_location)
    assert rerank["ranking_id"] != ranking_id
    assert (rerank["reused_count"], rerank["scored_count"]) == (1, 0)
    row = get(client, f"{job}/rankings/{rerank['ranking_id']}/candidates/{remaining}")
    assert row["rank"] == 1 and not get(client, f"{job}/rankings/{rerank['ranking_id']}")["redacted"]
    assert get(client, job)["ranking_state"] == "current"
    assert get(client, job)["last_approved_shortlist_id"] == approval.json()["shortlist_id"]
    assert not get(client, f"{job}/score-plan")["can_start"]
    with store.transaction() as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for table in ("resume_payloads", "verified_profiles", "candidate_scores", "ranking_rows", "shortlist_members"):
            assert db.execute(f"SELECT 1 FROM {table} WHERE candidate_id = ?", (removed,)).fetchone() is None


@pytest.mark.parametrize("running", [False, True])
def test_resume_delete_requires_upload_access_and_cancels_intake(clients, running):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    batch = upload(client, job, "clean")
    candidate_id = batch.json()["files"][0]["candidate_id"]
    job_id = job.rsplit("/", 1)[-1]
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO actors VALUES ('other', 'workflow_bearer', 'other', NULL)")
        db.execute("INSERT INTO job_permissions VALUES (?, 'other', 'read')", (job_id,))

    other = TestClient(client.app, headers={"Authorization": "Bearer fixture-other"})
    denied = other.request("DELETE", f"{job}/candidates", json={"candidate_ids": [candidate_id]})
    assert denied.status_code == 403
    assert other.delete(f"{job}/candidates/{candidate_id}").status_code == 403

    picked = claim(store) if running else None
    path = f"{job}/candidates/{candidate_id}"
    assert get(client, path)["actions"]["delete_resume"]["allowed"]
    assert client.delete(path).status_code == 200
    assert client.get(path).status_code == 404
    if running:
        assert picked is not None
        task, process = picked
        with pytest.raises(LeaseLost):
            process(task)
    assert not run_once(store)
    assert upload(client, job, "clean").json()["files"][0]["candidate_id"] != candidate_id


@pytest.mark.parametrize("running", [False, True])
def test_delete_fences_an_active_scoring_run(clients, running):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    removed, remaining = [item["candidate_id"] for item in upload(client, job, "clean", "clean").json()["files"]]
    assert run_once(store) and run_once(store)
    old_plan = get(client, f"{job}/score-plan")
    old_run = score(client, job)
    picked = claim(store) if running else None
    deleted = client.delete(f"{job}/candidates/{removed}")
    assert deleted.status_code == 200 and deleted.json()["cancelled_run_ids"] == [old_run.rsplit("/", 1)[-1]]
    cancelled = get(client, old_run)
    assert (cancelled["status"], cancelled["ranking_id"], cancelled["error"]["code"]) == ("failed", None, "POOL_CHANGED")
    if running:
        assert picked is not None
        task, process = picked
        with pytest.raises(LeaseLost):
            process(task)
    post(client, f"{job}/scoring-runs", status=409, json={"plan_token": old_plan["plan_token"]})
    new_run = score(client, job)
    assert run_once(store)
    ranking_id = get(client, new_run)["ranking_id"]
    assert [row["candidate_id"] for row in get(client, f"{job}/rankings/{ranking_id}/candidates")["items"]] == [remaining]


def test_deleted_candidate_cannot_write_a_score_after_matching_returns(clients, monkeypatch):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    removed, remaining = [item["candidate_id"] for item in upload(client, job, "clean", "clean").json()["files"]]
    assert run_once(store) and run_once(store)
    old_run = score(client, job)
    entered, release = Event(), Event()
    original_match = scoring.LLMMatcher.match

    def slow_match(self, candidate, profile):
        if candidate.candidate_id == removed:
            entered.set()
            assert release.wait(timeout=10)
        return original_match(self, candidate, profile)

    monkeypatch.setattr(scoring.LLMMatcher, "match", slow_match)
    with ThreadPoolExecutor() as workers:
        old_worker = workers.submit(run_once, store)
        try:
            assert entered.wait(timeout=10)
            assert client.delete(f"{job}/candidates/{removed}").status_code == 200
            new_run = score(client, job)
            assert run_once(store)
        finally:
            release.set()
        assert old_worker.result(timeout=10)
    assert get(client, old_run)["ranking_id"] is None
    ranking_id = get(client, new_run)["ranking_id"]
    assert get(client, job)["current_ranking_id"] == ranking_id
    assert [row["candidate_id"] for row in get(client, f"{job}/rankings/{ranking_id}/candidates")["items"]] == [remaining]


def test_delete_only_ranked_resume_allows_empty_rerank_and_never_reuses_id(clients):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    candidate = upload(client, job, "clean").json()["files"][0]["candidate_id"]
    assert run_once(store)
    score(client, job)
    assert run_once(store)
    assert client.delete(f"{job}/candidates/{candidate}").status_code == 200
    run = score(client, job)
    assert run_once(store)
    ranking = get(client, f"{job}/rankings/{get(client, run)['ranking_id']}")
    assert ranking["ranked_count"] == 0
    assert get(client, job)["ranking_state"] == "current"
    new_id = upload(client, job, "clean").json()["files"][0]["candidate_id"]
    assert new_id != candidate
    assert client.delete(f"{job}/candidates/{new_id}").json()["ranking_invalidated"] is False
    assert get(client, job)["ranking_state"] == "current"


@pytest.mark.parametrize("gate_floor", [0.5, 1.0])
def test_duration_changes_mandatory_coverage_and_ranking_evidence(clients, monkeypatch, gate_floor):
    # With a floor of 1 the scores tie and mandatory coverage still decides the order.
    monkeypatch.setattr(scoring, "DEFAULT_CONFIG", ScoringConfig(gate_floor=gate_floor))
    client, store, _ = clients
    job, draft = create(client, store)
    draft["requirements"][0].update(kind="experience", min_years=12, min_evidence=3)
    approve(client, job, acknowledged(client, job, draft))

    upload(client, job, "short_duration", "enough_duration")
    assert run_once(store) and run_once(store)
    run = score(client, job)
    assert run_once(store)
    ranking_id = get(client, run)["ranking_id"]
    path = f"{job}/rankings/{ranking_id}/candidates"
    short = get(client, f"{path}/C-0001")
    enough = get(client, f"{path}/C-0002")
    assert (short["rank"], enough["rank"]) == (2, 1)
    assert (short["mandatory_coverage"], enough["mandatory_coverage"]) == (0, 1)
    assert (short["fit_score"], enough["fit_score"]) == (0.75 * gate_floor, 0.75)
    assessment = short["assessments"][0]
    assert assessment["assessment"] == "not_met" and assessment["evidence_met"]
    assert assessment["gap"] == "12-year minimum not established"
    assert assessment["credit"] == enough["assessments"][0]["credit"] == 0.75
    duration = assessment["deciding"]["duration"]
    assert duration["reported"] == "5+ years" and duration["lower_bound_months"] == 60
    assert duration["upper_bound_months"] is None
    assert [(span["quote"], span["page"]) for span in duration["spans"]] == [
        ("5+ years", 1), ("of experience in", 1), ("Python", 1),
    ]


def test_quarantine_replacement_and_job_authorization(clients):
    client, store, settings = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    other = TestClient(create_app(settings), headers={"Authorization": "Bearer fixture-other"})
    assert other.get(job).status_code == 404
    assert other.get(JOBS).json()["items"] == []
    assert other.get(job, headers={"Authorization": "Bearer invalid"}).status_code == 401
    batch = upload(client, job, "invalid")
    assert run_once(store)
    candidate = f"{job}/candidates/C-0001"
    row = get(client, candidate)
    assert row["status"] == "quarantined"
    body = {"expected_revision": row["revision"], "attempt_id": row["attempt_id"]}
    post(client, f"{candidate}/intake-retries", status=409, json=body)
    post(client, f"{candidate}/review-dispositions", status=409,
         json={**body, "action": "clear_for_scoring", "reason": "Attempted clearance."})
    replacement = post(client, f"{candidate}/replacement-requests", status=201, json=body).json()
    upload(client, job, "clean", replacement_request_id=replacement["request_id"])
    assert run_once(store)
    assert get(client, candidate)["status"] == "ready_to_score"
    assert get(client, batch.headers["location"])["files"][0]["status"] == "quarantined"
    post(client, f"{job}/resume-batches", status=409, data={
        "profile_version": 1, "replacement_request_id": replacement["request_id"],
    }, files={"files": ("resume.txt", b"clean")})


@pytest.mark.parametrize("failure_code", ["L2_AGENT_UNAVAILABLE_OR_INVALID_JSON", "L2_SCHEMA_VALIDATION_FAILED"])
def test_l2_response_failures_are_retried_as_fresh_full_intake_runs(clients, monkeypatch, failure_code):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    original_normalize = intake.normalize_resume
    calls = []

    def normalize(path, *, model, candidate_id, show_progress, on_stage, on_forensics):
        calls.append(candidate_id)
        if len(calls) < 3:
            on_stage("document_safety")
            on_stage("injection_detection")
            on_stage("extraction")
            on_forensics({"issues": []})
            return PipelineResult(
                status="manual_review", stopped_at="L2_RESUME_AGENT", resume_sha256="x", events=[failure_code],
            )
        return original_normalize(
            path, model=model, candidate_id=candidate_id, show_progress=show_progress,
            on_stage=on_stage, on_forensics=on_forensics,
        )

    monkeypatch.setattr(intake, "normalize_resume", normalize)
    upload(client, job, "auto_retry")
    candidate = f"{job}/candidates/C-0001"

    assert run_once(store)
    waiting = get(client, candidate)
    assert waiting["status"] == "processing" and waiting["stage"] == "queued"
    assert not run_once(store), "A future automatic retry must not be claimed early."
    with store.transaction(write=True) as db:
        row = db.execute("SELECT automatic_retry_count, available_at FROM intake_attempts").fetchone()
        assert (row["automatic_retry_count"], row["available_at"] is not None) == (1, True)
        db.execute("UPDATE intake_attempts SET available_at = '2000-01-01T00:00:00+00:00'")

    assert run_once(store)
    with store.transaction(write=True) as db:
        assert db.execute("SELECT automatic_retry_count FROM intake_attempts").fetchone()[0] == 2
        db.execute("UPDATE intake_attempts SET available_at = '2000-01-01T00:00:00+00:00'")
    assert run_once(store)

    completed = get(client, candidate)
    assert completed["status"] == "ready_to_score"
    assert len(calls) == 3
    with store.transaction() as db:
        events = db.execute(
            "SELECT event_type FROM audit_events WHERE job_id = ? ORDER BY event_no", (job.rsplit("/", 1)[-1],)
        ).fetchall()
        assert [event["event_type"] for event in events].count("intake_automatic_retry_scheduled") == 2


def test_l2_retry_budget_exhaustion_holds_and_allows_manual_retry(clients, monkeypatch):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    calls = []

    def unavailable(_path, *, candidate_id, on_stage, on_forensics, **_kwargs):
        calls.append(candidate_id)
        on_stage("extraction")
        on_forensics({"issues": []})
        return PipelineResult(
            status="manual_review", stopped_at="L2_RESUME_AGENT", resume_sha256="x",
            events=["L2_AGENT_UNAVAILABLE_OR_INVALID_JSON"],
        )

    monkeypatch.setattr(intake, "normalize_resume", unavailable)
    upload(client, job, "always_unavailable")
    candidate = f"{job}/candidates/C-0001"
    for retry in range(4):
        assert run_once(store)
        if retry < 3:
            with store.transaction(write=True) as db:
                db.execute("UPDATE intake_attempts SET available_at = '2000-01-01T00:00:00+00:00'")

    held = get(client, candidate)
    assert held["status"] == "review_required"
    assert held["hold_code"] == "L2_AUTOMATIC_RETRIES_EXHAUSTED"
    assert held["actions"]["retry"]["allowed"] is True
    assert len(calls) == 4
    packet = get(client, f"{candidate}/intake-attempts/{held['attempt_id']}/audit")
    assert packet["provenance"]["automatic_l2_retry_count"] == 3
    assert packet["provenance"]["last_l2_failure_code"] == "L2_AGENT_UNAVAILABLE_OR_INVALID_JSON"
    retried = post(client, f"{candidate}/intake-retries", json={
        "expected_revision": held["revision"], "attempt_id": held["attempt_id"],
    }).json()
    assert retried["status"] == "processing"
    with store.transaction() as db:
        count = db.execute(
            """SELECT automatic_retry_count FROM intake_attempts
            WHERE job_id = ? AND candidate_id = ? AND attempt_id = ?""",
            (job.rsplit("/", 1)[-1], "C-0001", retried["attempt_id"]),
        ).fetchone()[0]
        assert count == 0


def test_l2_policy_violation_does_not_enter_automatic_retry_loop(clients, monkeypatch):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))

    def policy_failure(_path, *, on_stage, on_forensics, **_kwargs):
        on_stage("extraction")
        on_forensics({"issues": []})
        return PipelineResult(
            status="manual_review", stopped_at="L2_RESUME_AGENT", resume_sha256="x",
            events=["L2_OUTPUT_POLICY_VIOLATION"],
        )

    monkeypatch.setattr(intake, "normalize_resume", policy_failure)
    upload(client, job, "policy_failure")
    assert run_once(store)
    row = get(client, f"{job}/candidates/C-0001")
    assert row["status"] == "review_required"
    assert row["hold_code"] == "NO_USABLE_VERIFIED_PROFILE"
    assert row["actions"]["retry"]["allowed"] is False


def test_store_migrates_v1_intake_queue_for_automatic_retries(tmp_path):
    path = tmp_path / "workflow.sqlite3"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE intake_attempts (
            job_id TEXT NOT NULL,
            candidate_id TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            prior_attempt_id TEXT,
            trigger_kind TEXT NOT NULL,
            requested_by TEXT NOT NULL,
            state TEXT NOT NULL,
            stage TEXT NOT NULL,
            outcome TEXT,
            overall_risk TEXT,
            requires_review INTEGER NOT NULL DEFAULT 0,
            hold_code TEXT,
            retryable INTEGER NOT NULL DEFAULT 0,
            error_json TEXT,
            provenance_json TEXT,
            created_at TEXT NOT NULL,
            finished_at TEXT,
            lease_token TEXT,
            lease_until TEXT,
            PRIMARY KEY (job_id, candidate_id, attempt_id)
        );
        CREATE INDEX intake_queue ON intake_attempts(state, lease_until, created_at);
        PRAGMA user_version = 1;
    """)
    db.close()

    Store(path).initialize()
    db = sqlite3.connect(path)
    columns = {row[1] for row in db.execute("PRAGMA table_info(intake_attempts)")}
    assert {"available_at", "automatic_retry_count"} <= columns
    assert db.execute("PRAGMA user_version").fetchone()[0] == 2
    db.close()


def test_expired_task_lease_is_recovered_and_fenced(clients):
    client, store, settings = clients
    created = post(client, JOBS, files={"file": ("job.txt", b"Python developer")})
    task, _ = claim(store)
    with store.transaction(write=True) as db:
        db.execute("UPDATE requirement_drafts SET lease_until = '2000-01-01' WHERE job_id = ?",
                   (created.json()["job_id"],))
    assert run_once(Store(settings.workflow_db))
    with pytest.raises(LeaseLost):
        task.update(stage="draft_requirements")
    assert not run_once(store)
    assert get(client, created.headers["location"])["status"] == "ready"


def test_worker_reports_progress_while_waiting_on_the_agent(clients, monkeypatch, caplog):
    client, _, settings = clients
    created = post(client, JOBS, files={"file": ("job.txt", b"Python developer")})
    seen = Event()
    draft = requirements.draft_requirement_profile
    log = worker.LOGGER.info
    progress_messages = []

    def record(message, *args):
        log(message, *args)
        formatted = message % args
        if formatted.startswith("Workflow task progress:") and "stage=draft_requirements" in formatted:
            progress_messages.append(formatted)
            if len(progress_messages) == 2:
                seen.set()

    def slow_draft(*args, **kwargs):
        assert seen.wait(timeout=3), "A model call should not block worker progress logs."
        return draft(*args, **kwargs)

    monkeypatch.setattr(worker, "PROGRESS_INTERVAL", 0.02)
    monkeypatch.setattr(worker.LOGGER, "info", record)
    monkeypatch.setattr(requirements, "draft_requirement_profile", slow_draft)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["worker", "--once"])
    with caplog.at_level(logging.INFO, logger=worker.LOGGER.name):
        worker.main()

    assert get(client, created.headers["location"])["status"] == "ready"
    assert all(f"job_id={created.json()['job_id']}" in message for message in progress_messages)
    assert "Workflow task finished:" in caplog.text
    assert "Python developer" not in caplog.text
    file_log = (settings.log_dir / "worker.log").read_text()
    assert all(message in file_log for message in progress_messages)
    assert "Workflow task finished:" in file_log
    assert "Python developer" not in file_log


def test_worker_file_logs_explain_model_failure_without_request_or_response_text(clients, monkeypatch, caplog):
    client, _, settings = clients
    created = post(client, JOBS, files={"file": ("job.txt", b"Python developer")})
    response = llm.requests.Response()
    response.status_code = 200
    monkeypatch.setattr(response, "json", lambda: {
        "choices": [{"message": {"content": None, "reasoning": "private model output"}, "finish_reason": "length"}],
    })
    monkeypatch.chdir(settings.workflow_db.parent)
    monkeypatch.setenv("OPENROUTER_API_KEY", "private fixture credential")
    captured = []

    def post_model(*args, **kwargs):
        captured.append(kwargs["json"]["reasoning"])
        return response

    monkeypatch.setattr(llm.requests, "post", post_model)
    monkeypatch.setattr(requirements, "draft_requirement_profile", job_analysis.draft_requirement_profile)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["worker", "--once"])
    with caplog.at_level(logging.INFO):
        worker.main()

    failed = get(client, created.headers["location"])
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "PROCESSING_FAILED"
    assert captured == [{"enabled": False}]
    file_log = (settings.log_dir / "worker.log").read_text()
    assert "stage=draft_requirements" in file_log
    assert "purpose=job_analysis_draft" in file_log
    assert "reasoning_enabled=False" in file_log
    assert f"job_id={created.json()['job_id']}" in file_log
    assert "http_status=200" in file_log and "reason=missing_content" in file_log
    assert "finish_reason=length" in file_log and "error=RuntimeError at=llm.py:" in file_log
    for sensitive in ("Python developer", "private model output", "private fixture credential"):
        assert sensitive not in file_log and sensitive not in caplog.text


@pytest.mark.parametrize("extension", ["txt", "pdf"])
def test_worker_copies_draft_quotes_from_uploaded_jd_after_invalid_citation(clients, monkeypatch, extension):
    client, store, _ = clients
    quote = "3-5 years using Python."
    logistics = "Interviews take place over video."
    jd = f"Python engineer\n{quote}\n{logistics}"
    if extension == "pdf":
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), jd)
            data = pdf.tobytes()
    else:
        data = jd.encode("utf-8")
    created = post(client, JOBS, files={"file": (f"job.{extension}", data)})
    draft_path = created.headers["location"]
    output = {
        "role_title": "Python engineer",
        "requirements": [{
            "statement": "Python experience",
            "kind": "experience",
            "options": [{"text": "Python"}],
            "combine": "all_of",
            "priority": "M",
            "weight": 5,
            "provenance": "jd_qualification",
            "min_years": 3,
            "source_lines": {"start": 2, "end": 99},
        }],
        "not_used_for_scoring": [{"start": 3, "end": 3}],
    }
    monkeypatch.setattr(requirements, "draft_requirement_profile", job_analysis.draft_requirement_profile)
    repair = {"requirements": [{"requirement_number": 1, "source_lines": {"start": 2, "end": 99}}]}
    monkeypatch.setattr(job_analysis, "chat_json", lambda *args, schema_name, **kwargs: (
        repair if schema_name == "job_analysis_citation_repair" else output
    ))

    assert run_once(store)
    failed = get(client, draft_path)
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "DRAFT_SOURCE_INVALID"
    assert failed["actions"]["retry"]["allowed"]

    repair["requirements"][0]["source_lines"]["end"] = 2
    post(client, f"{draft_path}/retry", data={"expected_revision": failed["revision"]})
    assert run_once(store)
    ready = get(client, draft_path)
    assert ready["status"] == "ready"
    assert ready["jd_id"] == failed["jd_id"]
    assert ready["requirements"][0]["quote"] == quote
    assert ready["requirements"][0]["min_years"] == 3
    assert "source_lines" not in ready["requirements"][0]
    assert ready["not_used_for_scoring"] == [logistics]


def test_failed_jd_can_be_replaced_and_stale_plan_requires_confirmation(clients):
    client, store, _ = clients
    oversized = client.post(JOBS, headers={"Content-Length": str(64 * 1024 * 1024)})
    assert oversized.status_code == 413
    assert get(client, JOBS)["items"] == []

    created = post(client, JOBS, files={"file": ("bad.txt", b" ")})
    assert run_once(store)
    draft_path = created.headers["location"]
    failed = get(client, draft_path)
    assert failed["status"] == "failed" and failed["error"]["code"] == "JD_UNREADABLE"
    post(client, f"{draft_path}/retry", status=409, data={"expected_revision": failed["revision"]})
    post(client, f"{draft_path}/retry", data={"expected_revision": failed["revision"]},
         files={"file": ("replacement.txt", b"Python engineer")})
    assert run_once(store)
    recovered = get(client, draft_path)
    assert recovered["jd_id"] != failed["jd_id"]
    job = draft_path.removesuffix("/requirement-draft")
    approve(client, job, acknowledged(client, job, recovered))
    upload(client, job, "clean", "clean")
    assert run_once(store)
    preview = get(client, f"{job}/score-plan")
    assert preview["to_score_count"] == 1
    assert run_once(store)
    stale = post(client, f"{job}/scoring-runs", status=409, json={"plan_token": preview["plan_token"]})
    assert stale.json()["code"] == "SCORE_PLAN_STALE"
    assert get(client, f"{job}/score-plan")["to_score_count"] == 2
