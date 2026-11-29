from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZipFile

import pymupdf

from agentic_talent_screener import job_analysis, llm
from agentic_talent_screener.evaluation.p1 import IntakeTiming, JdLabels, audit_jd, audit_review_fields, evaluate_batch
from agentic_talent_screener.resume_intake import hooks, pipeline
from agentic_talent_screener.resume_intake.l1_injection import SemanticAssessment
from agentic_talent_screener.workflow import intake, requirements
from agentic_talent_screener.workflow.worker import run_once

from test_workflow_api import JOBS, acknowledged, approve, clients, create, get, post, save, score, upload


def test_p1_jd_draft_to_locked_requirements_and_reviewer_evidence(clients, monkeypatch):
    client, store, _ = clients
    required = "Python required."
    responsibility = "Maintain test suites."
    excluded = "Interview dates are flexible."
    jd_text = "\n".join((required, responsibility, excluded))
    drafted = []

    def draft(text, **kwargs):
        drafted.append(job_analysis.draft_requirement_profile(text, **kwargs))
        return drafted[-1]

    def reply(_messages, **_kwargs):
        return {
            "role_title": "Reporting engineer",
            "requirements": [
                {"statement": "Python", "kind": "skill", "combine": "all_of", "options": [{"text": "Python"}],
                 "priority": "M", "weight": 5, "provenance": "jd_qualification", "quote": required},
                {"statement": "Testing", "kind": "skill", "combine": "all_of", "options": [{"text": "Testing"}],
                 "priority": "P", "weight": 2, "provenance": "jd_responsibility", "quote": responsibility},
                {"statement": "SQL", "kind": "skill", "combine": "all_of", "options": [{"text": "SQL"}],
                 "priority": "P", "weight": 2, "provenance": "model_suggestion", "rationale": "Useful for reporting."},
            ],
            "not_used_for_scoring": [excluded],
        }

    monkeypatch.setattr(job_analysis, "chat_json", reply)
    monkeypatch.setattr(requirements, "draft_requirement_profile", draft)
    created = post(client, JOBS, files={"file": ("role.txt", jd_text.encode())})
    job_id = created.json()["job_id"]
    job = f"{JOBS}/{job_id}"
    assert run_once(store)
    draft_path = f"{job}/requirement-draft"
    view = get(client, draft_path)
    requirement_ids = [row["requirement_id"] for row in view["requirements"]]
    python_id, testing_id, _sql_id = requirement_ids
    assert [row["status"] for row in view["requirements"]] == ["active", "inactive", "inactive"]
    assert view["not_used_for_scoring"] == [excluded]
    original = {
        "expected_revision": view["revision"], "role_title": view["role_title"],
        "requirements": view["requirements"], "not_used_for_scoring": [excluded],
    }
    fabricated = [{**view["requirements"][0], "quote": "Unrelated quotation."}, *view["requirements"][1:]]
    assert client.put(draft_path, json={**original, "requirements": fabricated}).status_code == 422
    assert get(client, draft_path)["revision"] == view["revision"]
    approve(client, job, view)
    with store.transaction() as db:
        v1 = requirements.scoring_profile(db, job_id, 1)
    assessment = audit_jd(jd_text, drafted[0], v1, JdLabels(
        {python_id: "M"}, (excluded,), 1, {testing_id: "jd_responsibility"},
    ))
    assert assessment["verdict"] == "pass", assessment

    upload(client, job, "clean", "clean", "hold")
    assert all(run_once(store) for _ in range(3))
    run = score(client, job)
    assert run_once(store)
    current = get(client, job)
    ranking_id = current["current_ranking_id"]
    ranking = f"{job}/rankings/{ranking_id}"
    row = get(client, f"{ranking}/candidates/C-0001")
    assert [r["requirement_id"] for r in row["assessments"]] == [python_id]
    accepted = row["assessments"][0]
    assert audit_review_fields(
        observed={"assessment": accepted["assessment"], **accepted["deciding"]},
        expected={"assessment": "met", "location": "p1:s0001", "page": 1, "quote": "Built Python tools"},
    )["verdict"] == "pass"
    held = get(client, f"{job}/candidates/C-0003")
    assert held["status"] == "review_required"
    held_rank = get(client, f"{ranking}/candidates/C-0003")
    assert held_rank["reason_code"] == "review_required" and "assessments" not in held_rank
    hold_packet = get(client, held_rank["audit_href"])
    assert audit_review_fields(observed=hold_packet,
                               expected={"hold_code": "CLEARANCE_REQUIRED", "outcome": "verified_with_flag"})["verdict"] == "pass"

    proposal = f"{job}/shortlist-proposals/{current['current_proposal_id']}"
    reason = "The reviewer verified the second candidate's project evidence."
    edited = save(client, proposal, {"expected_revision": get(client, proposal)["revision"], "size": 1,
                                   "overrides": [
                                       {"candidate_id": "C-0001", "action": "exclude", "reason": "Reviewer preference."},
                                       {"candidate_id": "C-0002", "action": "include", "reason": reason},
                                   ]})
    approved = post(client, f"{proposal}/approve", status=201, json={"expected_revision": edited["revision"]})
    decision_trail = get(client, f"{approved.headers['location']}/audit")
    overridden = next(row for row in decision_trail["shortlist"]["overrides"] if row["candidate_id"] == "C-0002")
    assert audit_review_fields(
        observed={**decision_trail["shortlist"], "override_action": overridden["action"], "override_reason": overridden["reason"]},
        expected={"ranking_id": ranking_id, "profile_version": 1, "override_action": "include", "override_reason": reason},
    )["verdict"] == "pass"
    assert approved.json()["approved_member_ids"] == ["C-0002"]

    revision = post(client, draft_path, status=201, json={"base_version": 1}).json()
    changed = [{**r, "status": "active"} if r["requirement_id"] == testing_id else r for r in revision["requirements"]]
    new_content = {"expected_revision": revision["revision"], "role_title": revision["role_title"],
                   "requirements": changed, "not_used_for_scoring": [excluded]}
    assert client.put(draft_path, json=new_content).status_code == 422
    confirmed = save(client, draft_path, {**new_content, "activate_requirement_ids": [testing_id]})
    assert approve(client, job, confirmed)["version"] == 2
    with store.transaction() as db:
        v2 = requirements.scoring_profile(db, job_id, 2)
    assert audit_jd(jd_text, drafted[0], v2, JdLabels({python_id: "M", testing_id: "P"}, (excluded,), 2))["verdict"] == "pass"
    assert get(client, job)["ranking_state"] == "rescore_required"
    assert get(client, run)["ranking_id"] == ranking_id and get(client, ranking)["profile_version"] == 1
    assert get(client, f"{job}/score-plan")["mode"] == "full"
    rerun = score(client, job)
    assert run_once(store)
    fresh = get(client, rerun)
    assert fresh["ranking_id"] != ranking_id
    assert get(client, f"{job}/rankings/{fresh['ranking_id']}")["profile_version"] == 2


def test_p1_mixed_intake_batch_stops_unsupported_files_without_delaying_clean_candidates(clients, monkeypatch):
    client, store, _ = clients
    job, draft = create(client, store)
    approve(client, job, acknowledged(client, job, draft))
    fact = "Maintained Python utilities"
    with pymupdf.open() as document:
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        image.clear_with(112)
        document.new_page().insert_image(pymupdf.Rect(80, 80, 200, 200), pixmap=image)
        pdf = document.tobytes()
    docx = BytesIO()
    with ZipFile(docx, "w") as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml",
                         '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         f"<w:body><w:p><w:r><w:t>{fact}</w:t></w:r></w:p>"
                         "<w:p><w:r><w:t>Prepared reporting notes for team handovers and reviewed the monthly schedule."
                         "</w:t></w:r></w:p></w:body></w:document>")

    started = {}
    calls = []

    def normalize(path, *, candidate_id, **kwargs):
        started[candidate_id] = datetime.now(timezone.utc)
        return pipeline.normalize_resume(path, candidate_id=candidate_id, l3_verifier="deterministic", **kwargs)

    def extract(messages, _model):
        lines = messages[1]["content"].splitlines()
        span = next(line.split(":SPAN:", 1)[1].split("]", 1)[0]
                    for line in lines if ":SPAN:" in line and fact in line)
        calls.append(span)
        return {"identity_envelope": {}, "extraction_quality": {"confidence": 1.0},
                "proposed_claims": [{"claim_id": "c1", "kind": "experience", "value": fact, "source_span_ids": [span]}]}

    monkeypatch.setattr(intake, "normalize_resume", normalize)
    monkeypatch.setattr(pipeline, "call_model", extract)
    monkeypatch.setattr(hooks, "assess_semantic_injection_risk",
                        lambda *_a, **_kw: SemanticAssessment(risk="low", decision="allow", findings=[]))

    def no_network(*_a, **_kw):
        raise AssertionError("Mixed batch regression must stay offline.")

    monkeypatch.setattr(llm.requests, "post", no_network)
    batch = post(client, f"{job}/resume-batches", data={"profile_version": 1}, files=[
        ("files", ("scan.pdf", pdf)),
        ("files", ("resume.docx", docx.getvalue())),
        ("files", ("long.txt", (fact + "\n" + "\n".join(["Routine reporting duties."] * 600)).encode())),
    ])
    assert get(client, batch.headers["location"])["status_counts"] == {"processing": 3}
    assert all(run_once(store) for _ in range(3))
    completed = get(client, batch.headers["location"])
    assert completed["status_counts"] == {"review_required": 1, "ready_to_score": 2}
    assert len(calls) == 2
    with store.transaction() as db:
        rows = {row["candidate_id"]: row for row in db.execute(
            "SELECT * FROM intake_attempts WHERE job_id = ?", (job.rsplit("/", 1)[-1],),
        )}
    items = []
    for item, fmt in zip(completed["files"], ("pdf", "docx", "txt"), strict=True):
        row = rows[item["candidate_id"]]
        items.append(IntakeTiming(format=fmt, clean_long_cv=fmt == "txt", status=item["status"],
                                 queued_at=datetime.fromisoformat(row["created_at"]),
                                 first_started_at=started[item["candidate_id"]],
                                 finished_at=datetime.fromisoformat(row["finished_at"]), retry_count=0))
    report = evaluate_batch(items)
    assert report["completed"] == report["queue_wait"]["observed"] == report["turnaround"]["observed"] == 3
    assert report["clean_long_cv"] == {"terminal": 1, "held": 0, "quarantined": 0, "failed": 0}
    assert report["retries"]["total"] == 0
    scan = completed["files"][0]
    packet = get(client, f"{job}/candidates/{scan['candidate_id']}/intake-attempts/{scan['attempt_id']}/audit")
    assert packet["verified_profile"] is None
    assert "PDF_NO_VISIBLE_TEXT" in packet["provenance"]["issue_codes"]
    assert audit_review_fields(observed=packet, expected={
        "outcome": "manual_review", "hold_code": "PDF_NO_VISIBLE_TEXT",
    })["verdict"] == "pass"
    assert get(client, f"{job}/candidates/{scan['candidate_id']}")["actions"]["request_replacement"]["allowed"]
