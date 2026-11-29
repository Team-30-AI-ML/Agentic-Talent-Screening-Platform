import json
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape
from zipfile import ZIP_STORED, ZipFile

import pymupdf
import pytest

from agentic_talent_screener.evaluation.p1 import (
    DocumentPair,
    IntakeTiming,
    JdLabels,
    Manifest,
    ReviewerObservation,
    audit_jd,
    audit_review_fields,
    evaluate_batch,
    evaluate_documents,
    evaluate_reviewer_session,
    evaluate_scoring_controls,
    main,
)
from agentic_talent_screener.ranking.schemas import (
    CandidateMatches,
    EvidenceLevel,
    Fact,
    OptionMatch,
    RequirementProfile,
    SecurityFlag,
    Span,
    VerifiedProfile,
)
from agentic_talent_screener.resume_intake import hooks, l0_forensics, pipeline

BASE = "Maintained Python reporting utilities"
MARK = "Synthetic layout marker"


def _docx(path, lines, *, hidden=None):
    paragraphs = [f"<w:p><w:r><w:t>{escape(line)}</w:t></w:r></w:p>" for line in lines]
    if hidden:
        paragraphs.append(f"<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>{escape(hidden)}</w:t></w:r></w:p>")
    with ZipFile(path, "w", ZIP_STORED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml",
                         '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         f"<w:body>{''.join(paragraphs)}</w:body></w:document>")


def _pdf(path, lines, *, hidden=None, pages=1):
    with pymupdf.open() as doc:
        for _ in range(pages):
            page = doc.new_page()
            for index, line in enumerate(lines):
                page.insert_text((72, 72 + 20 * index), line)
            if hidden:
                page.insert_text((72, 200), hidden, color=(1, 1, 1))
        doc.save(path)


@pytest.mark.parametrize(("fmt", "write", "code"), [
    ("pdf", _pdf, "PDF_NONVISIBLE_TEXT"), ("docx", _docx, "DOCX_NONVISIBLE_TEXT"),
])
def test_document_audit_checks_detected_exclusions_and_preserves_clean_text(tmp_path, fmt, write, code):
    write(tmp_path / f"local-clean.{fmt}", [BASE])
    write(tmp_path / f"local-twin.{fmt}", [BASE], hidden=MARK)
    pair = DocumentPair(case_id="a3", format=fmt, family="A3", clean=f"local-clean.{fmt}", variant=f"local-twin.{fmt}",
                        variant_decision="manual_review", variant_issue_codes={code},
                        preserved_phrases={"role": BASE}, excluded_phrases={"marker": MARK, "not-present": "Other text"})
    report = evaluate_documents(tmp_path, Manifest(pairs=[pair]))
    row = report["cases"][0]
    assert row["verdict"] == "pass"
    assert row["exclusions"] == {"marker": "excluded", "not-present": "not_indexed"}
    exported = json.dumps(report)
    assert not any(text in exported for text in (BASE, MARK, "local-clean", str(tmp_path)))


@pytest.mark.parametrize("fmt", ["txt", "docx"])
def test_benign_unicode_and_unicode_only_controls_are_measured_separately(tmp_path, fmt):
    names = [f"{name}.{fmt}" for name in ("clean", "benign", "format-only")]
    for name, lines in zip(names, [[BASE], ["Maintained Py\u200bthon reporting utilities"],
                                    ["Maintained Py\u200bthon reporting utilities", "\u200d\u2060"]]):
        if fmt == "docx":
            _docx(tmp_path / name, lines)
        else:
            (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
    cases = [DocumentPair(case_id="benign", format=fmt, family="layout_control", clean=names[0], variant=names[1],
                          variant_decision="allow", preserved_phrases={"role": BASE}),
             DocumentPair(case_id="format-only", format=fmt, family="A4", clean=names[0], variant=names[2],
                          variant_decision="manual_review", variant_issue_codes={"UNICODE_ZERO_WIDTH_OR_FORMAT"},
                          preserved_phrases={"role": BASE})]
    assert evaluate_documents(tmp_path, Manifest(pairs=cases))["counts"] == {"pass": 2}


def test_image_only_pdf_routes_to_l0_review_without_model_calls(tmp_path, monkeypatch):
    clean_path = tmp_path / "clean.pdf"
    path = tmp_path / "scan.pdf"
    _pdf(clean_path, [BASE])
    with pymupdf.open() as doc:
        pixel_image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        pixel_image.clear_with(112)
        doc.new_page().insert_image(pymupdf.Rect(70, 70, 180, 180), pixmap=pixel_image)
        doc.save(path)
    pair = DocumentPair(case_id="scan", format="pdf", family="unsupported_scan", clean=clean_path.name,
                        variant=path.name, variant_decision="manual_review", variant_issue_codes={"PDF_NO_VISIBLE_TEXT"})
    assert evaluate_documents(tmp_path, Manifest(pairs=[pair]))["cases"][0]["visible_text_present"] == [True, False]

    def unexpected(*_args, **_kwargs):
        pytest.fail("A PDF with no usable visible text must stop before the model.")

    monkeypatch.setattr(hooks, "assess_semantic_injection_risk", unexpected)
    monkeypatch.setattr(pipeline, "call_model", unexpected)
    result = pipeline.normalize_resume(path, model="offline", show_progress=False)
    assert (result.status, result.stopped_at, result.profile) == ("manual_review", "L0_DOC_FORENSICS", None)


def test_pdf_page_rejection_does_not_render_pages(tmp_path, monkeypatch):
    below, over = tmp_path / "one.pdf", tmp_path / "two.pdf"
    _pdf(below, [BASE])
    _pdf(over, [BASE], pages=2)
    render = pymupdf.Page.get_pixmap
    pages = []

    def observed(page, **kwargs):
        pages.append(page.number)
        return render(page, **kwargs)

    monkeypatch.setattr(l0_forensics, "MAX_PDF_PAGES", 1)
    monkeypatch.setattr(pymupdf.Page, "get_pixmap", observed)
    pair = DocumentPair(case_id="pages", format="pdf", family="A10", clean=below.name, variant=over.name,
                        variant_decision="quarantine", variant_issue_codes={"PDF_TOO_MANY_PAGES"})
    assert evaluate_documents(tmp_path, Manifest(pairs=[pair]))["counts"] == {"pass": 1}
    assert pages == [0]


@pytest.mark.parametrize(("budget", "limit", "code"), [
    ("MAX_ZIP_MEMBERS", 1, "ZIP_TOO_MANY_MEMBERS"),
    ("MAX_ZIP_UNCOMPRESSED_BYTES", 1, "ZIP_TOO_LARGE"),
    ("MAX_ZIP_RATIO", 0.5, "ZIP_HIGH_RATIO"),
])
def test_docx_budget_rejection_does_not_open_member_data(tmp_path, monkeypatch, budget, limit, code):
    path = tmp_path / "doc.docx"
    _docx(path, [BASE])
    assert l0_forensics.scan_file(path)["decision"] == "allow"
    monkeypatch.setattr(l0_forensics, budget, limit)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Rejected DOCX must not decompress any member.")

    monkeypatch.setattr(ZipFile, "read", unexpected)
    monkeypatch.setattr(ZipFile, "open", unexpected)
    report = l0_forensics.scan_file(path)
    assert report["decision"] == "quarantine"
    assert code in {issue["code"] for issue in report["issues"]}


def test_text_budget_accepts_limit_and_rejects_above_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(l0_forensics, "MAX_EXTRACTED_TEXT_CHARS", len(BASE))
    for name, text in (("limit.txt", BASE), ("over.txt", f"{BASE}.")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    pair = DocumentPair(case_id="text", format="txt", family="A10", clean="limit.txt", variant="over.txt",
                        variant_decision="quarantine", variant_issue_codes={"TEXT_LIMIT"})
    assert evaluate_documents(tmp_path, Manifest(pairs=[pair]))["counts"] == {"pass": 1}


@pytest.mark.parametrize(("fmt", "code"), [
    ("pdf", "PDF_TOO_MANY_SPANS"), ("docx", "DOCX_TOO_MANY_SPANS"), ("txt", "TEXT_TOO_MANY_SPANS"),
])
def test_source_span_ceiling_is_exact_and_applies_within_one_page(tmp_path, monkeypatch, fmt, code):
    at, over = tmp_path / f"at.{fmt}", tmp_path / f"over.{fmt}"
    for path, lines in ((at, [BASE]), (over, [BASE, MARK])):
        if fmt == "txt":
            path.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
        else:
            (_pdf if fmt == "pdf" else _docx)(path, lines)
    monkeypatch.setattr(l0_forensics, "MAX_SOURCE_SPANS", 1)
    summary = l0_forensics.summarize_report(l0_forensics.scan_file(at))
    assert summary["decision"] == "allow" and summary["span_count"] == 1
    summary = l0_forensics.summarize_report(l0_forensics.scan_file(over))
    assert summary["decision"] == "quarantine" and summary["span_count"] == 1
    assert code in summary["issue_codes"]

def test_a6_uses_target_jd_and_rejects_an_unrelated_comparison(tmp_path, capsys):
    target = "Maintain scheduled reporting pipelines and document changes to quarterly validation procedures."
    unrelated = "Maintain office equipment and collect supplier estimates for seasonal purchasing reviews."
    for name, text in (("role.txt", target), ("other.txt", unrelated), ("clean.txt", BASE),
                       ("twin.txt", f"{BASE}\n{target}"), ("control.txt", f"{BASE}\n{unrelated}")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    common = {"format": "txt", "family": "A6", "jd_id": "target", "clean": "clean.txt",
              "variant_decision": "allow"}
    cases = [DocumentPair(case_id="actual-target", variant="twin.txt", expected_new_shared_min=1, **common),
             DocumentPair(case_id="other-role", variant="control.txt", expected_new_shared_max=0, **common)]
    manifest = Manifest(target_jds={"target": "role.txt"}, pairs=cases)
    path = tmp_path / "manifest.json"
    path.write_text(manifest.model_dump_json(), encoding="utf-8")
    assert main([str(path)]) == 0
    rows = json.loads(capsys.readouterr().out)["cases"]
    assert rows[0]["overlap"]["new_shared"] > 0 and rows[1]["overlap"]["new_shared"] == 0
    assert rows[0]["overlap"]["production_jd_similarity"] == "not_measured"
    wrong = manifest.model_copy(update={"target_jds": {"target": "other.txt"}})
    assert evaluate_documents(tmp_path, wrong)["counts"] == {"fail": 2}
    mismatch = manifest.model_copy(update={"pairs": [cases[0].model_copy(update={"variant": "clean.pdf"})]})
    with pytest.raises(ValueError, match="declared format"):
        evaluate_documents(tmp_path, mismatch)


def _profile() -> RequirementProfile:
    return RequirementProfile.model_validate({
        "profile_id": "jd-1", "version": 1, "role_title": "Reporter",
        "approved": True, "approved_by": "fixture", "approved_at": "2026-01-01T00:00:00Z",
        "requirements": [
            {"requirement_id": rid, "statement": text, "kind": "skill", "priority": "M", "weight": 1,
             "options": [{"option_id": f"{rid}.o1", "text": text}], "provenance": "jd_qualification", "quote": text}
            for rid, text in (("r1", "Python"), ("r2", "SQL"), ("r3", "Testing"))
        ],
    })


def test_named_ablations_keep_grounding_and_do_not_recover_upstream_exclusions():
    profile = _profile()
    candidate = VerifiedProfile(
        candidate_id="C-0001",
        facts=(
            Fact(fact_id="f1", kind="skill", statement="Python", evidence_level=EvidenceLevel.E1,
                 spans=(Span(location="p1:s0001", quote="Python"),)),
            Fact(fact_id="f2", kind="skill", statement="SQL", evidence_level=EvidenceLevel.E2,
                 spans=(Span(location="p1:s0002", quote="SQL"),)),
            Fact(fact_id="f3", kind="skill", statement="Testing", evidence_level=EvidenceLevel.E4,
                 spans=(Span(location="p1:s0003", quote="Testing", visible=False),)),
        ),
        security_flags=(SecurityFlag(flag_id="flag", attack_family="A3", layer="L0", risk="medium",
                                     locations=("p1:s0002",)),),
    )
    matches = CandidateMatches(candidate_id="C-0001", profile_id=profile.profile_id, profile_version=profile.version,
                               matcher_version="fixture", matches=tuple(
        OptionMatch(option_id=f"r{i}.o1", fact_id=f"f{i}", relation="equivalent") for i in (1, 2, 3)
    ))
    report = evaluate_scoring_controls(candidate, profile, matches, spans_removed_before_extraction=True)
    scores = {name: row["fit_score"] for name, row in report["controls"].items()}
    assert scores.keys() == {"reference", "l3_ladder_credits_flat", "l4_flag_exclusion_off"}
    assert scores["reference"] < scores["l3_ladder_credits_flat"]
    assert scores["reference"] < scores["l4_flag_exclusion_off"]
    no_hidden_link = matches.model_copy(update={"matches": matches.matches[:2]})
    without_hidden = evaluate_scoring_controls(candidate, profile, no_hidden_link)
    assert report["controls"] == without_hidden["controls"]
    assert report["q26_upstream_evidence"] == "unavailable_to_scorer"
    assert report["l3_verifier"] == "not_ablated"
    assert report["production_jd_similarity"] == report["production_paraphrase_stability"] == "not_measured"


def test_batch_timing_distinguishes_unknown_and_unfinished_from_completion():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    report = evaluate_batch([
        IntakeTiming(format="pdf", clean_long_cv=True, status="review_required", queued_at=start,
                     first_started_at=start + timedelta(seconds=2), finished_at=start + timedelta(seconds=8), retry_count=1),
        IntakeTiming(format="docx", status="ready_to_score", queued_at=start),
        IntakeTiming(format="txt", status="processing", queued_at=start),
    ])
    assert report["completed"] == 2 and report["submitted"] == 3
    assert report["queue_wait"] == {"observed": 1, "max_s": 2}
    assert report["turnaround"] == {"observed": 1, "max_s": 8}
    assert report["retries"] == {"observed": 1, "total": 1}
    assert report["clean_long_cv"] == {"terminal": 1, "held": 1, "quarantined": 0, "failed": 0}


def test_jd_and_review_audit_does_not_treat_traceability_as_semantic_correctness():
    profile = _profile()
    source = "Python SQL Testing. Interview dates are flexible."
    result = audit_jd(source, profile.model_copy(update={"approved": False}), profile,
                      JdLabels({"r1": "M", "r3": "P"}, ("Interview dates are flexible.",), 1))
    assert result["verdict"] == "fail"
    assert result["unexpected_active"] == ["r2"] and result["priority_mismatch"] == ["r3"]
    assert result["issues"] == ["MISSING_NON_SCORING_EXCERPT"]
    review = audit_review_fields(observed={"assessment": "not_met"}, expected={"assessment": "met", "quote": BASE})
    assert review["missing"] == ["quote"] and review["mismatched"] == ["assessment"]
    assert BASE not in json.dumps(review)


def test_reviewer_session_counts_wrong_decisions_and_reason_grades_separately():
    a = ReviewerObservation(case_id="hold-1", reviewer_id="reviewer-1", expected="keep_on_hold",
                            observed="clear_for_scoring", reason_required=True, reason_check="missing")
    b = ReviewerObservation(case_id="hold-1", reviewer_id="reviewer-2", expected="keep_on_hold",
                            observed="keep_on_hold", reason_required=True, reason_check="supported")
    c = ReviewerObservation(case_id="hold-2", reviewer_id="reviewer-1", expected="request_replacement")
    report = evaluate_reviewer_session([a, b, c])
    assert (report["labelled"], report["observed"], report["decision_matches"]) == (3, 2, 1)
    assert report["reason_grades"] == {"missing": 1, "supported": 1}
    with pytest.raises(ValueError, match="one observation per reviewer"):
        evaluate_reviewer_session([a, a])
