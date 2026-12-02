from __future__ import annotations

import json
from typing import get_args
from unittest.mock import Mock

import pytest

from agentic_talent_screener import job_analysis, llm
from agentic_talent_screener.ranking.schemas import EvidenceLevel, Priority, RequirementKind, RequirementProfile
from agentic_talent_screener.ranking.scorer import ProfileNotApprovedError, score_pool

LANGUAGES = "3+ years using Python (preferred), Java, Go, or another similar language."
EDUCATION = "Bachelor’s degree or equivalent practical experience."
RESPONSIBILITY = "Design and test data pipelines."
LOGISTICS = "Interviews take place over video."
JD = f"Data Engineer\n\nResponsibilities\n{RESPONSIBILITY}\n\nQualifications\n{LANGUAGES}\n{EDUCATION}\n\n{LOGISTICS}"


@pytest.fixture
def model_output() -> dict:
    return {
        "role_title": "Data Engineer",
        "requirements": [
            {
                "statement": "Programming experience",
                "kind": "experience",
                "combine": "any_of",
                "options": [
                    {"text": "Python", "preferred": True}, {"text": "Java"}, {"text": "Go"},
                    {"text": "Another similar language"},
                ],
                "min_years": 3,
                "min_evidence": 3,
                "priority": "M",
                "weight": 8,
                "provenance": "jd_qualification",
                "source_lines": {"start": 7, "end": 7},
                "flags": ["Open-ended option: confirm which languages count"],
            },
            {
                "statement": "Bachelor’s degree or equivalent",
                "kind": "education",
                "combine": "all_of",
                "options": [{"text": "Bachelor’s degree"}],
                "substitutes": ["Equivalent practical experience"],
                "priority": "M",
                "weight": 2,
                "provenance": "jd_qualification",
                "source_lines": {"start": 8, "end": 8},
            },
            {
                "statement": "Data pipeline design and testing",
                "kind": "skill",
                "combine": "all_of",
                "options": [{"text": "Pipeline design"}, {"text": "Pipeline testing"}],
                "min_evidence": 3,
                "priority": "P",
                "weight": 5,
                "provenance": "jd_responsibility",
                "source_lines": {"start": 4, "end": 4},
            },
            {
                "statement": "Data quality monitoring",
                "kind": "skill",
                "combine": "all_of",
                "options": [{"text": "Data quality monitoring"}],
                "priority": "P",
                "weight": 2,
                "provenance": "model_suggestion",
                "rationale": "Useful for maintaining reliable pipelines after launch.",
            },
        ],
        "not_used_for_scoring": [{"start": 10, "end": 10}],
    }


def test_drafts_a_reviewable_profile_from_the_full_jd(monkeypatch, model_output) -> None:
    chat = Mock(return_value=model_output)
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    profile = job_analysis.draft_requirement_profile(JD, profile_id="data-eng", version=2, model="test/model")

    request = chat.call_args
    assert request.args[0][0]["role"] == "system"
    assert request.args[0][1]["role"] == "user"
    assert json.loads(request.args[0][1]["content"]) == {"job_description": (
        f"1: Data Engineer\n2: \n3: Responsibilities\n4: {RESPONSIBILITY}\n5: \n"
        f"6: Qualifications\n7: {LANGUAGES}\n8: {EDUCATION}\n9: \n10: {LOGISTICS}"
    )}
    assert request.kwargs["model"] == "test/model"
    assert request.kwargs["schema"]["additionalProperties"] is False
    assert set(request.kwargs["schema"]["properties"]) == {"role_title", "requirements", "not_used_for_scoring"}

    assert (profile.profile_id, profile.version, profile.role_title) == ("data-eng", 2, "Data Engineer")
    assert profile.approved is False
    assert profile.approved_by is None and profile.approved_at is None
    assert profile.not_used_for_scoring == (LOGISTICS,)
    languages, education, responsibility, suggestion = profile.requirements
    assert profile.active_requirements == (languages, education)
    assert languages.combine == "any_of" and languages.options[0].preferred
    assert tuple(option.text for option in languages.options) == ("Python", "Java", "Go", "Another similar language")
    assert languages.min_years == 3 and languages.min_evidence == EvidenceLevel.E3
    assert languages.priority == Priority.MANDATORY and languages.weight == 8
    assert languages.quote == LANGUAGES and "Open-ended" in languages.flags[0]
    assert education.substitutes[0].text == "Equivalent practical experience" and education.min_evidence is None
    assert education.quote == EDUCATION
    assert responsibility.combine == "all_of" and responsibility.quote == RESPONSIBILITY
    assert suggestion.quote is None and suggestion.rationale == model_output["requirements"][3]["rationale"]
    ids = [criterion.option_id for requirement in profile.requirements for criterion in requirement.criteria]
    assert len(ids) == len(set(ids))
    assert RequirementProfile.model_validate_json(profile.model_dump_json()) == profile

    matcher = Mock()
    with pytest.raises(ProfileNotApprovedError, match="not human-approved"):
        score_pool([{}], profile, matcher)
    matcher.match.assert_not_called()


def test_sends_strict_schema_and_extended_budget_via_the_shared_client(tmp_path, monkeypatch, model_output) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("ATS_LLM_MODEL", "qwen/qwen3.8-flash")
    monkeypatch.setenv("ATS_OPENROUTER_BASE_URL", "https://example.invalid")
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(model_output)}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(llm.requests, "post", post)

    profile = job_analysis.draft_requirement_profile(JD)

    assert profile.profile_id.startswith("jd-") and profile.version == 1
    request = post.call_args.kwargs
    payload = request["json"]
    assert payload["model"] == "qwen/qwen3.8-flash"
    assert payload["max_tokens"] == 20_000
    assert request["timeout"] == 360
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert "reasoning" not in payload
    assert "tools" not in payload


def test_wire_schema_allows_numeric_min_years_only_for_experience(monkeypatch, model_output) -> None:
    chat = Mock(return_value=model_output)
    monkeypatch.setattr(job_analysis, "chat_json", chat)
    job_analysis.draft_requirement_profile(JD)

    schema = chat.call_args.kwargs["schema"]
    items = schema["properties"]["requirements"]["items"]
    assert "discriminator" not in items and "oneOf" not in items
    branches = [schema["$defs"][ref["$ref"].rsplit("/", 1)[-1]] for ref in items["anyOf"]]
    experience, other = branches
    for branch in branches:
        assert branch["additionalProperties"] is False
        assert "kind" in branch["required"]
        assert "min_years" not in branch["required"]
        assert "source_lines" in branch["properties"] and "quote" not in branch["properties"]
    assert experience["properties"]["kind"]["const"] == "experience"
    assert experience["properties"]["min_years"]["anyOf"] == [
        {"type": "number", "exclusiveMinimum": 0}, {"type": "null"},
    ]
    assert set(other["properties"]["kind"]["enum"]) == set(get_args(RequirementKind)) - {"experience"}
    assert other["properties"]["min_years"]["type"] == "null"


@pytest.mark.parametrize("kind", ["skill", "education", "leadership", "achievement"])
def test_rejects_non_experience_min_years_even_if_provider_returns_it(monkeypatch, model_output, kind) -> None:
    req = model_output["requirements"][1]
    req.update(kind=kind, min_years=1)
    monkeypatch.setattr(job_analysis, "chat_json", Mock(return_value=model_output))

    with pytest.raises(job_analysis.JobAnalysisError, match=rf"requirements\.1\.{kind}\.min_years"):
        job_analysis.draft_requirement_profile(JD)

    req["min_years"] = None
    assert job_analysis.draft_requirement_profile(JD).requirements[1].min_years is None


def test_ignores_model_option_preferences_for_all_of(monkeypatch, model_output) -> None:
    draft = model_output["requirements"][2]
    for option in draft["options"]:
        option["preferred"] = True
    chat = Mock(return_value=model_output)
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    profile = job_analysis.draft_requirement_profile(JD)

    requirement = profile.requirements[2]
    assert requirement.combine == "all_of" and requirement.priority == Priority.PREFERRED
    assert requirement.quote == RESPONSIBILITY and not profile.approved
    assert [(option.text, option.preferred) for option in requirement.options] == [
        ("Pipeline design", False),
        ("Pipeline testing", False),
    ]
    assert profile.requirements[0].options[0].preferred
    chat.assert_called_once()


@pytest.mark.parametrize(
    ("index", "update", "message"),
    [
        (0, {"quote": "3 years of Python"}, r"invalid draft at requirements\.0\.experience\.quote"),
        (2, {"source_lines": None}, "valid, non-blank source line range"),
        (2, {"status": "active"}, "invalid draft at requirements.2.skill.status"),
        (3, {"rationale": None}, "suggestions need a rationale"),
        (3, {"source_lines": {"start": 10, "end": 10}}, "suggestions need a rationale"),
        (3, {"kind": "experience", "min_years": 2}, "suggestions need a rationale"),
        (0, {"options": [{"text": "Python", "preferred": True}, {"text": "Java", "preferred": True}]},
         "at most one option can be marked preferred"),
        (0, {"min_years": 0}, "invalid draft at requirements.0.experience.min_years"),
        (0, {"min_evidence": 0}, "invalid draft at requirements.0.experience.min_evidence"),
        (0, {"weight": "8"}, "invalid draft at requirements.0.experience.weight"),
    ],
)
def test_rejects_invalid_requirement_output(monkeypatch, model_output, index, update, message) -> None:
    model_output["requirements"][index].update(update)
    monkeypatch.setattr(job_analysis, "chat_json", Mock(return_value=model_output))

    with pytest.raises(job_analysis.JobAnalysisError, match=message):
        job_analysis.draft_requirement_profile(JD)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"approved": True}, "invalid draft at approved"),
        ({"requirements": []}, "invalid draft at requirements"),
        ({"not_used_for_scoring": ["Interviews are remote."]}, r"invalid draft at not_used_for_scoring\.0"),
    ],
)
def test_rejects_invalid_profile_output(monkeypatch, model_output, update, message) -> None:
    model_output.update(update)
    monkeypatch.setattr(job_analysis, "chat_json", Mock(return_value=model_output))

    with pytest.raises(job_analysis.JobAnalysisError, match=message):
        job_analysis.draft_requirement_profile(JD)


def test_rejects_blank_jd_before_calling_the_model(monkeypatch) -> None:
    chat = Mock()
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    with pytest.raises(job_analysis.JobAnalysisError, match="must not be blank"):
        job_analysis.draft_requirement_profile(" \n ")
    chat.assert_not_called()


def test_copies_multi_line_excerpts_with_original_line_endings(monkeypatch, model_output) -> None:
    follow_up = "Bring a work sample."
    jd = f"{JD}\n{follow_up}\n".replace("\n", "\r\n")
    model_output["requirements"][0]["source_lines"]["end"] = 8
    model_output["not_used_for_scoring"][0]["end"] = 11
    monkeypatch.setattr(job_analysis, "chat_json", Mock(return_value=model_output))

    profile = job_analysis.draft_requirement_profile(jd)

    assert profile.requirements[0].quote == f"{LANGUAGES}\r\n{EDUCATION}"
    assert profile.not_used_for_scoring == (f"{LOGISTICS}\r\n{follow_up}",)
    assert "source_lines" not in profile.requirements[0].model_dump()


@pytest.mark.parametrize("target", ["requirement", "non_scoring"])
@pytest.mark.parametrize(("start", "end"), [(8, 7), (7, 11), (5, 5), (0, 7), ("7", 7), (True, 7)])
def test_rejects_invalid_source_line_ranges(monkeypatch, model_output, target, start, end) -> None:
    citation = {"start": start, "end": end}
    if target == "requirement":
        model_output["requirements"][0]["source_lines"] = citation
    else:
        model_output["not_used_for_scoring"] = [citation]
    chat = Mock(side_effect=[model_output, {"requirements": []}])
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    with pytest.raises(job_analysis.JobAnalysisError) as caught:
        job_analysis.draft_requirement_profile(JD)

    assert caught.value.diagnostic == f"invalid_{target}_source_lines"
    assert chat.call_count == 2


def test_repairs_only_invalid_citations_in_one_call(monkeypatch, model_output, caplog) -> None:
    jd = f"{JD}\nThe interview is one hour.".replace("\n", "\r\n")
    model_output["requirements"][0]["source_lines"] = {"start": "7", "end": 7}
    del model_output["requirements"][1]["source_lines"]
    model_output["not_used_for_scoring"] = [
        {"start": 111, "end": 111}, {"start": 11, "end": 11},
    ]
    chat = Mock(side_effect=[model_output, {
        "requirements": [
            {"requirement_number": 2, "source_lines": {"start": 8, "end": 8}},
            {"requirement_number": 1, "source_lines": {"start": 7, "end": 7}},
        ],
        "not_used_for_scoring": [{"start": 10, "end": 10}],
    }])
    monkeypatch.setattr(job_analysis, "chat_json", chat)
    monkeypatch.setattr(job_analysis, "default_llm_model", lambda: "test/model")

    with caplog.at_level("INFO", logger=job_analysis.LOGGER.name):
        profile = job_analysis.draft_requirement_profile(jd, profile_id="draft-id", version=2, reasoning=False)

    assert chat.call_count == 2
    initial, repair = chat.call_args_list
    assert initial.kwargs["model"] == repair.kwargs["model"] == "test/model"
    assert repair.kwargs["reasoning"] is False
    assert repair.kwargs["schema_name"] == "job_analysis_citation_repair"
    initial_request = json.loads(initial.args[0][1]["content"])
    repair_request = json.loads(repair.args[0][1]["content"])
    assert initial_request["job_description"] == repair_request["job_description"]
    assert [item["requirement_number"] for item in repair_request["requirements"]] == [1, 2]
    assert repair_request["already_cited_non_scoring"] == [{"start": 11, "end": 11}]
    assert repair_request["repair_non_scoring"] is True
    assert (profile.profile_id, profile.version, profile.approved) == ("draft-id", 2, False)
    assert [req.quote for req in profile.requirements] == [LANGUAGES, EDUCATION, RESPONSIBILITY, None]
    assert profile.requirements[0].min_years == 3 and profile.requirements[0].options[0].preferred
    assert profile.requirements[1].substitutes[0].text == "Equivalent practical experience"
    assert profile.not_used_for_scoring == ("The interview is one hour.", LOGISTICS)
    assert model_output["requirements"][0]["source_lines"]["start"] == "7"
    assert "JD citation repair succeeded" in caplog.text
    assert LANGUAGES not in caplog.text and LOGISTICS not in caplog.text


@pytest.mark.parametrize("repair_output", [
    {"requirements": [{"requirement_number": 2, "source_lines": {"start": 8, "end": 8}}]},
    {"requirements": [{"requirement_number": 1, "source_lines": {"start": 5, "end": 5}}]},
    {"requirements": [{"requirement_number": 1, "source_lines": {"start": 7, "end": 7}, "weight": 1}]},
    {"requirements": [{"requirement_number": 1, "source_lines": {"start": 7, "end": 7}}],
     "not_used_for_scoring": [{"start": 8, "end": 8}]},
    ConnectionError("provider unavailable"),
])
def test_invalid_repair_preserves_original_citation_error(monkeypatch, model_output, repair_output) -> None:
    model_output["requirements"][0]["source_lines"]["end"] = 99
    chat = Mock(side_effect=[model_output, repair_output])
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    with pytest.raises(job_analysis.JobAnalysisError, match="r1: cite a valid, non-blank source line range") as caught:
        job_analysis.draft_requirement_profile(JD)

    assert caught.value.diagnostic == "invalid_requirement_source_lines"
    assert chat.call_count == 2


def test_skips_citation_repair_if_draft_has_another_schema_error(monkeypatch, model_output) -> None:
    model_output["requirements"][0]["source_lines"]["start"] = "7"
    model_output["requirements"][1]["weight"] = "2"
    chat = Mock(return_value=model_output)
    monkeypatch.setattr(job_analysis, "chat_json", chat)

    with pytest.raises(job_analysis.JobAnalysisError) as caught:
        job_analysis.draft_requirement_profile(JD)

    assert caught.value.diagnostic == "draft_schema_validation"
    chat.assert_called_once()


def test_rejects_invalid_json_from_the_model(monkeypatch) -> None:
    monkeypatch.setattr(job_analysis, "chat_json", Mock(side_effect=ValueError("invalid JSON")))

    with pytest.raises(job_analysis.JobAnalysisError, match="did not return a valid JSON draft"):
        job_analysis.draft_requirement_profile(JD)
