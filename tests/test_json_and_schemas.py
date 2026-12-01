import pytest
from pydantic import ValidationError

from placement_assistant.llm.base import LLMError
from placement_assistant.llm.json_utils import JSONExtractionError, extract_json, generate_validated, is_strict_json
from placement_assistant.schemas import (
    InterviewQuestion,
    KBRecord,
    LLMEvaluationOutput,
    RubricScores,
    StudentProfile,
    compute_overall,
    to_percentage,
)


# ------------------------------------------------------------------ JSON extraction
def test_extract_json_handles_fences_prose_and_slips():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": [1, 2,], "b": True} hope it helps') == {"a": [1, 2], "b": True}
    assert extract_json("{“a”: 2}") == {"a": 2}
    assert extract_json('[{"q": "x"}]') == [{"q": "x"}]


def test_extract_json_respects_braces_inside_strings():
    assert extract_json('noise {"t": "a } tricky { string"} tail') == {"t": "a } tricky { string"}


def test_extract_json_failure():
    with pytest.raises(JSONExtractionError):
        extract_json("The answer was quite good overall, 7/10.")


def test_strict_json():
    assert is_strict_json('{"a": 1}')
    assert not is_strict_json('```json\n{"a": 1}\n```')


# ------------------------------------------------------------- validated generation
VALID_EVAL = {
    "scores": {"correctness": 4, "relevance": 5, "clarity": 4, "technical_depth": 3},
    "strengths": ["clear"], "improvements": ["add example"], "missing_points": [],
    "model_answer_outline": "- x", "follow_up_question": "why?", "topics_to_review": [],
}


def test_generate_validated_repairs_after_invalid_reply(fake_llm_cls):
    llm = fake_llm_cls(["not json at all", VALID_EVAL])
    res = generate_validated(llm, prompt="P", model_cls=LLMEvaluationOutput, retries=1)
    assert res.ok and res.attempts == 2
    assert "REJECTED" in llm.calls[1]["prompt"]  # the retry carries the validator error
    assert llm.calls[0]["json_mode"] is True


def test_generate_validated_gives_up(fake_llm_cls):
    res = generate_validated(fake_llm_cls(["nope", "{}"]), prompt="P", model_cls=LLMEvaluationOutput, retries=1)
    assert not res.ok and len(res.errors) == 2


def test_generate_validated_provider_error_no_retry(fake_llm_cls):
    llm = fake_llm_cls([LLMError("quota"), VALID_EVAL])
    res = generate_validated(llm, prompt="P", model_cls=LLMEvaluationOutput, retries=2)
    assert not res.ok and len(llm.calls) == 1


# ---------------------------------------------------------------------- schemas
def test_rubric_scores_coercion_and_clamping():
    s = RubricScores(correctness="4", relevance=4.6, clarity=0, technical_depth={"score": 9})
    assert s.as_dict() == {"correctness": 4, "relevance": 5, "clarity": 1, "technical_depth": 5}


def test_overall_is_weighted_and_percentage_scaled():
    s = RubricScores(correctness=5, relevance=5, clarity=5, technical_depth=5)
    assert compute_overall(s) == 5.0 and to_percentage(5.0) == 100.0
    s2 = RubricScores(correctness=1, relevance=5, clarity=1, technical_depth=1)
    assert compute_overall(s2) == pytest.approx(2.0)
    assert to_percentage(1.0) == 0.0


def test_question_normalises_category_and_difficulty():
    q = InterviewQuestion(id="q1", question="Tell me about a conflict you handled.", category="Behavioural", difficulty="Intermediate")
    assert q.category == "behavioral" and q.difficulty == "medium"


def test_profile_drops_nulls_and_nameless_projects():
    p = StudentProfile.model_validate({"name": None, "skills": "Python, SQL, python", "projects": [{"name": ""}, {"name": "Bot", "technologies": "Python/Flask"}]})
    assert p.name == "" and p.skills == ["Python", "SQL"]
    assert [x.name for x in p.projects] == ["Bot"] and p.projects[0].technologies == ["Python", "Flask"]


def test_kb_record_validation():
    ok = KBRecord(id="X-001", question="What is X here?", topic="T", roles=["general"], answer="An answer text.", key_points=["k"])
    assert ok.category == "technical"
    with pytest.raises(ValidationError):
        KBRecord(id="bad id", question="What is X here?", topic="T", roles=["general"], answer="An answer text.", key_points=["k"])
