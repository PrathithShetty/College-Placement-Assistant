"""Integration tests: the full Review 1 data contract, offline and with a fake LLM."""

import json

import pytest

from placement_assistant.config import Settings
from placement_assistant.experiments.prompt_comparison import (
    field_completeness,
    load_test_set,
    run_comparison,
    save_run,
    score_from_text,
    spearman,
)
from placement_assistant.pipeline import PlacementAssistant
from placement_assistant.report.render import report_to_markdown


def _run_interview(app, profile, role_name, n=6, answer_fn=None):
    role = app.resolve_role(role_name)
    qs = app.prepare_questions(profile, role, n=n)
    session = app.start_session(role, qs.questions)
    for q in qs.questions:
        text = answer_fn(q) if answer_fn else (app.kb.get_many(q.source_ids)[0].answer if q.source_ids else "")
        app.answer(session, q.id, text, time_taken_s=12)
    return role, qs, session


def test_offline_pipeline_produces_all_contract_files(offline_app, sample_pdf_bytes, tmp_path):
    text, _ = offline_app.resume_text_from_pdf(sample_pdf_bytes)
    profile = offline_app.build_profile(text)
    role, qs, session = _run_interview(offline_app, profile, "Software Engineer")
    assert session.is_complete
    report, warnings = offline_app.build_report(session, profile, role)
    assert not warnings and 0 <= report.readiness_score <= 100
    assert report.questions_total == 6 and report.questions_skipped == 1  # project question auto-skipped
    assert len(report.practice_plan) <= 7 and report.practice_plan[-1].focus == "Full mock interview"
    assert report.skill_coverage.coverage_pct == 100.0

    from placement_assistant.report.render import save_artifacts

    paths = save_artifacts(tmp_path, profile=profile, questions=qs.questions, retrieved=qs.bundle.all_items(), session=session, report=report)
    assert sorted(p.name for p in paths) == ["evaluation.json", "profile.json", "questions.json", "report.json", "report.md"]
    prof = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert "contact" not in prof and "example.com" not in (tmp_path / "profile.json").read_text(encoding="utf-8")
    ev = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert len(ev["items"]) == 6 and all(item["evaluation"] for item in ev["items"])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Readiness" in md and "7-day practice plan" in md and "not a hiring decision" in md


def test_weak_answers_produce_recommendations(offline_app, sample_profile):
    role, _, session = _run_interview(offline_app, sample_profile, "Data Analyst", answer_fn=lambda q: "I am not sure, maybe it depends.")
    report, _ = offline_app.build_report(session, sample_profile, role)
    assert report.readiness_score < 40
    assert report.recommendations and report.recommendations[0].priority == "high"
    assert any(r.resources for r in report.recommendations)
    assert any("Excel" in w or "Excel" in r.topic for w in report.weaknesses for r in report.recommendations)
    assert "Placement Preparation Report" in report_to_markdown(report, session)


def test_partial_interview_recommends_unattempted_topics(offline_app, sample_profile):
    role = offline_app.resolve_role("Software Engineer")
    qs = offline_app.prepare_questions(sample_profile, role, n=6)
    session = offline_app.start_session(role, qs.questions)
    first = qs.questions[0]
    offline_app.answer(session, first.id, "I built the backend because the manual process was slow; as a result we saved 10 minutes.")
    offline_app.answer(session, qs.questions[1].id, "")  # explicit skip
    report, _ = offline_app.build_report(session, sample_profile, role)
    assert report.questions_answered == 1 and report.questions_skipped == 5
    assert [t.topic for t in report.topic_performance] == [first.topic]  # skipped topics are not scored as 1/5
    not_attempted = [r for r in report.recommendations if r.reason.startswith("Not attempted")]
    assert not_attempted and not_attempted[0].priority == "high" and not_attempted[0].resources
    assert not any(s.startswith("Consistently") for s in report.strengths)  # needs 2+ answers


def test_pipeline_with_fake_llm_end_to_end(fake_llm_cls, offline_settings, sample_text):
    def handler(prompt, system, json_mode):
        if "structured student profile" in prompt:
            return {"headline": "CS student", "skills": ["Python", "SQL", "Flask"], "projects": [{"name": "Smart Attendance System", "technologies": ["Python", "Flask"]}]}
        if "interview questions for a mock placement interview" in prompt:
            return {"questions": [{"question": "Walk me through the Smart Attendance System.", "category": "project", "topic": "Project"}]}
        if "Evaluate one candidate answer" in prompt:
            return {"scores": {"correctness": 4, "relevance": 4, "clarity": 3, "technical_depth": 3}, "strengths": ["good"], "improvements": ["more depth"]}
        if "preparation summary" in prompt:
            return {"summary": "You did well on projects and should revise SQL joins next.", "next_steps": ["Revise joins"]}
        return "unexpected"

    llm = fake_llm_cls(handler=handler)
    app = PlacementAssistant(offline_settings, llm=llm)
    profile = app.build_profile(sample_text)
    assert profile.extraction_method == "llm"
    role, qs, session = _run_interview(app, profile, "Backend Developer", n=5, answer_fn=lambda q: "A reasonable answer with some detail about the topic.")
    assert qs.questions[0].origin == "llm" and len(qs.questions) == 5
    assert all(e.method == "llm-structured" for e in session.evaluations.values())
    report, warnings = app.build_report(session, profile, role)
    assert report.narrative_method == "llm" and report.next_steps == ["Revise joins"] and not warnings


# --------------------------------------------------------------- prompt comparison
def test_metric_helpers():
    full = {"scores": {"correctness": 4, "relevance": 4, "clarity": 4, "technical_depth": 4}, "strengths": [], "improvements": [],
            "missing_points": [], "model_answer_outline": "x", "follow_up_question": "y", "topics_to_review": []}
    assert field_completeness(full) == 1.0 and field_completeness({}) == 0.0 and field_completeness("text") == 0.0
    assert score_from_text("Overall score: 7/10. Good answer.") == pytest.approx(3.8)
    assert score_from_text("no score here") is None
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0


def test_comparison_harness(fake_llm_cls, offline_settings, tmp_path):
    items = load_test_set(offline_settings.test_set_path)[:4]

    def handler(prompt, system, json_mode):
        if prompt.startswith("Evaluate this interview answer."):
            return "This is a decent answer. Score: 6/10. Consider adding examples."
        reply = {"scores": {"correctness": 3, "relevance": 4, "clarity": 4, "technical_depth": 3}, "strengths": ["a"], "improvements": ["b"],
                 "missing_points": [], "model_answer_outline": "c", "follow_up_question": "d", "topics_to_review": []}
        return json.dumps(reply) if json_mode else "```json\n" + json.dumps(reply) + "\n```"

    run = run_comparison(items, fake_llm_cls(handler=handler), repeats=2)
    s = {x.variant: x for x in run.summaries}
    assert set(s) == {"baseline", "structured_prompt_only", "structured_json_mode", "heuristic"}
    assert s["baseline"].json_validity_lenient == 0.0 and s["baseline"].score_extracted_rate == 1.0
    assert s["structured_prompt_only"].json_validity_strict == 0.0 and s["structured_prompt_only"].json_validity_lenient == 1.0
    assert s["structured_json_mode"].json_validity_strict == 1.0 and s["structured_json_mode"].field_completeness == 1.0
    assert s["structured_json_mode"].score_stdev_across_repeats == 0.0
    assert s["heuristic"].n == 4 and s["heuristic"].mae_vs_reference is not None
    jpath, cpath = save_run(run, tmp_path)
    assert jpath.exists() and "manual_relevance_1to5" in cpath.read_text(encoding="utf-8").splitlines()[0]


def test_comparison_offline_runs_heuristic_only(offline_settings):
    run = run_comparison(load_test_set(offline_settings.test_set_path), None)
    assert run.variants == ["heuristic"] and run.summaries[0].n == 12
    rho = run.summaries[0].spearman_vs_reference
    assert rho is not None and rho > 0.5  # rule-based scores track the reference labels


def test_settings_from_env(monkeypatch):
    monkeypatch.delenv("PA_OFFLINE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k-123")
    monkeypatch.setenv("RETRIEVAL_MODE", "BM25")
    monkeypatch.setenv("NUM_QUESTIONS", "8")
    s = Settings.from_env()
    assert s.llm_enabled and s.retrieval_mode == "bm25" and s.num_questions == 8
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    assert not Settings.from_env().llm_enabled


def test_offline_switch_overrides_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k-123")
    monkeypatch.setenv("PA_OFFLINE", "1")
    assert not Settings.from_env().llm_enabled
