"""Streamlit UI smoke tests (offline) using streamlit.testing.AppTest."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")


def _button(at, label):
    return next(b for b in at.button if b.label == label)


@pytest.mark.parametrize("page", ["Profile", "Questions", "Interview", "Report", "Prompt Lab", "Knowledge Base", "About"])
def test_every_page_renders_without_errors(page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["page"] = page
    at.run()
    assert not at.exception, at.exception


def test_full_flow_through_the_ui():
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    _button(at, "Use sample resume").click().run()
    assert not at.exception
    profile = at.session_state["profile"]
    assert profile is not None and "Python" in profile.skills

    _button(at, "Next: generate interview questions").click().run()
    assert at.session_state["page"] == "Questions"
    _button(at, "Retrieve & generate questions").click().run()
    assert not at.exception
    n = len(at.session_state["question_set"].questions)
    _button(at, "Start the mock interview").click().run()
    assert at.session_state["page"] == "Interview"

    for i in range(n):
        # widgets inside a form commit only on submit, so type and submit in the same run
        at.text_area[0].input("A process has its own memory, while threads share memory inside a process. For example a browser uses both.")
        _button(at, "Submit answer").click()
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["feedback_for"] == f"q{i + 1}"
        _button(at, "Next question" if i < n - 1 else "Finish interview").click().run()

    assert at.session_state["session"].is_complete
    _button(at, "Generate my preparation report").click().run()
    assert not at.exception, at.exception
    report = at.session_state["report"]
    assert report is not None and report.questions_answered == n
    assert any("Practice readiness" in m.value for m in at.markdown)
