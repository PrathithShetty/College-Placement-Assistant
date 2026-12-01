"""Step 3 - text-based mock interview with per-answer rubric feedback (Task 3)."""

from __future__ import annotations

import time

import streamlit as st

from placement_assistant.text import word_count

from .state import get_app, go
from .widgets import evaluation_card, header, question_card


def render() -> None:
    app = get_app()
    header("Step 3 - Mock interview", "Answer one question at a time",
           "Type your answer as you would say it. Each answer is scored on correctness, relevance, clarity and depth, with specific feedback.")
    session = st.session_state.get("session")
    if session is None:
        st.info("Generate questions and start the interview first.")
        if st.button("Go to Questions"):
            go("Questions")
        return

    done, total = session.progress()
    st.progress(done / total if total else 0.0, text=f"{done} of {total} answered")

    fb_id = st.session_state.get("feedback_for")
    if fb_id:
        q = session.question(fb_id)
        st.markdown("#### Feedback on your answer")
        with st.expander("Question and your answer", expanded=False):
            question_card(q, show_rationale=False)
            a = session.answers.get(fb_id)
            st.write(a.text if a and a.text else "_(skipped)_")
        evaluation_card(session.evaluations[fb_id], q)
        label = "Next question" if not session.is_complete else "Finish interview"
        if st.button(label, type="primary"):
            st.session_state["feedback_for"] = None
            st.rerun()
        return

    if session.is_complete:
        st.success("Interview complete. Your preparation report is ready to generate.")
        _history(session)
        if st.button("Generate my preparation report", type="primary"):
            go("Report")
        return

    q = session.current()
    started = st.session_state["q_started"].setdefault(q.id, time.time())
    with st.container(border=True):
        question_card(q, index=session.current_index + 1, total=total)
        with st.form(key=f"answer_{session.session_id}_{q.id}", clear_on_submit=False):
            answer = st.text_area("Your answer", height=220, placeholder="Aim for 4-8 sentences: direct answer, how/why, an example, a trade-off.")
            c1, c2, _ = st.columns([1, 1, 3])
            submit = c1.form_submit_button("Submit answer", type="primary")
            skip = c2.form_submit_button("Skip")
        st.caption("Tip: for behavioral and project questions use STAR - Situation, Task, Action, Result.")

    if submit or skip:
        text = "" if skip else answer
        if submit and word_count(text) < 3:
            st.warning("Please write at least a sentence, or press Skip.")
            return
        with st.spinner("Evaluating your answer against the rubric..."):
            app.answer(session, q.id, text, time_taken_s=time.time() - started)
        st.session_state["feedback_for"] = q.id
        st.session_state["report"] = None
        st.rerun()

    _history(session)


def _history(session) -> None:
    answered = [q for q in session.questions if q.id in session.evaluations]
    if not answered:
        return
    st.markdown("##### Answered so far")
    for q in answered:
        ev = session.evaluations[q.id]
        label = f"{q.id.upper()} - {q.topic} - " + ("skipped" if ev.method == "skipped" else f"{ev.overall:.2f}/5")
        with st.expander(label):
            question_card(q, show_rationale=False)
            a = session.answers.get(q.id)
            st.write(a.text if a and a.text else "_(skipped)_")
            evaluation_card(ev, q)
