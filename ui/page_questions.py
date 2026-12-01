"""Step 2 - retrieve context from the knowledge base and generate questions (Task 2)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .state import get_app, go
from .widgets import header, question_card

MODE_HELP = "hybrid = BM25 keyword ranking fused with dense-embedding similarity (Reciprocal Rank Fusion)."


def render() -> None:
    app = get_app()
    header("Step 2 - Retrieval & questions", "Build your interview from the question bank",
           "Queries built from your profile and target role retrieve curated questions (RAG); the generator grounds every question in those records.")
    profile, role = st.session_state.get("profile"), st.session_state.get("role")
    if profile is None or role is None:
        st.info("Analyze a resume and pick a target role first.")
        if st.button("Go to Profile"):
            go("Profile")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1.2])
        n = c1.slider("Number of questions", 4, 10, st.session_state.get("num_questions", 6))
        modes = ["hybrid", "bm25", "dense"]
        mode = c2.selectbox("Retrieval mode", modes, index=modes.index(st.session_state.get("retrieval_mode", "hybrid")), help=MODE_HELP)
        avoid = c3.checkbox("Avoid questions from my earlier sessions", value=st.session_state.get("avoid_repeats", True))
        st.session_state.update(num_questions=n, retrieval_mode=mode, avoid_repeats=avoid)
        st.caption(f"Target role: **{role.name}** - {len(profile.skills)} skills and {len(profile.projects)} projects from your profile.")
        if st.button("Retrieve & generate questions", type="primary"):
            with st.spinner("Retrieving context and generating questions..."):
                qs = app.prepare_questions(
                    profile, role, n=n, job_description=st.session_state.get("jd", ""), mode=mode,
                    exclude_ids=st.session_state["asked_ids"] if avoid else None,
                )
            st.session_state.update(question_set=qs, session=None, report=None, feedback_for=None, q_started={})

    qs = st.session_state.get("question_set")
    if qs is None:
        return
    for w in qs.warnings:
        st.warning(w)
    if any(q.origin == "llm" for q in qs.questions):
        gen = "Gemini, grounded in the retrieved records"
    else:
        why = "offline mode" if not app.online else "Gemini unavailable"
        gen = f"the knowledge base directly ({why}) plus a resume-based project question"
    took = f"{qs.latency_ms:.0f} ms" if qs.latency_ms < 1000 else f"{qs.latency_ms / 1000:.1f} s"
    st.success(f"{len(qs.questions)} questions generated from {gen} in {took}.")

    tab_q, tab_ctx = st.tabs(["Interview questions", f"Retrieved context ({len(qs.bundle.all_items())})"])
    with tab_q:
        show_points = st.toggle("Show expected answer points (spoilers)", value=False)
        for i, q in enumerate(qs.questions, start=1):
            with st.container(border=True):
                question_card(q, index=i, total=len(qs.questions))
                meta = [f"origin: {q.origin}"]
                if q.source_ids:
                    meta.append("grounded in " + ", ".join(q.source_ids))
                st.caption(" - ".join(meta))
                if show_points and q.expected_points:
                    st.markdown("\n".join(f"- {p}" for p in q.expected_points))
    with tab_ctx:
        rows = [
            {
                "rank": it.rank, "id": it.record.id, "category": it.record.category, "topic": it.record.topic,
                "difficulty": it.record.difficulty, "score": it.score, "method": it.method, "query": it.query, "question": it.record.question,
            }
            for it in qs.bundle.all_items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        with st.expander("Retrieval queries built from your profile"):
            st.markdown("\n".join(f"- `{q}`" for q in qs.bundle.queries))

    payload = {
        "questions": [q.model_dump() for q in qs.questions],
        "retrieved_context": [{"id": it.record.id, "score": it.score, "method": it.method, "query": it.query} for it in qs.bundle.all_items()],
    }
    c1, c2 = st.columns([1, 1])
    c1.download_button("Download questions.json", json.dumps(payload, indent=2), "questions.json", "application/json")
    if c2.button("Start the mock interview", type="primary"):
        st.session_state["session"] = app.start_session(role, qs.questions)
        st.session_state["asked_ids"] |= {s for q in qs.questions for s in q.source_ids}
        st.session_state.update(report=None, feedback_for=None, q_started={})
        go("Interview")
