"""Step 4 - readiness report, recommendations and practice plan (Task 4)."""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from placement_assistant.report.render import report_to_markdown
from placement_assistant.schemas import CRITERIA

from .state import get_app, go
from .widgets import LABELS, chips, header

PRIORITY_KIND = {"high": "miss", "medium": "", "low": "muted"}


def render() -> None:
    app = get_app()
    header("Step 4 - Preparation report", "Your readiness summary and practice plan",
           "Aggregated rubric scores, strengths and gaps, and recommendations mapped to the question bank.")
    session, profile, role = st.session_state.get("session"), st.session_state.get("profile"), st.session_state.get("role")
    if session is None or not session.evaluations:
        st.info("Answer at least one interview question to generate a report.")
        if st.button("Go to Interview"):
            go("Interview")
        return
    if not session.is_complete:
        st.warning(f"The interview is not finished ({session.progress()[0]} of {session.total} answered). Unanswered questions count as 0% in the readiness score.")

    if st.session_state.get("report") is None:
        with st.spinner("Building your report..."):
            report, warns = app.build_report(session, profile, role)
        st.session_state["report"], st.session_state["report_warnings"] = report, warns
    report = st.session_state["report"]
    for w in st.session_state.get("report_warnings", []):
        st.caption(f"Note: {w}")

    with st.container(border=True):
        a, b = st.columns([1, 2.2], gap="large")
        with a:
            st.markdown(f"<div class='pa-muted'>Practice readiness</div><div class='pa-score'>{report.readiness_score:.0f}<span class='pa-muted'>/100</span></div>", unsafe_allow_html=True)
            st.progress(report.readiness_score / 100)
            st.markdown(f"**{report.readiness_band}**")
            st.caption(f"{report.questions_answered} answered - {report.questions_skipped} skipped - role: {report.target_role}")
        with b:
            st.write(report.summary)
            st.caption(("Summary written by Gemini from the computed scores." if report.narrative_method == "llm" else "Rule-based summary.") + " " + report.disclaimer)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Rubric averages (1-5)**")
        crit = pd.DataFrame({"criterion": [LABELS[c] for c in CRITERIA], "score": [report.criterion_averages.get(c, 0) for c in CRITERIA]}).set_index("criterion")
        st.bar_chart(crit, horizontal=True, height=220, y_label="", x_label="average score")
    with c2:
        st.markdown("**Score by topic (1-5)**")
        if report.topic_performance:
            tp = pd.DataFrame([{"topic": t.topic, "score": t.average} for t in report.topic_performance]).set_index("topic")
            st.bar_chart(tp, horizontal=True, height=220, y_label="", x_label="average score")

    s1, s2 = st.columns(2, gap="large")
    with s1, st.container(border=True):
        st.markdown("**Strengths**")
        st.markdown("\n".join(f"- {s}" for s in report.strengths) or "-")
    with s2, st.container(border=True):
        st.markdown("**Areas to improve**")
        st.markdown("\n".join(f"- {s}" for s in report.weaknesses) or "-")

    sc = report.skill_coverage
    with st.container(border=True):
        st.markdown(f"**Skill coverage for {report.target_role}: {sc.coverage_pct:.0f}%**")
        x, y = st.columns(2)
        with x:
            st.caption("On your resume")
            chips(sc.matched, "ok")
        with y:
            st.caption("Missing from your resume")
            chips(sc.missing, "miss")

    st.markdown("#### Recommended practice topics")
    if not report.recommendations:
        st.info("No weak areas detected in this session - try a longer interview or harder questions next.")
    for rec in report.recommendations:
        with st.container(border=True):
            st.markdown(f"<span class='pa-chip {PRIORITY_KIND[rec.priority]}'>{rec.priority} priority</span> <b>{html.escape(rec.topic)}</b>", unsafe_allow_html=True)
            st.write(rec.reason)
            for r in rec.resources:
                src = f" - [{r.source}]({r.source_url})" if r.source_url else (f" - _{r.source}_" if r.source else "")
                st.markdown(f"- **{r.id}** {r.title}  \n  {r.note}{src}")

    if report.next_steps:
        st.markdown("#### Next steps")
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(report.next_steps, start=1)))

    st.markdown("#### 7-day practice plan")
    cols = st.columns(2)
    for i, day in enumerate(report.practice_plan):
        with cols[i % 2], st.container(border=True):
            st.markdown(f"**Day {day.day} - {day.focus}**")
            st.markdown("\n".join(f"- {t}" for t in day.tasks))

    with st.expander("Question-by-question results"):
        rows = [
            {"id": r.question_id, "topic": r.topic, "category": r.category, "score (1-5)": r.overall, "percent": r.percentage, "skipped": r.skipped, "question": r.question}
            for r in report.question_results
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.markdown("#### Export")
    md = report_to_markdown(report, session)
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("report.md", md, f"report_{report.session_id}.md", "text/markdown")
    d2.download_button("report.json", report.model_dump_json(indent=2), f"report_{report.session_id}.json", "application/json")
    d3.download_button(
        "evaluation.json",
        json.dumps({"session_id": session.session_id, "items": session.transcript()}, indent=2),
        f"evaluation_{session.session_id}.json",
        "application/json",
    )
    if d4.button("Save all to outputs/"):
        paths = app.save(profile=profile, question_set=st.session_state.get("question_set"), session=session, report=report)
        st.success("Saved: " + ", ".join(p.name for p in paths) + f" in outputs/sessions/{session.session_id}/")

    st.divider()
    r1, r2 = st.columns(2)
    if r1.button("Practise again with new questions", type="primary"):
        st.session_state.update(question_set=None, session=None, report=None, feedback_for=None, q_started={})
        go("Questions")
    if r2.button("Regenerate report"):
        st.session_state["report"] = None
        st.rerun()
