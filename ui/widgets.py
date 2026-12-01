"""Small rendering helpers shared by the pages (chips, badges, score cards)."""

from __future__ import annotations

import html

import streamlit as st

from placement_assistant.schemas import CRITERIA, AnswerEvaluation, InterviewQuestion

CSS = """
<style>
:root {
  --pa-blue: #2f5bd3; --pa-teal: #1a9c8c; --pa-amber: #c98a12; --pa-red: #c8553d; --pa-ink-soft: rgba(127,127,127,.85);
}
.block-container { padding-top: 3.4rem; max-width: 1180px; }
.pa-eyebrow { letter-spacing: .14em; text-transform: uppercase; font-size: .72rem; font-weight: 700; color: var(--pa-blue); margin-bottom: .1rem; }
.pa-title { font-size: 1.9rem; font-weight: 750; line-height: 1.15; margin: 0 0 .25rem 0; }
.pa-sub { color: var(--pa-ink-soft); margin-bottom: 1.1rem; }
.pa-chip { display:inline-block; padding: .14rem .55rem; margin: 0 .3rem .35rem 0; border-radius: 999px; font-size: .80rem;
  background: rgba(47,91,211,.10); border: 1px solid rgba(47,91,211,.28); }
.pa-chip.ok { background: rgba(26,156,140,.12); border-color: rgba(26,156,140,.38); }
.pa-chip.miss { background: rgba(200,85,61,.10); border-color: rgba(200,85,61,.35); }
.pa-chip.muted { background: rgba(127,127,127,.10); border-color: rgba(127,127,127,.30); }
.pa-badge { display:inline-block; padding: .08rem .5rem; border-radius: 6px; font-size: .72rem; font-weight: 650; letter-spacing: .02em;
  margin-right: .3rem; text-transform: uppercase; background: rgba(127,127,127,.14); }
.pa-badge.technical { background: rgba(47,91,211,.14); color: var(--pa-blue); }
.pa-badge.project { background: rgba(26,156,140,.15); color: var(--pa-teal); }
.pa-badge.behavioral, .pa-badge.hr { background: rgba(201,138,18,.16); color: var(--pa-amber); }
.pa-badge.easy { background: rgba(26,156,140,.12); } .pa-badge.medium { background: rgba(201,138,18,.12); } .pa-badge.hard { background: rgba(200,85,61,.13); }
.pa-q { font-size: 1.18rem; font-weight: 620; line-height: 1.45; margin: .45rem 0 .35rem 0; }
.pa-muted { color: var(--pa-ink-soft); font-size: .88rem; }
.pa-score { font-size: 2.4rem; font-weight: 780; line-height: 1; }
.pa-list-good li::marker { color: var(--pa-teal); } .pa-list-fix li::marker { color: var(--pa-amber); }
.pa-note { border-left: 3px solid var(--pa-blue); padding: .4rem .75rem; background: rgba(47,91,211,.06); border-radius: 0 6px 6px 0; font-size: .88rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, sub: str = "") -> None:
    st.markdown(
        f"<div class='pa-eyebrow'>{html.escape(eyebrow)}</div><div class='pa-title'>{html.escape(title)}</div>"
        + (f"<div class='pa-sub'>{html.escape(sub)}</div>" if sub else ""),
        unsafe_allow_html=True,
    )


def chips(items: list[str], kind: str = "") -> None:
    if not items:
        st.markdown("<span class='pa-muted'>none</span>", unsafe_allow_html=True)
        return
    st.markdown("".join(f"<span class='pa-chip {kind}'>{html.escape(i)}</span>" for i in items), unsafe_allow_html=True)


def badges(*labels: str) -> str:
    return "".join(f"<span class='pa-badge {html.escape(l.lower())}'>{html.escape(l)}</span>" for l in labels if l)


def question_card(q: InterviewQuestion, *, index: int | None = None, total: int | None = None, show_rationale: bool = True) -> None:
    prefix = f"Question {index} of {total}" if index and total else q.id.upper()
    st.markdown(
        f"<div class='pa-muted'>{html.escape(prefix)}</div>"
        + badges(q.category, q.difficulty, q.topic)
        + f"<div class='pa-q'>{html.escape(q.question)}</div>",
        unsafe_allow_html=True,
    )
    if show_rationale and q.rationale:
        st.markdown(f"<div class='pa-muted'>Why this question: {html.escape(q.rationale)}</div>", unsafe_allow_html=True)


LABELS = {"correctness": "Correctness", "relevance": "Relevance", "clarity": "Clarity", "technical_depth": "Depth"}
METHOD_LABEL = {
    "llm-structured": "LLM - structured rubric prompt",
    "heuristic": "Rule-based estimate (offline)",
    "skipped": "Skipped",
    "llm-baseline": "LLM - baseline prompt",
}


def evaluation_card(ev: AnswerEvaluation, q: InterviewQuestion | None = None) -> None:
    with st.container(border=True):
        top = st.columns([1.3, 1, 1, 1, 1])
        with top[0]:
            st.markdown(f"<div class='pa-muted'>Overall (1-5)</div><div class='pa-score'>{ev.overall:.2f}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='pa-muted'>{ev.percentage:.0f}% &middot; {html.escape(METHOD_LABEL.get(ev.method, ev.method))}</div>", unsafe_allow_html=True)
        for col, c in zip(top[1:], CRITERIA):
            col.metric(LABELS[c], f"{getattr(ev.scores, c)}/5")
        if ev.rationale:
            st.caption(ev.rationale)
        left, right = st.columns(2)
        with left:
            st.markdown("**What went well**")
            st.markdown("<ul class='pa-list-good'>" + "".join(f"<li>{html.escape(s)}</li>" for s in ev.strengths or ["-"]) + "</ul>", unsafe_allow_html=True)
        with right:
            st.markdown("**How to improve**")
            st.markdown("<ul class='pa-list-fix'>" + "".join(f"<li>{html.escape(s)}</li>" for s in ev.improvements or ["-"]) + "</ul>", unsafe_allow_html=True)
        if ev.missing_points:
            st.markdown("**Points you missed:** " + "; ".join(html.escape(p) for p in ev.missing_points[:5]), unsafe_allow_html=True)
        with st.expander("Model answer outline"):
            st.markdown(ev.model_answer_outline or "-")
        if ev.follow_up_question:
            st.markdown(f"<div class='pa-note'><b>Likely follow-up:</b> {html.escape(ev.follow_up_question)}</div>", unsafe_allow_html=True)
        for w in ev.warnings:
            st.caption(f"Note: {w}")
