"""Session-state helpers and the cached application instance."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import streamlit as st

from placement_assistant.config import get_settings
from placement_assistant.pipeline import PlacementAssistant

PAGES = ["Profile", "Questions", "Interview", "Report", "Prompt Lab", "Knowledge Base", "About"]

DEFAULTS: dict[str, Any] = {
    "page": "Profile",
    "resume_text": "",
    "resume_source": "",
    "profile": None,
    "role": None,
    "role_choice": None,
    "custom_role": "",
    "jd": "",
    "question_set": None,
    "session": None,
    "report": None,
    "report_warnings": [],
    "asked_ids": set(),
    "feedback_for": None,
    "q_started": {},
    "comparison": None,
    "num_questions": 6,
    "retrieval_mode": "hybrid",
    "redact_pii": True,
    "avoid_repeats": True,
}


def init_state() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v.copy() if isinstance(v, (set, dict, list)) else v


def reset_workflow() -> None:
    """Clear the student's data but keep settings and the asked-question history."""
    for k in ("resume_text", "resume_source", "profile", "role", "question_set", "session", "report", "feedback_for", "comparison"):
        st.session_state[k] = DEFAULTS[k]
    st.session_state["report_warnings"] = []
    st.session_state["q_started"] = {}
    st.session_state["page"] = "Profile"


def go(page: str) -> None:
    st.session_state["page"] = page
    st.rerun()


@st.cache_resource(show_spinner="Loading knowledge base and building the retrieval index...")
def _assistant(api_key_present: bool, model: str, embedding_backend: str, _key: str) -> PlacementAssistant:
    settings = get_settings()
    problem = ""
    if settings.llm_enabled:
        # One free metadata call: a wrong or revoked key is reported in the sidebar instead of
        # showing "connected" and then failing on every Gemini step.
        from placement_assistant.llm.gemini import check_gemini_key

        status, detail = check_gemini_key(settings.gemini_api_key, settings.gemini_model)
        if status == "invalid":
            settings = replace(settings, gemini_api_key="")
            problem = detail
    app = PlacementAssistant(settings)
    app.llm_problem = problem
    return app


def get_app() -> PlacementAssistant:
    s = get_settings()
    return _assistant(bool(s.gemini_api_key), s.gemini_model, s.embedding_backend, s.gemini_api_key[-6:] if s.gemini_api_key else "")


def step_status() -> dict[str, bool]:
    sess = st.session_state.get("session")
    return {
        "Profile": st.session_state.get("profile") is not None,
        "Questions": st.session_state.get("question_set") is not None,
        "Interview": bool(sess and sess.is_complete),
        "Report": st.session_state.get("report") is not None,
    }
