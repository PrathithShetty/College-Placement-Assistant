"""AI-Powered College Placement Preparation Assistant - Streamlit entry point.

Run:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Placement Prep Assistant", page_icon=":material/school:", layout="wide")

from placement_assistant.deps import explain, missing_packages  # noqa: E402

if _missing := missing_packages():  # wrong interpreter or empty .venv: say how to fix it
    st.error("The app cannot start because some Python packages are missing.", icon=":material/error:")
    st.code(explain(_missing, "-m streamlit run app.py"), language=None)
    st.stop()

from ui import page_about, page_interview, page_kb, page_profile, page_prompt_lab, page_questions, page_report  # noqa: E402
from ui.state import PAGES, get_app, init_state, reset_workflow, step_status  # noqa: E402
from ui.widgets import inject_css  # noqa: E402

RENDERERS = {
    "Profile": page_profile.render,
    "Questions": page_questions.render,
    "Interview": page_interview.render,
    "Report": page_report.render,
    "Prompt Lab": page_prompt_lab.render,
    "Knowledge Base": page_kb.render,
    "About": page_about.render,
}
STEP_LABEL = {"Profile": "1. Profile", "Questions": "2. Questions", "Interview": "3. Interview", "Report": "4. Report"}


def sidebar(app) -> None:
    with st.sidebar:
        st.markdown("### Placement Prep Assistant")
        st.caption("Resume-aware mock interviews with RAG and rubric-based feedback.")
        if app.online:
            st.success(f"Gemini connected - `{app.llm.model}`", icon=":material/bolt:")
        elif app.llm_problem:
            st.error("Gemini API key rejected by Google - running offline (rule-based).", icon=":material/error:")
            st.caption(
                "Create a key at aistudio.google.com/apikey (it starts with `AIza`), then run "
                "`.venv\\Scripts\\python.exe scripts\\set_gemini_key.py` and restart the app."
            )
        else:
            st.warning("Offline mode - rule-based fallbacks. Set GEMINI_API_KEY for LLM features.", icon=":material/cloud_off:")

        done = step_status()

        def label(p: str) -> str:
            base = STEP_LABEL.get(p, p)
            return f"{base}  ✓" if done.get(p) else base

        current = st.session_state.get("page", "Profile")
        choice = st.radio("Navigate", PAGES, index=PAGES.index(current), format_func=label, label_visibility="collapsed")
        if choice != current:
            st.session_state["page"] = choice
            st.rerun()

        sess = st.session_state.get("session")
        if sess is not None:
            a, t = sess.progress()
            st.progress(a / t if t else 0.0, text=f"Interview: {a}/{t}")

        with st.expander("Settings"):
            st.session_state["redact_pii"] = st.toggle(
                "Anonymise resume before LLM calls", value=st.session_state.get("redact_pii", True),
                help="Removes name, email, phone, links and personal-detail lines before any text is sent to Gemini.",
            )
            st.caption(f"Embeddings: {app.retriever.embedding_backend} - index: {app.retriever.index_backend}")
            if app.online and st.button("Test Gemini connection"):
                try:
                    out = app.llm.ping()
                    st.success(f"OK in {out.latency_ms:.0f} ms")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
        if st.button("Start over", help="Clear the resume, questions and answers"):
            reset_workflow()
            st.rerun()
        st.caption("Scores are practice feedback, not hiring decisions.")


def main() -> None:
    init_state()
    inject_css()
    app = get_app()
    sidebar(app)
    RENDERERS[st.session_state.get("page", "Profile")]()


main()
