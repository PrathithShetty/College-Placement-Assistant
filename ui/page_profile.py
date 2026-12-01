"""Step 1 - upload resume, choose target role, review the extracted profile (Task 1)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from placement_assistant.resume.lexicon import canonicalize
from placement_assistant.resume.pdf_text import ResumeExtractionError
from placement_assistant.roles import skill_coverage
from placement_assistant.schemas import clean_str_list

from .state import get_app, go
from .widgets import chips, header

OTHER = "Other (type a role)"


def _role_picker(app) -> None:
    names = [r.name for r in app.roles] + [OTHER]
    current = st.session_state.get("role_choice") or names[0]
    choice = st.selectbox("Target job role", names, index=names.index(current) if current in names else 0)
    st.session_state["role_choice"] = choice
    custom = ""
    if choice == OTHER:
        custom = st.text_input("Role title", value=st.session_state.get("custom_role", ""), placeholder="e.g. SDE intern, Cloud Support Associate")
        st.session_state["custom_role"] = custom
    jd = st.text_area(
        "Job description (optional)",
        value=st.session_state.get("jd", ""),
        height=110,
        placeholder="Paste the job description to tailor retrieval and questions.",
    )
    st.session_state["jd"] = jd
    role_text = custom if choice == OTHER else choice
    if role_text.strip():
        st.session_state["role"] = app.resolve_role(role_text, jd)
        r = st.session_state["role"]
        if r.is_custom:
            st.caption(f"Not a predefined role - using topics from the closest match. {r.description}")
        elif choice == OTHER:
            st.caption(f"Matched to the predefined role **{r.name}**.")


def _analyze(app, text: str, source: str) -> None:
    with st.spinner("Extracting your profile..."):
        profile = app.build_profile(text, redact=st.session_state.get("redact_pii", True))
    st.session_state.update(
        resume_text=text, resume_source=source, profile=profile, question_set=None, session=None, report=None, feedback_for=None
    )


def render() -> None:
    app = get_app()
    header("Step 1 - Student profile", "Upload your resume and pick a target role",
           "Your resume is parsed into a structured profile (skills, projects, education, experience) that drives retrieval and questions.")

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Resume**")
            upload = st.file_uploader("Resume PDF (text-based, up to 8 MB)", type=["pdf"], label_visibility="collapsed")
            c1, c2 = st.columns(2)
            analyze = c1.button("Analyze resume", type="primary", disabled=upload is None)
            sample = c2.button("Use sample resume")
            with st.expander("...or paste resume text"):
                pasted = st.text_area("Resume text", height=180, label_visibility="collapsed")
                paste_go = st.button("Analyze pasted text", disabled=not pasted.strip())
        with st.container(border=True):
            _role_picker(app)

        try:
            if analyze and upload is not None:
                text, warns = app.resume_text_from_pdf(upload.getvalue())
                _analyze(app, text, upload.name)
                for w in warns:
                    st.warning(w)
            elif sample:
                path = app.settings.sample_resume_path
                text, _ = app.resume_text_from_pdf(path.read_bytes())
                _analyze(app, text, "sample_resume.pdf (fictional)")
            elif paste_go and pasted.strip():
                _analyze(app, pasted, "pasted text")
        except ResumeExtractionError as exc:
            st.error(str(exc))
        except FileNotFoundError:
            st.error("Sample resume not found. Run `python scripts/make_sample_resume.py` first.")

    with right:
        profile = st.session_state.get("profile")
        if profile is None:
            with st.container(border=True):
                st.markdown("**What happens next**")
                st.markdown(
                    "1. Text is extracted from the PDF with PyMuPDF.\n"
                    "2. A profile is built: with a Gemini key, an LLM extracts it from an *anonymised* copy "
                    "(name, email, phone and links removed) and the result is validated against your resume; "
                    "offline, a rule-based parser and skill lexicon are used.\n"
                    "3. You can correct the skill list before generating questions."
                )
            return
        _profile_summary(profile)
    _profile_details(profile)


def _profile_summary(profile) -> None:
    role = st.session_state.get("role")
    with st.container(border=True):
        st.markdown(f"#### {profile.name or 'Your profile'}")
        method = {"llm": "LLM extraction (validated)", "heuristic": "Rule-based parser", "manual": "Edited by you"}[profile.extraction_method]
        st.caption(f"Source: {st.session_state.get('resume_source')} - {method}")
        if profile.headline:
            st.write(profile.headline)
        for w in profile.warnings:
            st.warning(w)

        st.markdown("**Skills**")
        chips(profile.skills)
        with st.expander("Edit skills"):
            edited = st.text_area("Comma-separated skills", ", ".join(profile.skills), height=90)
            if st.button("Save skills"):
                skills = clean_str_list(canonicalize(s) for s in edited.split(","))
                st.session_state["profile"] = profile.model_copy(update={"skills": skills, "extraction_method": "manual"})
                st.session_state["question_set"] = None
                st.rerun()

        if role is not None:
            cov = skill_coverage(profile.skills, role)
            st.markdown(f"**Fit for {role.name}: {cov.coverage_pct:.0f}% of core skills on your resume**")
            st.progress(min(1.0, cov.coverage_pct / 100))
            a, b = st.columns(2)
            with a:
                st.caption("Matched")
                chips(cov.matched, "ok")
            with b:
                st.caption("Not shown on your resume")
                chips(cov.missing, "miss")
        if role is not None and st.button("Next: generate interview questions", type="primary"):
            go("Questions")


def _profile_details(profile) -> None:
    st.markdown("##### Profile details")
    tabs = st.tabs(["Projects", "Education", "Experience", "Other", "JSON"])
    with tabs[0]:
        if not profile.projects:
            st.info("No projects detected.")
        cols = st.columns(min(3, max(1, len(profile.projects))))
        for i, p in enumerate(profile.projects):
            with cols[i % len(cols)], st.container(border=True):
                st.markdown(f"**{p.name}**")
                if p.description:
                    st.write(p.description)
                chips(p.technologies, "muted")
    with tabs[1]:
        if profile.education:
            st.dataframe(pd.DataFrame([e.model_dump() for e in profile.education]), hide_index=True)
        else:
            st.info("No education entries detected.")
    with tabs[2]:
        if not profile.experience:
            st.info("No experience detected.")
        for x in profile.experience:
            with st.container(border=True):
                st.markdown(f"**{x.role}**" + (f" - {x.organization}" if x.organization else ""))
                if x.duration:
                    st.caption(x.duration)
                if x.description:
                    st.write(x.description)
    with tabs[3]:
        st.markdown("**Certifications**")
        st.write("\n".join(f"- {c}" for c in profile.certifications) or "-")
        st.markdown("**Achievements & activities**")
        st.write("\n".join(f"- {c}" for c in profile.achievements) or "-")
    with tabs[4]:
        payload = profile.model_dump(exclude={"contact"})
        st.json(payload, expanded=False)
        st.download_button("Download profile.json", json.dumps(payload, indent=2), "profile.json", "application/json")
