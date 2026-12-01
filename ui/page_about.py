"""About - architecture, data contracts, guardrails and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .state import get_app
from .widgets import header


def render() -> None:
    app = get_app()
    header("About", "How the assistant works",
           "A prompt-engineered GenAI workflow for resume-aware interview practice. No model training: curated knowledge base + prompt-driven LLM calls.")
    st.markdown("**Runtime status**")
    st.dataframe(pd.DataFrame(list(app.status().items()), columns=["component", "value"]), hide_index=True)

    st.markdown("#### Workflow and data contracts")
    st.code(
        "Resume PDF -> profile.json -> role + profile + retrieved context -> questions[] -> answers[] -> evaluation.json -> final report",
        language="text",
    )
    st.markdown(
        """
| Module (team task) | Input | What it does | Output |
|---|---|---|---|
| 1. Resume Analysis & Profiling | resume PDF | PyMuPDF text, anonymised LLM extraction validated against the resume (or rule-based parser) | `profile.json` |
| 2. RAG & Question Retrieval | profile + target role | multi-query BM25 / dense / hybrid retrieval with role boost, grounded question generation | `questions.json` + retrieved context |
| 3. Mock Interview & Evaluation | questions + text answers | single interview sequence, rubric scoring (correctness, relevance, clarity, depth) | `evaluation.json` |
| 4. Reporting & Prompt Evaluation | modules 1-3 | readiness score, strengths/gaps, recommendations, 7-day plan, prompt comparison | Streamlit app + `report.md` |
"""
    )
    st.markdown("#### Guardrails")
    st.markdown(
        """
- API keys only from environment variables / `.env`; never stored in code or outputs.
- The LLM never sees the student's name, email, phone, links or personal-detail lines (date of birth, gender, ...).
- All LLM output is parsed and validated against a schema; invalid JSON triggers one repair retry, then a rule-based fallback.
- Extracted skills are checked against the resume text; skills the resume never mentions are dropped.
- Overall scores are computed in code from the four rubric scores, never taken from the model.
- Candidate answers are delimited and treated as data (prompt-injection guard).
- Scores are framed as practice feedback, not hiring decisions.
"""
    )
    st.markdown("#### Known limitations")
    st.markdown(
        """
- Quality depends on resume formatting (scanned PDFs need OCR, which is out of scope) and on LLM behaviour.
- The knowledge base (about 110 records) and the prompt test set (12 answers) are small.
- Offline rule-based scores are rough estimates based on keyword coverage and structure, not true understanding.
- LLM judges can be biased (verbosity, position); spot-check important feedback manually.
"""
    )
