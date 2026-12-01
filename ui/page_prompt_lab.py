"""Prompt Lab - baseline vs structured prompt comparison on a fixed test set (Task 4)."""

from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

from placement_assistant.experiments.prompt_comparison import (
    ALL_VARIANTS,
    LLM_VARIANTS,
    load_test_set,
    run_comparison,
    save_run,
)
from placement_assistant.prompts import (
    PROMPT_REGISTRY,
    baseline_evaluation_prompt,
    profile_extraction_prompt,
    question_generation_prompt,
    report_narrative_prompt,
    structured_evaluation_prompt,
)
from placement_assistant.schemas import InterviewQuestion

from .state import get_app
from .widgets import header

VARIANT_HELP = {
    "baseline": '"Evaluate this interview answer." - no rubric, no schema',
    "structured_prompt_only": "Role + context + rubric + JSON schema, plain text mode",
    "structured_json_mode": "Same structured prompt with Gemini JSON mode (what the app uses)",
    "heuristic": "Rule-based scorer (offline reference, not an LLM)",
}


def render() -> None:
    app = get_app()
    header("Prompt engineering", "Prompt Lab",
           "Compare a baseline prompt with the structured rubric + JSON prompt on the same fixed answers. Report what you observe; small test sets are indicative only.")
    tab_run, tab_prompts, tab_set = st.tabs(["Run comparison", "Prompt templates", "Test set"])
    items = load_test_set(app.settings.test_set_path)

    with tab_run:
        if not app.online:
            st.info("Offline mode: only the rule-based variant can run. Set GEMINI_API_KEY to compare the LLM prompts.")
        options = list(ALL_VARIANTS) if app.online else ["heuristic"]
        variants = st.multiselect("Variants", options, default=options, format_func=lambda v: f"{v} - {VARIANT_HELP[v]}")
        c1, c2 = st.columns([1, 2])
        repeats = c1.number_input("Repeats per LLM variant (consistency)", 1, 3, 1)
        n_calls = sum(len(items) * (1 if v == "heuristic" else repeats) for v in variants)
        c2.caption(f"{len(items)} test answers - about {n_calls - (len(items) if 'heuristic' in variants else 0)} LLM calls.")
        if st.button("Run comparison", type="primary", disabled=not variants):
            bar = st.progress(0.0, text="Starting...")
            run = run_comparison(items, app.llm, variants=variants, repeats=int(repeats),
                                 progress=lambda d, t, label: bar.progress(d / t, text=f"{d}/{t} - {label}"))
            bar.empty()
            st.session_state["comparison"] = run
        run = st.session_state.get("comparison")
        if run is not None:
            _results(app, run)

    with tab_prompts:
        _prompt_viewer(items)

    with tab_set:
        st.caption("Reference quality labels are author-assigned; spot-check and adjust them before reporting agreement numbers.")
        st.dataframe(pd.DataFrame([{"id": i.id, "role": i.role, "topic": i.topic, "quality": i.reference_quality, "ref score": i.reference_score, "question": i.question, "answer": i.answer} for i in items]), hide_index=True)


def _results(app, run) -> None:
    st.markdown(f"**Results** - model `{run.model}` - started {run.started_at}")
    summ = pd.DataFrame([asdict(s) for s in run.summaries]).set_index("variant")
    pretty = summ.rename(columns={
        "json_validity_strict": "JSON valid (strict)", "json_validity_lenient": "JSON valid (lenient)",
        "field_completeness": "required fields", "avg_latency_ms": "avg latency (ms)", "score_extracted_rate": "score extractable",
        "mae_vs_reference": "MAE vs ref", "spearman_vs_reference": "Spearman vs ref", "score_stdev_across_repeats": "score SD (repeats)",
    })
    st.dataframe(pretty)
    c1, c2 = st.columns(2)
    with c1:
        st.caption("JSON validity and required-field completeness (0-1)")
        st.bar_chart(summ[["json_validity_strict", "field_completeness"]], height=240)
    with c2:
        st.caption("Average latency (ms)")
        st.bar_chart(summ[["avg_latency_ms"]], height=240)

    st.markdown("**Manual relevance rating (1-5)** - rate how relevant and useful each feedback is, then save.")
    rows = pd.DataFrame([{"variant": r.variant, "item": r.item_id, "repeat": r.repeat, "overall": r.overall,
                          "ref": r.reference_score, "manual_relevance_1to5": None, "output": r.raw_output[:600]} for r in run.items])
    edited = st.data_editor(
        rows, hide_index=True, disabled=["variant", "item", "repeat", "overall", "ref", "output"],
        column_config={"manual_relevance_1to5": st.column_config.NumberColumn("relevance (1-5)", min_value=1, max_value=5, step=1)},
        key="manual_ratings",
    )
    rated = edited.dropna(subset=["manual_relevance_1to5"])
    if not rated.empty:
        st.dataframe(rated.groupby("variant")["manual_relevance_1to5"].agg(["mean", "count"]).rename(columns={"mean": "mean relevance"}))

    if st.button("Save results to outputs/experiments/"):
        for r, val in zip(run.items, edited["manual_relevance_1to5"].tolist()):
            r.manual_relevance_1to5 = "" if pd.isna(val) else str(int(val))
        jpath, cpath = save_run(run, app.settings.outputs_dir / "experiments")
        st.success(f"Saved {jpath.name} and {cpath.name}")
    st.download_button("Download results JSON", json.dumps(run.to_dict(), indent=2), "prompt_comparison.json", "application/json")
    with st.expander("Raw model outputs"):
        for r in run.items:
            st.markdown(f"**{r.variant} - {r.item_id} (repeat {r.repeat})** - strict JSON: {r.json_valid_strict}, fields: {r.field_completeness:.2f}, overall: {r.overall}")
            st.code(r.raw_output or r.error or "(empty)", language="json" if r.json_valid_lenient else "text")


def _prompt_viewer(items) -> None:
    name = st.selectbox("Template", list(PROMPT_REGISTRY), format_func=lambda k: f"{k} - {PROMPT_REGISTRY[k].purpose}")
    spec = PROMPT_REGISTRY[name]
    st.caption(f"Version {spec.version} - techniques: " + ", ".join(spec.techniques))
    it = items[0]
    q = InterviewQuestion(id=it.id, question=it.question, category=it.category, topic=it.topic, difficulty=it.difficulty, expected_points=it.expected_points)
    app = get_app()
    if name == "profile_extraction":
        system, user = profile_extraction_prompt("[CANDIDATE]\n[EMAIL] | [PHONE]\nEDUCATION\nB.Tech CSE ...\nSKILLS\nPython, SQL ...")
    elif name == "question_generation":
        recs = app.kb.records[:3]
        system, user = question_generation_prompt(role_name="Software Engineer", role_topics=["Data structures", "DBMS and SQL"],
                                                  profile_view={"skills": ["Python", "SQL"], "projects": [{"name": "Demo project", "technologies": ["Flask"]}]},
                                                  context=recs, mix={"project": 1, "technical": 3, "behavioral": 1, "hr": 0})
    elif name == "evaluation_baseline":
        system, user = baseline_evaluation_prompt(it.question, it.answer)
    elif name == "evaluation_structured":
        system, user = structured_evaluation_prompt(question=q, answer=it.answer, target_role=it.role)
    else:
        system, user = report_narrative_prompt(target_role="Software Engineer", facts={"readiness_score_percent": 62.5, "topic_scores_out_of_5": {"Hashing": 2.4, "OOP": 4.1}})
    st.markdown("**System instruction**")
    st.code(system or "(none)", language="text")
    st.markdown("**User prompt (rendered with sample data)**")
    st.code(user, language="text")
