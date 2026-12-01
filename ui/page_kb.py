"""Knowledge Base explorer and retrieval playground (Task 2)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .state import get_app
from .widgets import badges, header


def render() -> None:
    app = get_app()
    kb = app.kb
    stats = kb.stats()
    header("Curated knowledge base", "Question bank & retrieval playground",
           "Every record has a question, topic/skill tags, role tags, difficulty, a short answer, key points, a preparation note and a source.")
    m = st.columns(4)
    m[0].metric("Records", stats["records"])
    m[1].metric("Topics", stats["topics"])
    m[2].metric("Files", stats["files"])
    m[3].metric("Embeddings", app.retriever.embedding_backend)

    tab_play, tab_browse, tab_stats = st.tabs(["Retrieval playground", "Browse", "Coverage"])
    with tab_play:
        c1, c2, c3 = st.columns([2.2, 1.2, 0.8])
        query = c1.text_input("Query", value="how do database indexes speed up joins")
        role_names = ["(no role boost)"] + [r.name for r in app.roles]
        role_name = c2.selectbox("Boost role", role_names)
        k = c3.number_input("top-k", 1, 10, 5)
        roles = None
        if role_name != role_names[0]:
            rid = next(r.id for r in app.roles if r.name == role_name)
            roles = [rid, "general"]
        st.caption("Compare keyword (BM25), dense-embedding and hybrid (Reciprocal Rank Fusion) retrieval on the same query.")
        cols = st.columns(3)
        for col, mode in zip(cols, ["bm25", "dense", "hybrid"]):
            with col:
                st.markdown(f"**{mode}**")
                for it in app.retriever.search(query, k=int(k), mode=mode, roles=roles):
                    with st.container(border=True):
                        st.markdown(f"<span class='pa-muted'>#{it.rank} - {it.record.id} - score {it.score:.3f}</span><br>{it.record.question}", unsafe_allow_html=True)
        for w in app.retriever.warnings:
            st.caption(f"Note: {w}")

    with tab_browse:
        f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1.4])
        role_opts = ["all"] + [r.id for r in app.roles] + ["general"]
        role_f = f1.selectbox("Role tag", role_opts)
        cat_f = f2.selectbox("Category", ["all", "technical", "project", "behavioral", "hr"])
        diff_f = f3.selectbox("Difficulty", ["all", "easy", "medium", "hard"])
        text_f = f4.text_input("Contains")
        recs = [
            r for r in kb.records
            if (role_f == "all" or role_f in r.roles)
            and (cat_f == "all" or r.category == cat_f)
            and (diff_f == "all" or r.difficulty == diff_f)
            and (not text_f or text_f.lower() in (r.question + r.topic + " ".join(r.skills)).lower())
        ]
        st.caption(f"{len(recs)} records")
        st.dataframe(pd.DataFrame([{"id": r.id, "topic": r.topic, "category": r.category, "difficulty": r.difficulty,
                                    "roles": ", ".join(r.roles), "question": r.question} for r in recs]), hide_index=True)
        if recs:
            pick = st.selectbox("Open record", [r.id for r in recs])
            r = kb.get(pick)
            with st.container(border=True):
                st.markdown(badges(r.category, r.difficulty, r.topic), unsafe_allow_html=True)
                st.markdown(f"**{r.question}**")
                st.write(r.answer)
                st.markdown("**Key points**\n" + "\n".join(f"- {p}" for p in r.key_points))
                if r.resource:
                    st.markdown(f"**Practice:** {r.resource}")
                st.caption(f"Source: {r.source}" + (f" - {r.source_url}" if r.source_url else ""))

    with tab_stats:
        a, b = st.columns(2)
        with a:
            st.caption("Records per role tag")
            st.bar_chart(pd.Series(stats["by_role"], name="records"), horizontal=True, height=300)
        with b:
            st.caption("Records per difficulty and category")
            st.bar_chart(pd.Series(stats["by_difficulty"], name="records"), height=140)
            st.bar_chart(pd.Series(stats["by_category"], name="records"), height=140)
        st.caption("To add records, edit the JSON files in data/knowledge_base/ and run `python scripts/validate_kb.py`.")
