from collections import Counter

import numpy as np
import pytest

from placement_assistant.rag.bm25 import BM25Index
from placement_assistant.rag.retriever import build_queries, retrieve_for_interview
from placement_assistant.rag.vector_store import HAS_FAISS, VectorStore
from placement_assistant.roles import resolve_role, skill_coverage


def test_knowledge_base_is_valid_and_covers_every_role(offline_app):
    kb = offline_app.kb
    assert len(kb) >= 100
    assert len({r.id for r in kb.records}) == len(kb)
    by_role = kb.stats()["by_role"]
    for role in offline_app.roles:
        assert by_role.get(role.id, 0) >= 6, role.id
    assert kb.stats()["by_category"].get("behavioral", 0) >= 4 and kb.stats()["by_category"].get("hr", 0) >= 3


def test_bm25_ranks_exact_topic_first():
    idx = BM25Index(["sql joins inner left outer", "process thread memory", "react virtual dom"])
    s = idx.scores("left join in SQL")
    assert int(np.argmax(s)) == 0 and s[2] == 0


@pytest.mark.parametrize(
    "query,expected",
    [
        ("difference between process and thread", "OS-001"),
        ("inner join left join sql", "DB-004"),
        ("precision recall f1 score imbalanced", "ML-003"),
        ("docker container vs virtual machine", "DEVOPS-001"),
        ("javascript closure example counter", "JS-001"),
    ],
)
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_obvious_record(offline_app, query, expected, mode):
    ids = [it.record.id for it in offline_app.retriever.search(query, k=3, mode=mode)]
    assert expected in ids


def test_filters_and_exclusions(offline_app):
    r = offline_app.retriever
    hits = r.search("teamwork conflict", k=5, categories=["behavioral"])
    assert hits and all(h.record.category == "behavioral" for h in hits)
    first = r.search("sql joins", k=1)[0].record.id
    assert first not in [h.record.id for h in r.search("sql joins", k=5, exclude_ids={first})]


def test_role_boost_prefers_role_tagged_records(offline_app):
    r = offline_app.retriever
    hits = r.search("testing and deployment pipeline", k=5, roles=["devops_engineer", "general"])
    assert sum("devops_engineer" in h.record.roles for h in hits) >= 3


def test_vector_store_faiss_matches_numpy():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(20, 8)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = v[3] + 0.01
    a = VectorStore(v, use_faiss=True).search(q, 5)
    b = VectorStore(v, use_faiss=False).search(q, 5)
    assert [i for i, _ in a] == [i for i, _ in b] and a[0][0] == 3
    assert VectorStore(v, use_faiss=True).backend == ("faiss" if HAS_FAISS else "numpy")


def test_queries_mix_role_personal_and_gap_signals(offline_app, sample_profile):
    role = resolve_role("Data Analyst", offline_app.roles)
    qs = build_queries(sample_profile, role, "")
    assert qs[0] == role.core_topics[0]
    assert any("OpenCV" in q for q in qs)  # project technologies
    assert "Excel" in qs  # a required skill missing from the resume (gap query)


def test_interview_bundle_is_diverse(offline_app, sample_profile):
    role = resolve_role("Software Engineer", offline_app.roles)
    b = retrieve_for_interview(offline_app.retriever, sample_profile, role, k_technical=12)
    assert 8 <= len(b.technical) <= 12
    assert max(Counter(it.record.topic for it in b.technical).values()) <= 2
    assert {it.record.category for it in b.behavioral} == {"behavioral", "hr"}
    assert any(it.record.id.startswith("DSA") for it in b.technical[:4])


def test_role_resolution(offline_app):
    roles = offline_app.roles
    assert resolve_role("SDE intern", roles).id == "software_engineer"
    assert resolve_role("ml engineer", roles).id == "ml_engineer"
    assert resolve_role("Front-end developer", roles).id == "frontend_developer"
    custom = resolve_role("Quantum Gardener", roles, job_description="We need Python and SQL skills")
    assert custom.is_custom and custom.required_skills == ["Python", "SQL"]


def test_skill_coverage(offline_app, sample_profile):
    role = resolve_role("Software Engineer", offline_app.roles)
    cov = skill_coverage(sample_profile.skills, role)
    assert cov.coverage_pct == 100.0 and not cov.missing
    da = skill_coverage(sample_profile.skills, resolve_role("Data Analyst", offline_app.roles))
    assert "Excel" in da.missing and 0 < da.coverage_pct < 100
