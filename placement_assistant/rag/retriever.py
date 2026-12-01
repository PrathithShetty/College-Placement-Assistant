"""Task 2 - retrieval over the curated knowledge base.

Three modes, so keyword and semantic retrieval can be compared (P8-P10):

* ``bm25``   - sparse keyword ranking
* ``dense``  - cosine similarity over embeddings (Gemini / SBERT / TF-IDF char n-grams)
* ``hybrid`` - Reciprocal Rank Fusion of both rankings (default)

Role tags act as a *soft* boost (records tagged for the target role, then ``general``),
not a hard filter, because the knowledge base is intentionally small.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..roles import RoleDefinition, role_tags
from ..schemas import Category, RetrievedItem, StudentProfile
from .bm25 import BM25Index
from .embeddings import Embedder, safe_embed_documents
from .knowledge_base import KnowledgeBase
from .vector_store import VectorStore

MODES = ("bm25", "dense", "hybrid")


class Retriever:
    def __init__(
        self,
        kb: KnowledgeBase,
        embedder: Embedder | None = None,
        *,
        mode: str = "hybrid",
        rrf_k: int = 60,
        role_boost: float = 0.25,
        candidate_pool: int = 40,
    ) -> None:
        self.kb = kb
        self.records = kb.records
        self.mode = mode if mode in MODES else "hybrid"
        self.rrf_k = rrf_k
        self.role_boost = role_boost
        self.candidate_pool = candidate_pool
        self.warnings: list[str] = []
        docs = [kb.doc_text(r) for r in self.records]
        self.bm25 = BM25Index(docs)
        self.embedder: Embedder | None = None
        self.store: VectorStore | None = None
        if embedder is not None:
            self.embedder, vectors, warning = safe_embed_documents(embedder, docs)
            if warning:
                self.warnings.append(warning)
            self.store = VectorStore(vectors)

    # ------------------------------------------------------------------ info
    @property
    def embedding_backend(self) -> str:
        return self.embedder.name if self.embedder else "none"

    @property
    def index_backend(self) -> str:
        return self.store.backend if self.store else "none"

    # ---------------------------------------------------------------- scoring
    def _dense_scores(self, query: str) -> np.ndarray | None:
        if self.store is None or self.embedder is None:
            return None
        try:
            return self.store.similarities(self.embedder.embed_query(query))
        except Exception as exc:  # noqa: BLE001 - remote embedding failure at query time
            msg = f"Dense query embedding failed ({exc}); using BM25 only."
            if msg not in self.warnings:
                self.warnings.append(msg)
            return None

    @staticmethod
    def _ranks(scores: np.ndarray, pool: int, positive_only: bool) -> dict[int, int]:
        order = np.argsort(-scores)
        ranks: dict[int, int] = {}
        for rank, idx in enumerate(order[:pool], start=1):
            if positive_only and scores[idx] <= 0:
                break
            ranks[int(idx)] = rank
        return ranks

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        mode: str | None = None,
        roles: list[str] | None = None,
        categories: list[Category] | None = None,
        exclude_ids: set[str] | None = None,
    ) -> list[RetrievedItem]:
        mode = mode or self.mode
        bm = self.bm25.scores(query)
        dense = self._dense_scores(query) if mode in ("dense", "hybrid") else None
        if dense is None and mode in ("dense", "hybrid"):
            mode = "bm25"

        n = len(self.records)
        if mode == "bm25":
            top = bm.max() if n else 0.0
            base = bm / top if top > 0 else bm
            eligible = {i for i in range(n) if bm[i] > 0}
        elif mode == "dense":
            base = dense
            eligible = set(range(n))
        else:
            r_bm = self._ranks(bm, self.candidate_pool, positive_only=True)
            r_de = self._ranks(dense, self.candidate_pool, positive_only=False)
            base = np.zeros(n)
            for i, r in r_bm.items():
                base[i] += 1.0 / (self.rrf_k + r)
            for i, r in r_de.items():
                base[i] += 1.0 / (self.rrf_k + r)
            # rescale so a document ranked first by both methods scores 1.0
            base = base / (2.0 / (self.rrf_k + 1))
            eligible = set(r_bm) | set(r_de)

        role_set = {r.lower() for r in (roles or [])}
        specific = role_set - {"general"}
        cat_set = set(categories or [])
        exclude = exclude_ids or set()
        scored: list[tuple[float, int]] = []
        for i in eligible:
            rec = self.records[i]
            if rec.id in exclude or (cat_set and rec.category not in cat_set):
                continue
            s = float(base[i])
            if role_set:
                if specific & set(rec.roles):
                    s *= 1.0 + self.role_boost
                elif "general" in rec.roles and "general" in role_set:
                    s *= 1.0 + self.role_boost / 2
            scored.append((s, i))
        scored.sort(key=lambda t: -t[0])
        return [
            RetrievedItem(record=self.records[i], score=round(s, 4), rank=rank, method=mode, query=query)
            for rank, (s, i) in enumerate(scored[:k], start=1)
        ]


# ---------------------------------------------------------------------- interview
@dataclass
class RetrievalBundle:
    technical: list[RetrievedItem]
    behavioral: list[RetrievedItem]
    queries: list[str]

    def all_items(self) -> list[RetrievedItem]:
        return self.technical + self.behavioral


def build_queries(profile: StudentProfile, role: RoleDefinition, job_description: str = "") -> list[str]:
    """Interleave three query families so every family is represented in the context:

    * role queries     - one per core topic of the target role (what the role needs)
    * personal queries - the student's project technologies and listed skills (resume-aware)
    * gap queries      - role skills missing from the resume (probe likely weak spots)

    A job description, when given, goes first because it is the most specific signal.
    """
    from ..resume.lexicon import normalize_skill_set

    have = normalize_skill_set(profile.skills)
    role_topics = list(role.core_topics)
    role_sk = {s.lower() for s in role.required_skills + role.nice_to_have}
    gaps = [s for s in role.required_skills if s.lower() not in have]

    personal: list[str] = []
    project_tech = list(dict.fromkeys(t for p in profile.projects for t in p.technologies))
    if project_tech:
        personal.append(", ".join(project_tech[:5]))
    # resume skills that the role also values come first, then other resume skills
    ranked = sorted(profile.skills, key=lambda s: (s.lower() not in role_sk,))
    personal += ranked[:4]

    woven: list[str] = []
    if job_description.strip():
        woven.append(job_description.strip()[:400])
    r, p, g = iter(role_topics), iter(personal), iter(gaps[:2])
    pattern = ["r", "r", "p", "r", "p", "r", "g", "r", "p", "r", "g", "r", "p"]
    sources = {"r": r, "p": p, "g": g}
    for key in pattern:
        nxt = next(sources[key], None)
        if nxt:
            woven.append(nxt)
    for rest in (r, p, g):
        woven.extend(x for x in rest if x)
    return list(dict.fromkeys(q.strip() for q in woven if q and q.strip()))


def retrieve_for_interview(
    retriever: Retriever,
    profile: StudentProfile,
    role: RoleDefinition,
    *,
    job_description: str = "",
    k_technical: int = 12,
    k_behavioral: int = 4,
    per_query: int = 4,
    max_per_topic: int = 2,
    mode: str | None = None,
    exclude_ids: set[str] | None = None,
) -> RetrievalBundle:
    """Multi-query retrieval with round-robin merging and topic diversity.

    Each query contributes its best results in turn (rank 1 of every query, then rank 2,
    ...), so no single query can crowd out the others; at most ``max_per_topic`` records
    per topic are kept. The resulting order is the priority order for question selection.
    ``exclude_ids`` skips records asked in earlier practice sessions (falls back to them
    only if nothing else is left).
    """
    tags = role_tags(role)
    queries = build_queries(profile, role, job_description)
    excl = set(exclude_ids or ())
    per_query_results = [
        retriever.search(q, k=per_query, mode=mode, roles=tags, categories=["technical"], exclude_ids=excl) for q in queries
    ]

    chosen: list[RetrievedItem] = []
    seen: set[str] = set()
    per_topic: dict[str, int] = {}
    for depth in range(per_query):
        for results in per_query_results:
            if depth >= len(results) or len(chosen) >= k_technical:
                continue
            it = results[depth]
            if it.record.id in seen or per_topic.get(it.record.topic, 0) >= max_per_topic:
                continue
            seen.add(it.record.id)
            per_topic[it.record.topic] = per_topic.get(it.record.topic, 0) + 1
            chosen.append(it)
    technical = [it.model_copy(update={"rank": i}) for i, it in enumerate(chosen, start=1)]

    beh_query = "teamwork conflict challenge failure deadline leadership initiative learning problem solving"
    hr_query = "tell me about yourself why should we hire you strengths weaknesses motivation company"

    def soft(query: str, cat: str, k: int) -> list[RetrievedItem]:
        found = retriever.search(query, k=k, mode=mode, roles=tags, categories=[cat], exclude_ids=excl)
        return found or retriever.search(query, k=k, mode=mode, roles=tags, categories=[cat])

    behavioral = soft(beh_query, "behavioral", max(2, k_behavioral - 2)) + soft(hr_query, "hr", 2)
    return RetrievalBundle(technical=technical, behavioral=behavioral, queries=queries + [beh_query, hr_query])
