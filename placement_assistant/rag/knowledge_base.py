"""Curated knowledge base: loading, validation and statistics.

Records live in ``data/knowledge_base/*.json`` (one file per domain so team members can
curate in parallel). Each file is ``{"domain": str, "records": [KBRecord, ...]}``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ..schemas import KBRecord


class KnowledgeBaseError(ValueError):
    pass


@dataclass
class KnowledgeBase:
    records: list[KBRecord]
    files: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_id = {r.id: r for r in self.records}

    def __len__(self) -> int:
        return len(self.records)

    def get(self, record_id: str) -> KBRecord | None:
        return self._by_id.get(record_id)

    def get_many(self, ids: list[str]) -> list[KBRecord]:
        return [self._by_id[i] for i in ids if i in self._by_id]

    @staticmethod
    def doc_text(r: KBRecord) -> str:
        """Text that is indexed for retrieval (question + topic/skill tags + short answer).

        Role and category tags are deliberately *not* indexed as text: they are metadata
        used for boosting/filtering, and as text they would match every query that
        mentions the role name. Topic and skill tags are repeated to up-weight these
        curated fields (a simple approximation of BM25F field weighting)."""
        tags = f"{r.topic}. {', '.join(r.skills)}"
        return f"{r.question}\n{tags}\n{tags}\n{r.answer}\nKey points: {'; '.join(r.key_points)}"

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for r in self.records:
            h.update(self.doc_text(r).encode("utf-8"))
        return h.hexdigest()[:16]

    def stats(self) -> dict:
        roles = Counter(role for r in self.records for role in r.roles)
        return {
            "records": len(self.records),
            "files": len(self.files),
            "topics": len({r.topic for r in self.records}),
            "by_category": dict(Counter(r.category for r in self.records)),
            "by_difficulty": dict(Counter(r.difficulty for r in self.records)),
            "by_role": dict(sorted(roles.items(), key=lambda kv: -kv[1])),
        }

    def topics(self) -> list[str]:
        return sorted({r.topic for r in self.records})


def load_knowledge_base(kb_dir: Path, known_roles: set[str] | None = None) -> KnowledgeBase:
    kb_dir = Path(kb_dir)
    files = sorted(kb_dir.glob("*.json"))
    if not files:
        raise KnowledgeBaseError(f"No knowledge-base files found in {kb_dir}")
    records: list[KBRecord] = []
    errors: list[str] = []
    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{f.name}: invalid JSON ({exc})")
            continue
        for i, raw in enumerate(payload.get("records", [])):
            try:
                records.append(KBRecord.model_validate(raw))
            except ValidationError as exc:
                errors.append(f"{f.name}[{i}] {raw.get('id', '?')}: {exc.errors()[0]['msg']}")
    ids = Counter(r.id for r in records)
    dupes = [i for i, n in ids.items() if n > 1]
    if dupes:
        errors.append(f"Duplicate record ids: {', '.join(dupes)}")
    if known_roles:
        allowed = set(known_roles) | {"general"}
        for r in records:
            unknown = [x for x in r.roles if x not in allowed]
            if unknown:
                errors.append(f"{r.id}: unknown role tag(s) {unknown}")
    if errors:
        raise KnowledgeBaseError("Knowledge base validation failed:\n" + "\n".join(errors))
    return KnowledgeBase(records=records, files=[f.name for f in files])
