"""Validate the curated knowledge base and print coverage statistics.

Usage:  python scripts/validate_kb.py
Exit code 1 if any record is invalid (missing fields, bad ids, unknown role tags, duplicates).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.config import get_settings  # noqa: E402
from placement_assistant.rag.knowledge_base import KnowledgeBaseError, load_knowledge_base  # noqa: E402
from placement_assistant.roles import load_roles  # noqa: E402


def main() -> int:
    s = get_settings()
    roles = load_roles(s.roles_path)
    try:
        kb = load_knowledge_base(s.kb_dir, known_roles={r.id for r in roles})
    except KnowledgeBaseError as exc:
        print(exc)
        return 1
    print(json.dumps(kb.stats(), indent=2))
    thin = [r.id for r in roles if kb.stats()["by_role"].get(r.id, 0) < 6]
    if thin:
        print("Roles with fewer than 6 tagged records (consider adding more):", ", ".join(thin))
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
