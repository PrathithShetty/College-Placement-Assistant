"""Compare BM25, dense and hybrid retrieval on paraphrased probe queries.

Each probe is written in different words from the knowledge-base question it should
find (so exact keyword overlap is limited). Reports hit@1, hit@3 and MRR@10 per mode.

Usage:  python scripts/evaluate_retrieval.py            (uses Gemini embeddings if a key is set)
        python scripts/evaluate_retrieval.py --offline  (TF-IDF dense backend)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.config import get_settings  # noqa: E402
from placement_assistant.pipeline import PlacementAssistant  # noqa: E402

PROBES: list[tuple[str, list[str]]] = [
    ("how does a hashmap cope when two keys land in the same slot", ["DSA-002", "JAVA-002"]),
    ("why can't I run dijkstra on a graph with negative edge weights", ["DSA-009"]),
    ("memoization versus tabulation for overlapping subproblems", ["DSA-010"]),
    ("what makes a table satisfy third normal form", ["DB-001"]),
    ("my select query on a huge table is slow, how do I speed it up", ["DB-003"]),
    ("two threads each waiting forever for the other's lock", ["OS-002"]),
    ("connection-oriented versus connectionless transport protocol", ["CN-001"]),
    ("why doesn't my multithreaded python program use all CPU cores", ["PY-002"]),
    ("inner function remembers variables after the outer function returned", ["JS-001"]),
    ("why do promise callbacks run before timeouts", ["JS-002"]),
    ("stateless token login compared with server-side sessions", ["API-002"]),
    ("model is great on training data but poor on new data", ["ML-002", "ML-001"]),
    ("which metric to use when the positive class is rare", ["ML-003", "ML-007"]),
    ("how does attention work in transformer models", ["DL-003"]),
    ("ground LLM answers in documents to reduce hallucination", ["GENAI-001"]),
    ("package an app with its dependencies, lighter than a virtual machine", ["DEVOPS-001"]),
    ("keep a linear commit history instead of merge commits", ["DEVOPS-004"]),
    ("running total and month over month growth in SQL", ["DA-003"]),
    ("is the difference between two groups statistically significant", ["STAT-001", "STAT-002"]),
    ("describe a time you disagreed with someone on your team", ["BEH-001"]),
]


def evaluate(app: PlacementAssistant) -> dict:
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        hits1 = hits3 = 0
        rr = 0.0
        per_query = []
        for query, expected in PROBES:
            ids = [it.record.id for it in app.retriever.search(query, k=10, mode=mode)]
            rank = next((i + 1 for i, rid in enumerate(ids) if rid in expected), None)
            hits1 += rank == 1
            hits3 += rank is not None and rank <= 3
            rr += 1.0 / rank if rank else 0.0
            per_query.append({"query": query, "expected": expected, "rank": rank, "top3": ids[:3]})
        n = len(PROBES)
        results[mode] = {"hit@1": round(hits1 / n, 3), "hit@3": round(hits3 / n, 3), "mrr@10": round(rr / n, 3), "queries": per_query}
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    settings = get_settings()
    if args.offline:
        settings = settings.with_overrides(gemini_api_key="")
    app = PlacementAssistant(settings)
    res = evaluate(app)
    backend = app.retriever.embedding_backend
    print(f"Dense backend: {backend}  ({len(PROBES)} probe queries)")
    print(f"{'mode':8s} {'hit@1':>6s} {'hit@3':>6s} {'MRR@10':>7s}")
    for mode, r in res.items():
        print(f"{mode:8s} {r['hit@1']:>6.2f} {r['hit@3']:>6.2f} {r['mrr@10']:>7.3f}")
    out = settings.outputs_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"retrieval_{backend}_{datetime.now():%m%d-%H%M}.json"  # short name: Windows path limit
    path.write_text(json.dumps({"dense_backend": backend, "n_queries": len(PROBES), "results": res}, indent=2), encoding="utf-8")
    print(f"Saved {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
