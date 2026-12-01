"""Exact inner-product vector index: FAISS when installed, NumPy otherwise.

With normalised vectors, inner product == cosine similarity. The knowledge base is small,
so an exact (flat) index is both the simplest and the most accurate choice.
"""

from __future__ import annotations

import numpy as np

try:  # optional dependency
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:  # pragma: no cover - depends on environment
    faiss = None
    HAS_FAISS = False


class VectorStore:
    def __init__(self, vectors: np.ndarray, use_faiss: bool = True) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.dim = self.vectors.shape[1] if self.vectors.ndim == 2 else 0
        self.backend = "numpy"
        self._index = None
        if use_faiss and HAS_FAISS and len(self.vectors):
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(self.vectors)
            self.backend = "faiss"

    def __len__(self) -> int:
        return len(self.vectors)

    def similarities(self, query: np.ndarray) -> np.ndarray:
        """Cosine similarity of the query with every stored vector (index order)."""
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        if self._index is not None:
            scores, idx = self._index.search(q, len(self.vectors))
            out = np.empty(len(self.vectors), dtype=np.float32)
            out[idx[0]] = scores[0]
            return out
        return (self.vectors @ q[0]).astype(np.float32)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.similarities(query)
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]
