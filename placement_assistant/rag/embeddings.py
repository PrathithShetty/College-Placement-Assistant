"""Dense embedding backends for semantic retrieval.

* ``gemini`` - Gemini embedding API (task-typed document/query embeddings). Needs a key.
* ``sbert``  - local Sentence-BERT model (P8) if ``sentence-transformers`` is installed.
* ``tfidf``  - character n-gram TF-IDF vectors (scikit-learn). Always available offline;
  complements word-level BM25 with fuzzy matching ("postgres" ~ "PostgreSQL").

Document vectors for API/model backends are cached on disk, keyed by KB fingerprint.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import Settings
from ..llm.base import LLMError

log = logging.getLogger(__name__)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = np.linalg.norm(x)
        return x / n if n > 0 else x
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class Embedder(Protocol):
    name: str

    def embed_documents(self, docs: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True, min_df=1)
        self._fitted = False

    def embed_documents(self, docs: list[str]) -> np.ndarray:
        m = self._vec.fit_transform(docs)
        self._fitted = True
        return _l2(m.toarray())

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must embed documents before queries.")
        return _l2(self._vec.transform([query]).toarray()[0])


class _CachedEmbedder:
    """Adds an on-disk cache for document embeddings."""

    name = "cached"
    model_id = ""

    def __init__(self, cache_dir: Path | None, fingerprint: str = "") -> None:
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint

    def _cache_path(self) -> Path | None:
        if not self.cache_dir or not self.fingerprint:
            return None
        # Short name (hash of model id + KB fingerprint) to stay under the Windows path limit.
        import hashlib

        model_hash = hashlib.sha1(self.model_id.encode("utf-8")).hexdigest()[:8]
        return self.cache_dir / f"{self.name}_{model_hash}_{self.fingerprint[:10]}.npy"

    def _embed_docs_uncached(self, docs: list[str]) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def embed_documents(self, docs: list[str]) -> np.ndarray:
        path = self._cache_path()
        if path and path.exists():
            arr = np.load(path)
            if arr.shape[0] == len(docs):
                return arr
        arr = _l2(self._embed_docs_uncached(docs))
        if path:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, arr)
            except OSError as exc:  # caching is an optimisation; never fail retrieval over it
                log.warning("Could not cache embeddings at %s: %s", path, exc)
        return arr


class GeminiEmbedder(_CachedEmbedder):
    name = "gemini"

    def __init__(self, client, cache_dir: Path | None = None, fingerprint: str = "") -> None:
        super().__init__(cache_dir, fingerprint)
        self.client = client
        self.model_id = f"{client.embedding_model}-{getattr(client, 'embedding_dim', '')}"

    def _embed_docs_uncached(self, docs: list[str]) -> np.ndarray:
        return np.array(self.client.embed(docs, task_type="RETRIEVAL_DOCUMENT"), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return _l2(np.array(self.client.embed([query], task_type="RETRIEVAL_QUERY")[0], dtype=np.float32))


class SbertEmbedder(_CachedEmbedder):
    name = "sbert"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: Path | None = None, fingerprint: str = "") -> None:
        super().__init__(cache_dir, fingerprint)
        from sentence_transformers import SentenceTransformer

        self.model_id = model_name
        self._model = SentenceTransformer(model_name)

    def _embed_docs_uncached(self, docs: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(docs, normalize_embeddings=True), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return _l2(np.asarray(self._model.encode([query], normalize_embeddings=True)[0], dtype=np.float32))


def make_embedder(settings: Settings, llm=None, fingerprint: str = "") -> Embedder:
    """Pick the embedding backend (``auto``: Gemini if a key is set, else TF-IDF)."""
    backend = (settings.embedding_backend or "auto").lower()
    cache = settings.cache_dir / "embeddings"
    if backend in ("auto", "gemini") and llm is not None and hasattr(llm, "embed"):
        return GeminiEmbedder(llm, cache_dir=cache, fingerprint=fingerprint)
    if backend == "sbert" and importlib.util.find_spec("sentence_transformers") is not None:
        try:
            return SbertEmbedder(cache_dir=cache, fingerprint=fingerprint)
        except Exception as exc:  # model download failure etc.
            log.warning("Sentence-BERT unavailable (%s); using TF-IDF.", exc)
    return TfidfEmbedder()


def safe_embed_documents(embedder: Embedder, docs: list[str]) -> tuple[Embedder, np.ndarray, str]:
    """Embed documents; if a remote backend fails, fall back to TF-IDF. Returns a warning."""
    try:
        return embedder, embedder.embed_documents(docs), ""
    except (LLMError, Exception) as exc:  # noqa: BLE001 - any backend failure -> offline fallback
        if isinstance(embedder, TfidfEmbedder):
            raise
        fallback = TfidfEmbedder()
        return fallback, fallback.embed_documents(docs), f"{embedder.name} embeddings failed ({exc}); using TF-IDF vectors."
