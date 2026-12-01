"""Okapi BM25 (Robertson & Zaragoza, P10) - the keyword-retrieval baseline."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..text import tokenize


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in documents]
        self.doc_len = np.array([len(d) for d in self.docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if len(self.docs) else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        # BM25+ style non-negative idf
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.docs), dtype=np.float64)
        if not q_terms or not self.docs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term, qtf in Counter(q_terms).items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([c.get(term, 0) for c in self.tf], dtype=np.float64)
            out += idf * (tf * (self.k1 + 1)) / (tf + norm) * (1 + 0.2 * (qtf - 1))
        return out
