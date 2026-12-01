"""Small, dependency-free text utilities shared by BM25 retrieval and heuristic scoring."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its itself
    just me more most my myself no nor not now of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves also e g eg ie etc may
    might must shall us use using used one two get got make made like well
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\+\+|#|\.js)?")


def stem(token: str) -> str:
    """Very light suffix stripping (enough to match joins/join, indexes/index, caching/cache)."""
    t = token
    if len(t) <= 3 or not t.isalpha():
        return t
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("sses"):
        t = t[:-2]
    elif t.endswith(("ches", "shes", "xes", "zes")) or (t.endswith("ses") and len(t) > 5):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    return t


def tokenize(text: str, *, keep_stopwords: bool = False, stemmed: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall((text or "").lower())
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks] if stemmed else toks


def content_terms(text: str) -> set[str]:
    """Unique stemmed content words (length > 2, or short technical tokens like 'os', 'c++')."""
    return {t for t in tokenize(text) if len(t) > 2 or any(c in t for c in "+#.")}


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w[\w'+#.-]*\b", text or ""))
