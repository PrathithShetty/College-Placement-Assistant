"""Build the configured LLM client, or ``None`` for offline mode."""

from __future__ import annotations

import logging

from ..config import Settings
from .base import LLMClient, LLMError

log = logging.getLogger(__name__)


def make_llm(settings: Settings) -> LLMClient | None:
    if not settings.llm_enabled:
        return None
    try:
        from .gemini import GeminiClient

        return GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            embedding_model=settings.gemini_embedding_model,
            embedding_dim=settings.embedding_dim,
            timeout_s=settings.request_timeout_s,
            thinking_budget=settings.thinking_budget,
            thinking_level=settings.thinking_level,
        )
    except (ImportError, LLMError) as exc:
        log.warning("Gemini unavailable, running offline: %s", exc)
        return None
