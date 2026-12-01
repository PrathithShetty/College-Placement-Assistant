"""Gemini implementation of :class:`LLMClient` (google-genai SDK).

Robustness for student API keys:
* if the configured model has been retired for the key (HTTP 404), the client switches to
  the first working model from ``FALLBACK_MODELS`` and remembers it;
* Gemini 3 models take ``thinking_level`` ("low" keeps answers fast); older models use
  ``thinking_budget``; if a model rejects the thinking setting it is dropped automatically;
* timeouts are not retried (a slow model would otherwise block the UI for minutes).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Sequence

from .base import LLMError, LLMResult

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503}
FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-2.5-flash")


class _ModelUnavailable(LLMError):
    pass


class _ThinkingUnsupported(LLMError):
    pass


class GeminiClient:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash",
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int | None = 768,
        timeout_s: int = 45,
        thinking_budget: int | None = None,
        thinking_level: str | None = "minimal",
        max_attempts: int = 2,
        fallback_models: Sequence[str] = FALLBACK_MODELS,
        rate_limit_wait_s: float = 65.0,
    ) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model = model
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.thinking_budget = thinking_budget
        self.thinking_level = (thinking_level or "").strip().lower() or None
        if self.thinking_level == "none":
            self.thinking_level = None
        self.max_attempts = max(1, max_attempts)
        self.rate_limit_wait_s = rate_limit_wait_s
        self.fallback_models = [m for m in fallback_models if m != model]
        self._send_thinking = True

    # ------------------------------------------------------------------ helpers
    def _call_with_retry(self, fn):
        from google.genai import errors

        delay = 1.5
        rate_waited = 0.0
        attempt = 0
        while attempt < self.max_attempts:
            attempt += 1
            try:
                return fn()
            except errors.APIError as exc:  # ClientError / ServerError
                status = getattr(exc, "code", None)
                message = str(getattr(exc, "message", "") or exc)
                if status == 404 and ("no longer available" in message or "not found" in message.lower()):
                    raise _ModelUnavailable(f"Gemini model unavailable ({status}): {message}") from exc
                if status == 400 and "thinking" in message.lower():
                    raise _ThinkingUnsupported(message) from exc
                if status == 429:
                    m = re.search(r"retry in ([\d.]+)s|'retryDelay': '([\d.]+)s'", str(exc))
                    if m is None:
                        # No cooldown suggested = the model's daily free-tier quota is used up.
                        raise _ModelUnavailable(f"Gemini daily quota exhausted for this model ({status}): {message}") from exc
                if status == 429 and rate_waited < self.rate_limit_wait_s:
                    # Free-tier per-minute quota: wait the cooldown the API suggests, then retry.
                    suggested = float(next(g for g in m.groups() if g))
                    pause = min(self.rate_limit_wait_s - rate_waited, suggested + 1.0)
                    log.warning("Gemini rate limit reached; waiting %.0f s", pause)
                    time.sleep(pause)
                    rate_waited += pause
                    attempt -= 1  # a rate-limit wait does not use up an attempt
                    continue
                if status in _RETRYABLE_STATUS and attempt < self.max_attempts:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError(f"Gemini API error ({status}): {message}") from exc
            except Exception as exc:  # network errors, client-side timeouts
                if attempt < self.max_attempts and "timed out" not in str(exc).lower():
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError(f"Gemini request failed: {exc}") from exc
        raise LLMError("Gemini request failed after retries.")  # pragma: no cover

    def _thinking_config(self):
        if not self._send_thinking:
            return None
        if self.thinking_level and self.model.startswith(("gemini-3", "gemini-4")):
            return self._types.ThinkingConfig(thinking_level=self.thinking_level)
        if self.thinking_budget is not None:
            return self._types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return None

    # --------------------------------------------------------------- interface
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult:
        types = self._types
        tried: set[str] = set()
        overload_switches = 0
        start = time.perf_counter()
        while True:
            cfg: dict = {}
            if system:
                cfg["system_instruction"] = system
            if temperature is not None:
                cfg["temperature"] = temperature
            if max_output_tokens:
                cfg["max_output_tokens"] = max_output_tokens
            if json_mode:
                cfg["response_mime_type"] = "application/json"
            thinking = self._thinking_config()
            if thinking is not None:
                cfg["thinking_config"] = thinking
            config = types.GenerateContentConfig(**cfg)
            model = self.model
            try:
                response = self._call_with_retry(
                    lambda: self._client.models.generate_content(model=model, contents=prompt, config=config)
                )
                break
            except _ThinkingUnsupported:
                if not self._send_thinking:
                    raise
                self._send_thinking = False  # model rejects the thinking setting: drop it and retry
            except _ModelUnavailable:
                tried.add(model)
                nxt = next((m for m in self.fallback_models if m not in tried), None)
                if nxt is None:
                    raise
                log.warning("Gemini model %s unavailable; switching to %s", model, nxt)
                self.model = nxt
                self._send_thinking = True
            except LLMError as exc:
                # Server-side timeout (504) or overload (503): switch once to a backup model.
                msg = str(exc)
                if overload_switches >= 1 or not any(s in msg for s in ("(504)", "(503)", "timed out", "Deadline")):
                    raise
                tried.add(model)
                nxt = next((m for m in self.fallback_models if m not in tried), None)
                if nxt is None:
                    raise
                overload_switches += 1
                log.warning("Gemini model %s timed out or is overloaded; switching to %s", model, nxt)
                self.model = nxt
                self._send_thinking = True
        latency = (time.perf_counter() - start) * 1000.0
        try:
            text = response.text or ""
        except Exception:  # blocked / no candidates
            text = ""
        if not text.strip():
            reason = ""
            try:
                reason = str(response.candidates[0].finish_reason)
            except Exception:
                pass
            raise LLMError(f"Gemini returned an empty response {reason}".strip())
        return LLMResult(text=text, latency_ms=latency, model=self.model)

    def embed(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """Embed texts in batches of 50. On the free tier every text counts as one request
        (100 per minute); rate-limit waits are handled in ``_call_with_retry``."""
        types = self._types
        vectors: list[list[float]] = []
        batch = 50
        for i in range(0, len(texts), batch):
            chunk = list(texts[i : i + batch])
            cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.embedding_dim or None)
            resp = self._call_with_retry(
                lambda: self._client.models.embed_content(model=self.embedding_model, contents=chunk, config=cfg)
            )
            vectors.extend(list(e.values) for e in resp.embeddings)
        return vectors

    def ping(self) -> LLMResult:
        return self.generate("Reply with the single word: ready", temperature=0.0, max_output_tokens=200)


GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
KEY_HELP_URL = "https://aistudio.google.com/apikey"


def check_gemini_key(api_key: str, model: str = FALLBACK_MODELS[0], timeout_s: float = 6.0) -> tuple[str, str]:
    """Validate a key with one metadata call (models.get - uses no tokens or quota).

    Returns ``(status, detail)`` where status is ``"valid"``, ``"invalid"`` (Google refused the
    key: wrong value, deleted, expired, leaked or API disabled) or ``"unknown"`` (no answer:
    network problem, timeout or outage - the key may well be fine).
    """
    if not api_key:
        return "invalid", "no key set"
    from google import genai
    from google.genai import errors, types

    try:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        client.models.get(model=model)
        return "valid", "key accepted"
    except errors.APIError as exc:
        code = getattr(exc, "code", None)
        message = str(getattr(exc, "message", "") or exc)
        low = f"{message} {exc}".lower()
        if code in (401, 403) or "api_key_invalid" in low or "api key not valid" in low or "api key expired" in low:
            return "invalid", message.replace(api_key, "<key>")
        if code == 404:
            return "valid", f"key accepted (model {model} not found; the app tries fallback models)"
        if code == 429:
            return "valid", "key accepted (free-tier quota is used up for now)"
        return "unknown", f"({code}) {message}".replace(api_key, "<key>")
    except Exception as exc:  # network errors, timeouts
        return "unknown", str(exc).replace(api_key, "<key>")
