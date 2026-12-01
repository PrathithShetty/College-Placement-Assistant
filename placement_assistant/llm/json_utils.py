"""Robust JSON extraction + schema validation with a repair loop.

Implements the "validate JSON" guardrail: model output is parsed, validated against a
pydantic model, and on failure the model is re-prompted once with the exact error.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .base import LLMClient, LLMError

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


class JSONExtractionError(ValueError):
    pass


def _balanced_slice(text: str) -> str | None:
    """Return the first balanced {...} or [...] block, respecting string literals."""
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start is None:
        return None
    stack: list[str] = []
    in_str = False
    escape = False
    pairs = {"{": "}", "[": "]"}
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
            if not stack:
                return text[start : i + 1]
    return None


def _repair(candidate: str) -> str:
    s = candidate
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    return s


def is_strict_json(text: str) -> bool:
    try:
        json.loads(text.strip())
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def extract_json(text: str) -> Any:
    """Parse JSON from raw model text (handles code fences, prose around JSON, small slips)."""
    if text is None:
        raise JSONExtractionError("No text to parse.")
    raw = text.strip()
    candidates: list[str] = [raw]
    candidates += [m.strip() for m in _FENCE_RE.findall(raw)]
    sliced = _balanced_slice(raw)
    if sliced:
        candidates.append(sliced)
    for cand in candidates:
        for attempt in (cand, _repair(cand)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue
    raise JSONExtractionError("Model output did not contain valid JSON.")


@dataclass
class ValidatedResult(Generic[T]):
    value: T | None
    raw_outputs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    attempts: int = 0
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.value is not None


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors()[:6]:
            loc = ".".join(str(x) for x in err.get("loc", ()))
            parts.append(f"{loc or '<root>'}: {err.get('msg')}")
        return "; ".join(parts)
    return str(exc)[:300]


def generate_validated(
    llm: LLMClient,
    *,
    prompt: str,
    model_cls: type[T],
    system: str | None = None,
    temperature: float | None = 0.2,
    retries: int = 1,
    max_output_tokens: int | None = None,
    wrap_key: str | None = None,
) -> ValidatedResult[T]:
    """Call the LLM in JSON mode and validate into ``model_cls``.

    ``wrap_key``: if the model returns a bare list, wrap it as ``{wrap_key: [...]}``.
    Never raises for model mistakes; inspect ``result.ok`` / ``result.errors``.
    """
    result: ValidatedResult[T] = ValidatedResult(value=None)
    current_prompt = prompt
    started = time.perf_counter()
    for attempt in range(retries + 1):
        result.attempts = attempt + 1
        try:
            out = llm.generate(
                current_prompt,
                system=system,
                json_mode=True,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except LLMError as exc:
            result.errors.append(f"attempt {attempt + 1}: {exc}")
            break  # provider failure: do not hammer the API, let the caller fall back
        result.raw_outputs.append(out.text)
        try:
            data = extract_json(out.text)
            if wrap_key and isinstance(data, list):
                data = {wrap_key: data}
            result.value = model_cls.model_validate(data)
            break
        except (JSONExtractionError, ValidationError) as exc:
            msg = _short_error(exc)
            result.errors.append(f"attempt {attempt + 1}: {msg}")
            current_prompt = (
                f"{prompt}\n\nYOUR PREVIOUS REPLY WAS REJECTED by the validator with this error:\n"
                f"{msg}\nReturn ONLY a corrected JSON object that follows the required keys and types. "
                "No markdown, no commentary."
            )
    result.latency_ms = (time.perf_counter() - started) * 1000.0
    return result
