"""Provider-agnostic LLM interface.

Every feature module accepts ``llm: LLMClient | None``. ``None`` means offline mode, in
which the module uses its deterministic rule-based path. Tests pass a fake client.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


class LLMError(RuntimeError):
    """Raised when the provider call fails (network, quota, safety block, empty reply)."""


def friendly_error(errors: list[str] | str | None) -> str:
    """Short, student-readable reason for a failed LLM step (raw API errors stay in logs)."""
    msg = (errors[-1] if errors else "") if isinstance(errors, list) else str(errors or "")
    low = msg.lower()
    if "(429)" in msg or "quota" in low:
        return "Gemini free-tier quota reached"
    if any(s in low for s in ("(504)", "(503)", "timed out", "deadline", "high demand", "overloaded")):
        return "Gemini timed out or is overloaded"
    if "(404)" in msg or "no longer available" in low:
        return "the Gemini model is not available for this API key"
    if "(401)" in msg or "(403)" in msg or "api key" in low:
        return "the Gemini API key was rejected"
    return "the model's reply could not be validated"


@dataclass
class LLMResult:
    text: str
    latency_ms: float
    model: str


@runtime_checkable
class LLMClient(Protocol):
    name: str
    model: str

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult: ...


@runtime_checkable
class SupportsEmbeddings(Protocol):
    embedding_model: str

    def embed(self, texts: Sequence[str], *, task_type: str) -> list[list[float]]: ...
