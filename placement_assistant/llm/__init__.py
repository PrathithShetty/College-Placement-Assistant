"""LLM access layer: a tiny provider-agnostic interface plus the Gemini implementation."""

from .base import LLMClient, LLMError, LLMResult
from .factory import make_llm
from .json_utils import JSONExtractionError, ValidatedResult, extract_json, generate_validated

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMResult",
    "make_llm",
    "JSONExtractionError",
    "ValidatedResult",
    "extract_json",
    "generate_validated",
]
