"""Application settings, read from environment variables (and an optional .env file).

API keys are never hard-coded: set ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) in the
environment or in a local ``.env`` file (see ``.env.example``). Without a key the app
runs in *offline mode*: every module falls back to its deterministic rule-based path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def _env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if value is not None and value.strip() else default


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All tunable knobs in one immutable object. Use ``with_overrides`` to tweak."""

    # --- LLM (Gemini) -------------------------------------------------------------
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    thinking_level: str = "minimal"  # Gemini 3 models: minimal | low | medium | high | none (minimal = fastest)
    thinking_budget: int | None = None  # Gemini 2.5 models: None = model default; 0 disables thinking
    request_timeout_s: int = 45
    max_json_retries: int = 1  # extra "repair" attempts when the model returns invalid JSON

    # --- Retrieval ----------------------------------------------------------------
    embedding_backend: str = "auto"  # auto | gemini | sbert | tfidf
    retrieval_mode: str = "hybrid"  # bm25 | dense | hybrid
    top_k: int = 10

    # --- Interview ----------------------------------------------------------------
    num_questions: int = 6

    # --- Privacy ------------------------------------------------------------------
    redact_pii: bool = True  # strip name/email/phone/URLs before text is sent to the LLM

    # --- Paths --------------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    cache_dir: Path = PROJECT_ROOT / ".cache"

    @property
    def kb_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def roles_path(self) -> Path:
        return self.data_dir / "roles.json"

    @property
    def test_set_path(self) -> Path:
        return self.data_dir / "test_sets" / "answer_eval_set.json"

    @property
    def sample_resume_path(self) -> Path:
        return self.data_dir / "samples" / "sample_resume.pdf"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key)

    def with_overrides(self, **changes) -> "Settings":
        return replace(self, **changes)

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            gemini_api_key="" if _env_bool("PA_OFFLINE", False) else (_env_str("GEMINI_API_KEY") or _env_str("GOOGLE_API_KEY")),
            gemini_model=_env_str("GEMINI_MODEL", defaults.gemini_model),
            gemini_embedding_model=_env_str("GEMINI_EMBEDDING_MODEL", defaults.gemini_embedding_model),
            embedding_dim=_env_int("EMBEDDING_DIM", defaults.embedding_dim) or defaults.embedding_dim,
            thinking_level=_env_str("GEMINI_THINKING_LEVEL", defaults.thinking_level).lower(),
            thinking_budget=_env_int("GEMINI_THINKING_BUDGET", None),
            request_timeout_s=_env_int("LLM_TIMEOUT_S", defaults.request_timeout_s) or defaults.request_timeout_s,
            max_json_retries=_env_int("MAX_JSON_RETRIES", defaults.max_json_retries) or 0,
            embedding_backend=_env_str("EMBEDDING_BACKEND", defaults.embedding_backend).lower(),
            retrieval_mode=_env_str("RETRIEVAL_MODE", defaults.retrieval_mode).lower(),
            top_k=_env_int("TOP_K", defaults.top_k) or defaults.top_k,
            num_questions=_env_int("NUM_QUESTIONS", defaults.num_questions) or defaults.num_questions,
            redact_pii=_env_bool("REDACT_PII", defaults.redact_pii),
        )


def get_settings() -> Settings:
    """Read settings fresh from the environment (cheap; no caching on purpose)."""
    return Settings.from_env()
