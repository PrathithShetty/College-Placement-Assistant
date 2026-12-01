"""Shared fixtures: offline settings, a scriptable fake LLM, the sample resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.config import Settings  # noqa: E402
from placement_assistant.llm.base import LLMError, LLMResult  # noqa: E402
from placement_assistant.pipeline import PlacementAssistant  # noqa: E402
from scripts.make_sample_resume import SAMPLE_RESUME_TEXT, build_pdf  # noqa: E402


class FakeLLM:
    """Deterministic stand-in for Gemini. Give it a list of replies or a handler function."""

    name = "fake"
    model = "fake-model"

    def __init__(self, responses: list | None = None, handler: Callable | None = None) -> None:
        self.responses = list(responses or [])
        self.handler = handler
        self.calls: list[dict] = []

    def generate(self, prompt, *, system=None, json_mode=False, temperature=None, max_output_tokens=None):
        self.calls.append({"prompt": prompt, "system": system, "json_mode": json_mode})
        if self.handler is not None:
            out = self.handler(prompt, system, json_mode)
        elif self.responses:
            out = self.responses.pop(0)
        else:
            raise LLMError("FakeLLM has no more responses")
        if isinstance(out, Exception):
            raise out
        if not isinstance(out, str):
            out = json.dumps(out)
        return LLMResult(text=out, latency_ms=1.0, model=self.model)


@pytest.fixture
def fake_llm_cls():
    return FakeLLM


@pytest.fixture(scope="session")
def offline_settings(tmp_path_factory) -> Settings:
    tmp = tmp_path_factory.mktemp("pa")
    return Settings(gemini_api_key="", outputs_dir=tmp / "outputs", cache_dir=tmp / ".cache", embedding_backend="tfidf")


@pytest.fixture(scope="session")
def offline_app(offline_settings) -> PlacementAssistant:
    return PlacementAssistant(offline_settings, llm=None)


@pytest.fixture(scope="session")
def sample_pdf_bytes(tmp_path_factory) -> bytes:
    path = build_pdf(tmp_path_factory.mktemp("resume") / "resume.pdf")
    return path.read_bytes()


@pytest.fixture(scope="session")
def sample_text() -> str:
    return SAMPLE_RESUME_TEXT


@pytest.fixture(scope="session")
def sample_profile(offline_app, sample_text):
    return offline_app.build_profile(sample_text)
