"""GeminiClient resilience (no network): model fallback, overload fallback, rate-limit waits."""

import pytest

errors = pytest.importorskip("google.genai.errors")

from placement_assistant.llm.base import LLMError  # noqa: E402
from placement_assistant.llm.gemini import GeminiClient  # noqa: E402


class _Resp:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, script):
        self.script = script  # {model_name: [exception or text, ...]}
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, config))
        out = self.script[model].pop(0)
        if isinstance(out, Exception):
            raise out
        return _Resp(out)


def _err(cls, code, message, status="ERROR"):
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


def _client(script, **kw):
    c = GeminiClient(api_key="test-key", model="gemini-3.5-flash", **kw)
    fake = _FakeModels(script)
    c._client = type("C", (), {"models": fake})()
    return c, fake


def test_retired_model_falls_back(monkeypatch):
    c, fake = _client({
        "gemini-3.5-flash": [_err(errors.ClientError, 404, "This model is no longer available to new users.", "NOT_FOUND")],
        "gemini-3.1-flash-lite": ["ready"],
    })
    out = c.generate("hi")
    assert out.text == "ready" and c.model == "gemini-3.1-flash-lite" and out.model == "gemini-3.1-flash-lite"


def test_timeout_switches_to_backup_once(monkeypatch):
    c, fake = _client({
        "gemini-3.5-flash": [_err(errors.ServerError, 504, "Deadline expired before operation could complete.")],
        "gemini-3.1-flash-lite": ["ok"],
    })
    assert c.generate("hi").text == "ok"
    c2, _ = _client({
        "gemini-3.5-flash": [_err(errors.ServerError, 504, "Deadline expired")],
        "gemini-3.1-flash-lite": [_err(errors.ServerError, 504, "Deadline expired")],
    })
    with pytest.raises(LLMError):
        c2.generate("hi")


def test_rate_limit_waits_then_succeeds(monkeypatch):
    slept = []
    monkeypatch.setattr("placement_assistant.llm.gemini.time.sleep", lambda s: slept.append(s))
    c, fake = _client({"gemini-3.5-flash": [_err(errors.ClientError, 429, "Quota exceeded. Please retry in 7.5s.", "RESOURCE_EXHAUSTED"), "fine"]})
    assert c.generate("hi").text == "fine"
    assert slept and 8 <= slept[0] <= 9


def test_daily_quota_switches_model(monkeypatch):
    monkeypatch.setattr("placement_assistant.llm.gemini.time.sleep", lambda s: None)
    c, fake = _client({
        "gemini-3.5-flash": [_err(errors.ClientError, 429, "Quota exceeded for metric: generate_content_free_tier_requests, limit: 20", "RESOURCE_EXHAUSTED")],
        "gemini-3.1-flash-lite": ["ok"],
    })
    assert c.generate("hi").text == "ok" and c.model == "gemini-3.1-flash-lite"


def test_unsupported_thinking_is_dropped(monkeypatch):
    c, fake = _client({"gemini-3.5-flash": [_err(errors.ClientError, 400, "thinking_level is not supported for this model"), "done"]})
    assert c.generate("hi").text == "done"
    assert fake.calls[0][1].thinking_config is not None and fake.calls[1][1].thinking_config is None
