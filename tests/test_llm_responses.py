import json

import httpx
import pytest

from applypilot.llm import LLMClient, _detect_provider


def test_openai_is_preferred_over_gemini(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    base_url, model, api_key = _detect_provider()

    assert base_url == "https://api.openai.com/v1"
    assert model == "gpt-6.3-astra"
    assert api_key == "openai-test"


def test_local_endpoint_has_explicit_priority(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("LLM_URL", "http://localhost:8080/v1/")
    monkeypatch.setenv("LLM_MODEL", "local-test")

    assert _detect_provider() == ("http://localhost:8080/v1", "local-test", "")


def test_responses_api_aggregates_text_and_ignores_reasoning(monkeypatch):
    client = LLMClient("https://api.openai.com/v1", "test-model", "test-key")

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "content": [
                        {"type": "output_text", "text": "First"},
                        {"type": "refusal", "refusal": "not text"},
                        {"type": "output_text", "text": "Second"},
                    ]},
                ],
            }

    def fake_post(url, **kwargs):
        assert url == "https://api.openai.com/v1/responses"
        assert kwargs["json"]["model"] == "test-model"
        assert kwargs["json"]["store"] is False
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"
        return FakeResponse()

    monkeypatch.setattr(client._client, "post", fake_post)
    assert client.chat([
        {"role": "system", "content": "System rules"},
        {"role": "user", "content": "Hello"},
    ]) == "First\nSecond"
    client.close()


def test_responses_api_errors_when_no_text_is_returned(monkeypatch):
    client = LLMClient("https://api.openai.com/v1", "test-model", "test-key")

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"status": "incomplete", "output": [{"type": "reasoning"}]}

    monkeypatch.setattr(client._client, "post", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="no text output"):
        client.chat([{"role": "user", "content": "Hello"}])
    client.close()
