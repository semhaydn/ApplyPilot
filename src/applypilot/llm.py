"""Unified LLM client for ApplyPilot.

Provider priority: explicit local endpoint, OpenAI, then Gemini.
OpenAI requests use the Responses API; Gemini and local OpenAI-compatible
servers retain their existing Chat Completions/native compatibility paths.
"""

import logging
import os
import time

import httpx

log = logging.getLogger(__name__)


def _detect_provider() -> tuple[str, str, str]:
    """Return (base_url, model, api_key), reading environment at call time."""
    local_url = os.environ.get("LLM_URL", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    model_override = os.environ.get("LLM_MODEL", "")

    if local_url:
        return local_url.rstrip("/"), model_override or "local-model", os.environ.get("LLM_API_KEY", "")
    if openai_key:
        return "https://api.openai.com/v1", model_override or "gpt-6.3-astra", openai_key
    if gemini_key:
        return (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            model_override or "gemini-2.0-flash",
            gemini_key,
        )

    raise RuntimeError(
        "No LLM provider configured. Set OPENAI_API_KEY (recommended), "
        "GEMINI_API_KEY, or LLM_URL in your environment."
    )


_MAX_RETRIES = 5
_TIMEOUT = 120
_RATE_LIMIT_BASE_WAIT = 10

_OPENAI_BASE = "https://api.openai.com/v1"
_GEMINI_COMPAT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
_GEMINI_NATIVE_BASE = "https://generativelanguage.googleapis.com/v1beta"


class LLMClient:
    """LLM client with native OpenAI Responses API and Gemini compatibility."""

    def __init__(self, base_url: str, model: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self._client = httpx.Client(timeout=_TIMEOUT)
        self._use_native_gemini = False
        self._is_gemini = self.base_url.startswith(_GEMINI_COMPAT_BASE)
        self._is_openai = self.base_url == _OPENAI_BASE

    def _chat_openai_responses(self, messages: list[dict], max_tokens: int) -> str:
        """Call OpenAI's Responses API and aggregate all output text blocks."""
        instructions = "\n\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") in ("system", "developer")
        )
        input_messages = [
            {"role": message["role"], "content": message.get("content", "")}
            for message in messages
            if message.get("role") in ("user", "assistant")
        ]
        payload: dict = {
            "model": self.model,
            "input": input_messages,
            "max_output_tokens": max_tokens,
            "store": False,
        }
        if instructions:
            payload["instructions"] = instructions

        response = self._client.post(
            f"{self.base_url}/responses",
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        response.raise_for_status()
        data = response.json()

        # Do not assume output[0] is the message: Responses may include
        # reasoning and other item types before or between text messages.
        text_parts = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text" and content.get("text"):
                    text_parts.append(content["text"])

        result = "\n".join(text_parts).strip()
        if not result:
            raise RuntimeError(
                f"OpenAI Responses API returned no text output (status={data.get('status', 'unknown')})."
            )
        return result

    def _chat_native_gemini(
        self, messages: list[dict], temperature: float, max_tokens: int
    ) -> str:
        contents: list[dict] = []
        system_parts: list[dict] = []
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if role in ("system", "developer"):
                system_parts.append({"text": content})
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})

        payload: dict = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        response = self._client.post(
            f"{_GEMINI_NATIVE_BASE}/models/{self.model}:generateContent",
            json=payload,
            headers={"Content-Type": "application/json"},
            params={"key": self.api_key},
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _chat_compat(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = self._client.post(
            f"{self.base_url}/chat/completions", json=payload, headers=headers
        )
        if response.status_code == 403 and self._is_gemini:
            raise _GeminiCompatForbidden(response)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def chat(
        self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 4096
    ) -> str:
        """Send a chat request and return assistant text."""
        # Preserve the existing Qwen3 optimization for compatible local models.
        if "qwen" in self.model.lower() and messages:
            first = messages[0]
            if first.get("role") == "user" and not first["content"].startswith("/no_think"):
                messages = [
                    {"role": first["role"], "content": f"/no_think\n{first['content']}"}
                ] + messages[1:]

        for attempt in range(_MAX_RETRIES):
            try:
                if self._is_openai:
                    return self._chat_openai_responses(messages, max_tokens)
                if self._use_native_gemini:
                    return self._chat_native_gemini(messages, temperature, max_tokens)
                return self._chat_compat(messages, temperature, max_tokens)

            except _GeminiCompatForbidden:
                log.warning(
                    "Gemini compatibility endpoint returned 403 for model '%s'; "
                    "switching to native generateContent.", self.model
                )
                self._use_native_gemini = True
                return self._chat_native_gemini(messages, temperature, max_tokens)

            except httpx.HTTPStatusError as exc:
                response = exc.response
                if response.status_code in (429, 503) and attempt < _MAX_RETRIES - 1:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        wait = float(retry_after) if retry_after else min(
                            _RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60
                        )
                    except (ValueError, TypeError):
                        wait = min(_RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60)
                    log.warning(
                        "LLM rate limited (HTTP %s). Retrying in %ds (%d/%d).",
                        response.status_code, wait, attempt + 1, _MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                raise

            except httpx.TimeoutException:
                if attempt < _MAX_RETRIES - 1:
                    wait = min(_RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60)
                    log.warning("LLM request timed out; retrying in %ds.", wait)
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError("LLM request failed after all retries")

    def ask(self, prompt: str, **kwargs) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def close(self) -> None:
        self._client.close()


class _GeminiCompatForbidden(Exception):
    """Gemini compatibility endpoint requires native API fallback."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(f"Gemini compatibility 403: {response.text[:200]}")


_instance: LLMClient | None = None


def get_client() -> LLMClient:
    """Return the process-level LLM client singleton."""
    global _instance
    if _instance is None:
        base_url, model, api_key = _detect_provider()
        provider = "OpenAI Responses" if base_url == _OPENAI_BASE else base_url
        log.info("LLM provider: %s  model: %s", provider, model)
        _instance = LLMClient(base_url, model, api_key)
    return _instance
