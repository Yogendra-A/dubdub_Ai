import json

import pytest
from pydantic import BaseModel

from crossword_engine.config import LLMConfig
from crossword_engine.llm import (
    LLMClient,
    LLMError,
    LLMQuotaExhaustedError,
    LLMStructuredOutputError,
    MissingCredentialError,
    TokenUsage,
)


class StructuredReply(BaseModel):
    answer: str
    clue: str


def make_client(**kwargs) -> LLMClient:
    settings = {"max_retries": 1, "backoff_seconds": 0, **kwargs}
    config = LLMConfig(provider="groq", **settings)
    return LLMClient(config, api_key="test-secret")


def test_config_resolves_current_fixed_defaults() -> None:
    assert LLMConfig(provider="groq").resolved_model == "openai/gpt-oss-20b"
    assert LLMConfig(provider="gemini").resolved_model == "gemini-3.5-flash-lite"


def test_missing_credentials_fail_before_request(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(LLMConfig(provider="groq"))

    with pytest.raises(MissingCredentialError):
        client.generate("Return JSON", StructuredReply)


def test_valid_structured_response_is_pydantic_validated(monkeypatch) -> None:
    client = make_client()
    monkeypatch.setattr(
        client,
        "_call_once",
        lambda prompt, response_model: (
            json.dumps({"answer": "ORBIT", "clue": "Satellite path"}),
            TokenUsage(prompt_tokens=4, completion_tokens=5, total_tokens=9),
        ),
    )

    result = client.generate("Return JSON", StructuredReply)

    assert result.data.answer == "ORBIT"
    assert result.usage.total_tokens == 9


def test_plain_text_generation_skips_json_schema(monkeypatch) -> None:
    client = make_client()
    monkeypatch.setattr(
        client,
        "_call_once",
        lambda prompt, response_model: (
            "ORBIT\n",
            TokenUsage(prompt_tokens=3, completion_tokens=1),
        ),
    )

    result = client.generate_text("Return one word")

    assert result.text == "ORBIT\n"
    assert result.usage.prompt_tokens == 3


def test_groq_plain_text_request_omits_json_response_format(monkeypatch) -> None:
    client = make_client()
    captured = {}

    class Message:
        content = "ORBIT"

    class Choice:
        message = Message()

    class Usage:
        prompt_tokens = 3
        completion_tokens = 1
        reasoning_tokens = None
        total_tokens = 4

    class Completions:
        def create(self, **request):
            captured.update(request)
            return type("Response", (), {"choices": [Choice()], "usage": Usage()})()

    client._client = type(
        "Client", (), {"chat": type("Chat", (), {"completions": Completions()})()}
    )()
    text, _ = client._call_groq("Return one word", None)

    assert text == "ORBIT"
    assert "response_format" not in captured


@pytest.mark.parametrize("payload", ["not json", '{"answer":"ORBIT"}'])
def test_malformed_or_invalid_structured_response_fails(monkeypatch, payload: str) -> None:
    client = make_client()
    monkeypatch.setattr(
        client, "_call_once", lambda prompt, response_model: (payload, TokenUsage())
    )

    with pytest.raises(LLMStructuredOutputError):
        client.generate("Return JSON", StructuredReply)


def test_rate_limit_is_reported_as_quota_exhaustion(monkeypatch) -> None:
    class RateLimitResponse(Exception):
        status_code = 429

    client = make_client(max_retries=3)
    calls = 0

    def fail(prompt, response_model):
        nonlocal calls
        calls += 1
        raise RateLimitResponse("secret should not be returned")

    monkeypatch.setattr(client, "_call_once", fail)

    with pytest.raises(LLMQuotaExhaustedError, match="quota or rate limit") as error:
        client.generate("Return JSON", StructuredReply)

    assert calls == 4
    assert "secret" not in str(error.value)


def test_timeout_retries_with_exponential_backoff(monkeypatch) -> None:
    class APITimeoutError(Exception):
        pass

    client = make_client(max_retries=2, backoff_seconds=0.25)
    calls = 0
    delays = []

    def call(prompt, response_model):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise APITimeoutError("network detail")
        return '{"answer":"ORBIT","clue":"Satellite path"}', TokenUsage()

    monkeypatch.setattr(client, "_call_once", call)
    monkeypatch.setattr("crossword_engine.llm.time.sleep", delays.append)

    result = client.generate("Return JSON", StructuredReply)

    assert result.data.answer == "ORBIT"
    assert calls == 3
    assert delays == [0.25, 0.5]


def test_retry_exhaustion_is_sanitized(monkeypatch) -> None:
    class ServerError(Exception):
        status_code = 503

    client = make_client(max_retries=1)
    monkeypatch.setattr(
        client,
        "_call_once",
        lambda prompt, response_model: (_ for _ in ()).throw(ServerError("test-secret")),
    )

    with pytest.raises(LLMError) as error:
        client.generate("Return JSON", StructuredReply)

    assert "test-secret" not in str(error.value)
    assert "http_503" in str(error.value)
