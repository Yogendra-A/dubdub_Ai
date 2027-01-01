import pytest

from crossword_engine.config import LLMConfig
from crossword_engine.llm import (
    LLMClient,
    LLMQuotaExhaustedError,
    LLMTemporaryRateLimitError,
    RequestRateLimiter,
)


def test_gemini_defaults_to_conservative_spacing():
    config = LLMConfig(provider="gemini")
    assert config.rate_limit_per_minute == 12
    assert config.min_request_interval_seconds == 5


def test_limiter_uses_mocked_clock_and_spacing():
    now = [0.0]
    sleeps = []

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RequestRateLimiter(requests_per_minute=12, min_interval=5, clock=clock, sleeper=sleep)
    limiter.wait()
    now[0] = 1
    limiter.wait()
    assert sleeps == [4]


def test_temporary_429_uses_server_retry_delay(monkeypatch):
    config = LLMConfig(
        provider="gemini", model="test", max_retries=1, min_request_interval_seconds=0
    )
    client = LLMClient(
        config,
        api_key="not-real",
        rate_limiter=RequestRateLimiter(
            requests_per_minute=None,
            min_interval=0,
            sleeper=lambda _: None,
        ),
    )
    calls = 0
    delays = []

    class Response429(Exception):
        status_code = 429
        retry_after = 7

    def call(*_):
        nonlocal calls
        calls += 1
        raise Response429("temporary")

    monkeypatch.setattr(client, "_call_once", call)
    monkeypatch.setattr("crossword_engine.llm.time.sleep", delays.append)
    with pytest.raises(LLMTemporaryRateLimitError):
        client.generate("x", object)
    assert calls == 2
    assert delays == [7]


def test_daily_quota_is_not_retried(monkeypatch):
    config = LLMConfig(
        provider="gemini", model="test", max_retries=3, min_request_interval_seconds=0
    )
    client = LLMClient(
        config,
        api_key="not-real",
        rate_limiter=RequestRateLimiter(
            requests_per_minute=None,
            min_interval=0,
            sleeper=lambda _: None,
        ),
    )
    calls = 0

    class Response429(Exception):
        status_code = 429

    def call(*_):
        nonlocal calls
        calls += 1
        raise Response429("daily quota exceeded")

    monkeypatch.setattr(client, "_call_once", call)
    with pytest.raises(LLMQuotaExhaustedError, match="daily quota"):
        client.generate("x", object)
    assert calls == 1
