"""Small provider-neutral structured-output interface for Groq and Gemini."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from .config import LLMConfig, Provider

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class LLMError(RuntimeError):
    """Base class for sanitized model-call failures."""


class MissingCredentialError(LLMError):
    """Raised when the configured provider key is absent."""


class LLMQuotaExhaustedError(LLMError):
    """Raised when a provider reports a rate or quota limit."""


class LLMTemporaryRateLimitError(LLMQuotaExhaustedError):
    """Raised when bounded retries cannot clear a temporary throttle."""


class LLMStructuredOutputError(LLMError):
    """Raised when a provider response is not valid for the requested schema."""


class RequestRateLimiter:
    """Small, provider/model-aware limiter with injectable time for tests."""

    def __init__(
        self,
        *,
        requests_per_minute: int | None,
        min_interval: float,
        clock=time.monotonic,
        sleeper=time.sleep,
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self.min_interval = min_interval
        self.clock = clock
        self.sleeper = sleeper
        self._request_times: list[float] = []
        self._last_request: float | None = None

    def wait(self) -> None:
        now = self.clock()
        if self._last_request is not None and self.min_interval:
            self.sleeper(max(0.0, self.min_interval - (now - self._last_request)))
            now = self.clock()
        if self.requests_per_minute:
            self._request_times = [value for value in self._request_times if now - value < 60.0]
            if len(self._request_times) >= self.requests_per_minute:
                self.sleeper(60.0 - (now - self._request_times[0]))
                now = self.clock()
                self._request_times = [value for value in self._request_times if now - value < 60.0]
        self._request_times.append(now)
        self._last_request = now

    def reset(self) -> None:
        self._request_times.clear()
        self._last_request = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class LLMResult[ResponseT: BaseModel]:
    data: ResponseT
    provider: Provider
    model: str
    latency_ms: int
    usage: TokenUsage
    request_count: int = 1
    retry_count: int = 0


@dataclass(frozen=True)
class LLMTextResult:
    text: str
    provider: Provider
    model: str
    latency_ms: int
    usage: TokenUsage
    request_count: int = 1
    retry_count: int = 0


class LLMClient:
    """Call one explicitly configured provider without automatic failover."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        api_key: str | None = None,
        rate_limiter: RequestRateLimiter | None = None,
    ) -> None:
        self.config = config
        self._api_key = api_key or os.getenv(_key_name(config.provider))
        self._client: Any | None = None
        self._rate_limiter = rate_limiter or RequestRateLimiter(
            requests_per_minute=config.rate_limit_per_minute,
            min_interval=config.min_request_interval_seconds,
        )

    def generate(self, prompt: str, response_model: type[ResponseT]) -> LLMResult[ResponseT]:
        """Generate JSON and validate it with the supplied Pydantic model."""

        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not self._api_key:
            raise MissingCredentialError(f"missing credential for {self.config.provider}")

        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                self._rate_limiter.wait()
                text, usage = self._call_once(prompt, response_model)
                try:
                    data = response_model.model_validate_json(text)
                except (TypeError, ValueError, json.JSONDecodeError) as error:
                    raise LLMStructuredOutputError(
                        f"{self.config.provider} returned invalid structured output"
                    ) from error
                return LLMResult(
                    data=data,
                    provider=self.config.provider,
                    model=self.config.resolved_model,
                    latency_ms=round((time.perf_counter() - started) * 1000),
                    usage=usage,
                    request_count=attempt + 1,
                    retry_count=attempt,
                )
            except LLMStructuredOutputError:
                raise
            except Exception as error:
                last_error = error
                status = _status_code(error)
                if status == 429:
                    if _is_daily_quota(error):
                        raise LLMQuotaExhaustedError(
                            f"{self.config.provider} daily quota exhausted"
                        ) from error
                    if attempt >= self.config.max_retries:
                        raise LLMTemporaryRateLimitError(
                            f"{self.config.provider} quota or rate limit exhausted"
                        ) from error
                    delay = _server_retry_delay(error)
                    time.sleep(
                        delay if delay is not None else self.config.backoff_seconds * (2**attempt)
                    )
                    continue
                if not _retryable(error) or attempt >= self.config.max_retries:
                    raise LLMError(
                        f"{self.config.provider} request failed ({_error_category(error)})"
                    ) from error
                time.sleep(self.config.backoff_seconds * (2**attempt))
        raise LLMError(f"{self.config.provider} request failed") from last_error

    def generate_text(self, prompt: str) -> LLMTextResult:
        """Generate bounded plain text without provider JSON-schema enforcement."""
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not self._api_key:
            raise MissingCredentialError(f"missing credential for {self.config.provider}")
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                self._rate_limiter.wait()
                text, usage = self._call_once(prompt, None)
                return LLMTextResult(
                    text=text,
                    provider=self.config.provider,
                    model=self.config.resolved_model,
                    latency_ms=round((time.perf_counter() - started) * 1000),
                    usage=usage,
                    request_count=attempt + 1,
                    retry_count=attempt,
                )
            except Exception as error:
                last_error = error
                status = _status_code(error)
                if status == 429:
                    if _is_daily_quota(error):
                        raise LLMQuotaExhaustedError(
                            f"{self.config.provider} daily quota exhausted"
                        ) from error
                    if attempt >= self.config.max_retries:
                        raise LLMTemporaryRateLimitError(
                            f"{self.config.provider} quota or rate limit exhausted"
                        ) from error
                    delay = _server_retry_delay(error)
                    time.sleep(
                        delay if delay is not None else self.config.backoff_seconds * (2**attempt)
                    )
                    continue
                if not _retryable(error) or attempt >= self.config.max_retries:
                    raise LLMError(
                        f"{self.config.provider} request failed ({_error_category(error)})"
                    ) from error
                time.sleep(self.config.backoff_seconds * (2**attempt))
        raise LLMError(f"{self.config.provider} request failed") from last_error

    def _call_once(
        self, prompt: str, response_model: type[ResponseT] | None
    ) -> tuple[str, TokenUsage]:
        if self.config.provider == "groq":
            return self._call_groq(prompt, response_model)
        return self._call_gemini(prompt, response_model)

    def _call_groq(
        self, prompt: str, response_model: type[ResponseT] | None
    ) -> tuple[str, TokenUsage]:
        from groq import Groq

        if self._client is None:
            self._client = Groq(
                api_key=self._api_key,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )
        request = {
            "model": self.config.resolved_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only valid JSON."
                    if response_model is not None
                    else "Return only the requested plain-text answer.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.config.temperature,
            "max_completion_tokens": self.config.max_output_tokens,
        }
        if response_model is not None and not getattr(
            response_model, "__pydantic_root_model__", False
        ):
            request["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(**request)
        content = response.choices[0].message.content
        if not content:
            raise LLMStructuredOutputError("groq returned an empty response")
        usage = response.usage
        return content, TokenUsage(
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            reasoning_tokens=getattr(usage, "reasoning_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
        )

    def _call_gemini(
        self, prompt: str, response_model: type[ResponseT] | None
    ) -> tuple[str, TokenUsage]:
        from google import genai
        from google.genai import types

        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=round(self.config.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        config = {"temperature": self.config.temperature}
        if response_model is not None:
            config.update(
                response_mime_type="application/json",
                response_json_schema=response_model.model_json_schema(),
            )
        response = self._client.models.generate_content(
            model=self.config.resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(**config),
        )
        content = response.text
        if not content:
            raise LLMStructuredOutputError("gemini returned an empty response")
        usage = response.usage_metadata
        return content, TokenUsage(
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            completion_tokens=getattr(usage, "candidates_token_count", None),
            reasoning_tokens=getattr(usage, "thoughts_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
        )


def _key_name(provider: Provider) -> str:
    return "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"


def _status_code(error: Exception) -> int | None:
    value = getattr(error, "status_code", None)
    if value is None:
        value = getattr(error, "code", None)
    return value if isinstance(value, int) else None


def _server_retry_delay(error: Exception) -> float | None:
    for name in ("retry_after", "retry_after_seconds"):
        value = getattr(error, name, None)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value)
    headers = getattr(error, "headers", None)
    if headers:
        value = headers.get("retry-after") or headers.get("Retry-After")
        try:
            if value is not None:
                return max(0.0, float(value))
        except (TypeError, ValueError):
            pass
    match = re.search(
        r"(?:retry(?: after| in)|try again in)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        str(error),
        re.I,
    )
    return float(match.group(1)) if match else None


def _is_daily_quota(error: Exception) -> bool:
    text = str(error).casefold()
    return any(term in text for term in ("per day", "daily", "quota exceeded", "limit: 0"))


def _retryable(error: Exception) -> bool:
    return (
        _status_code(error) in {408, 500, 502, 503, 504, 529}
        or isinstance(error, (TimeoutError, ConnectionError))
        or error.__class__.__name__ in {"APITimeoutError", "APIConnectionError"}
    )


def _error_category(error: Exception) -> str:
    status = _status_code(error)
    if status is not None:
        return f"http_{status}"
    if isinstance(error, TimeoutError) or error.__class__.__name__ == "APITimeoutError":
        return "timeout"
    if isinstance(error, ConnectionError) or error.__class__.__name__ == "APIConnectionError":
        return "connection"
    return "provider_error"
