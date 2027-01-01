"""Environment-backed configuration for language-model calls."""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

Provider = Literal["groq", "gemini"]


class LLMConfig(BaseModel):
    """Fixed provider configuration used for a reproducible run."""

    model_config = ConfigDict(extra="forbid")

    provider: Provider = "gemini"
    model: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    backoff_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    max_output_tokens: int = Field(default=512, ge=1, le=8192)
    rate_limit_per_minute: int | None = Field(default=None, ge=1, le=1000)
    min_request_interval_seconds: float = Field(default=0.0, ge=0.0, le=60.0)

    def __init__(self, **data):
        provider = data.get("provider", "gemini")
        data.setdefault("rate_limit_per_minute", 12 if provider == "gemini" else None)
        data.setdefault("min_request_interval_seconds", 5.0 if provider == "gemini" else 0.0)
        super().__init__(**data)

    @field_validator("model")
    @classmethod
    def non_empty_model(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model must not be empty")
        return value

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return {
            "groq": "openai/gpt-oss-20b",
            "gemini": "gemini-3.5-flash-lite",
        }[self.provider]

    @classmethod
    def from_env(cls, *, provider: Provider | None = None) -> LLMConfig:
        """Load non-secret settings from the environment and local .env file."""

        load_dotenv()
        selected_provider = provider or os.getenv("LLM_PROVIDER", "gemini")
        return cls(
            provider=selected_provider,
            model=os.getenv("LLM_MODEL") or None,
            temperature=_float_env("LLM_TEMPERATURE", 0.0),
            timeout_seconds=_float_env("LLM_TIMEOUT_SECONDS", 30.0),
            max_retries=_int_env("LLM_MAX_RETRIES", 2),
            backoff_seconds=_float_env("LLM_BACKOFF_SECONDS", 1.0),
            max_output_tokens=_int_env("LLM_MAX_OUTPUT_TOKENS", 512),
            rate_limit_per_minute=(
                _int_env("LLM_RATE_LIMIT_PER_MINUTE", 12)
                if os.getenv("LLM_RATE_LIMIT_PER_MINUTE") is not None
                else None
            ),
            min_request_interval_seconds=_float_env(
                "LLM_MIN_REQUEST_INTERVAL_SECONDS",
                5.0 if selected_provider == "gemini" else 0.0,
            ),
        )


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)
