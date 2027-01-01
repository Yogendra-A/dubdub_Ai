"""Opt-in live smoke test; never prints credentials or model response content."""

from __future__ import annotations

import sys

from pydantic import BaseModel, Field

from crossword_engine.config import LLMConfig
from crossword_engine.llm import LLMClient, LLMError


class SmokeResponse(BaseModel):
    candidate_answer: str = Field(min_length=1)
    clue: str = Field(min_length=1)
    guess: str = Field(min_length=1)


PROMPT = (
    "Return candidate_answer, clue, and guess as JSON. The candidate answer is ORBIT; "
    "the clue is 'Path followed by a satellite'; the crossing pattern is ORBIT."
)


def main() -> int:
    exit_code = 0
    for provider in ("groq", "gemini"):
        try:
            config = LLMConfig.from_env(provider=provider)  # type: ignore[arg-type]
            result = LLMClient(config).generate(PROMPT, SmokeResponse)
            usage = result.usage
            print(
                f"{provider}: success model={result.model} latency_ms={result.latency_ms} "
                f"json_valid=True prompt_tokens={usage.prompt_tokens} "
                f"completion_tokens={usage.completion_tokens} total_tokens={usage.total_tokens}"
            )
        except LLMError as error:
            exit_code = 1
            print(f"{provider}: {type(error).__name__}: {error}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
