"""Fixed, stateless persona players and private gameplay evaluation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .llm import (
    LLMClient,
    LLMError,
    LLMQuotaExhaustedError,
    LLMResult,
    LLMTemporaryRateLimitError,
)
from .models import Attempt, Persona, PlayTrace, PrivatePuzzle, PublicPuzzle
from .news import PlayerArticle
from .public_view import reveal_entry


class GuessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guess: str = Field(min_length=1, max_length=9)


class PlayerConfig(BaseModel):
    """Fixed player behavior and model settings for every round."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    max_output_tokens: int = Field(default=64, ge=1, le=512)
    max_malformed_retries: int = Field(default=1, ge=0, le=2)
    max_evidence_articles: int = Field(default=2, ge=0, le=5)
    max_evidence_chars: int = Field(default=500, ge=100, le=2000)

    @classmethod
    def from_env(cls) -> PlayerConfig:
        import os

        from dotenv import load_dotenv

        load_dotenv()
        provider = os.getenv("PLAYER_LLM_PROVIDER", "gemini")
        model = os.getenv("PLAYER_LLM_MODEL", "gemini-3.5-flash-lite")
        return cls(provider=provider, model=model)


class PlayerInfrastructureError(RuntimeError):
    """Raised when a player request cannot produce a valid guess."""

    def __init__(self, message: str, *, partial_result: PlayerResult | None = None) -> None:
        super().__init__(message)
        self.partial_result = partial_result


@dataclass(frozen=True)
class GuessTelemetry:
    persona: Persona
    entry_id: str
    guess: str
    correct: bool
    attempt_order: int
    pattern_before: str
    consecutive_misses: int
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    latency_ms: int
    api_requests: int
    retries: int
    retrieval_article_ids: tuple[str, ...]


@dataclass(frozen=True)
class PlayerTokenReport:
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    api_requests: int
    retries: int
    cache_hits: int = 0


@dataclass(frozen=True)
class PlayerResult:
    trace: PlayTrace
    telemetry: tuple[GuessTelemetry, ...]
    token_report: PlayerTokenReport
    final_public_puzzle: PublicPuzzle
    give_up_reason: str | None


@dataclass(frozen=True)
class EvaluationOutcome:
    correct: bool
    public_puzzle: PublicPuzzle


class GuessEvaluator(Protocol):
    def evaluate(
        self, public_puzzle: PublicPuzzle, entry_id: str, guess: str
    ) -> EvaluationOutcome: ...


class PrivateEvaluator:
    """Private answer checker; its answers never enter the player prompt."""

    def __init__(self, puzzle: PrivatePuzzle) -> None:
        self._puzzle = puzzle
        self._answers = {word.id: word.answer for word in puzzle.words}

    def evaluate(self, public_puzzle: PublicPuzzle, entry_id: str, guess: str) -> EvaluationOutcome:
        answer = self._answers.get(entry_id)
        if answer is None:
            raise PlayerInfrastructureError("unknown private entry")
        if guess == answer:
            return EvaluationOutcome(True, reveal_entry(public_puzzle, entry_id, answer))
        return EvaluationOutcome(False, public_puzzle)


class FixedPersonaPlayer:
    """A fresh, stateless player run with deterministic entry selection."""

    GIVE_UP_LIMITS: dict[Persona, int] = {
        "sports_fan": 3,
        "entertainment_fan": 4,
        "current_affairs_fan": 6,
    }

    def __init__(self, config: PlayerConfig | None = None, *, llm=None) -> None:
        self.config = config or PlayerConfig.from_env()
        self.llm = llm or LLMClient(self._llm_config())

    def play(
        self,
        public_puzzle: PublicPuzzle,
        articles: Sequence[PlayerArticle],
        persona: Persona,
        evaluator: GuessEvaluator,
        prior_result: PlayerResult | None = None,
    ) -> PlayerResult:
        """Play without receiving private puzzle truth or previous-run state."""

        current_public = prior_result.final_public_puzzle if prior_result else public_puzzle
        traces: list[Attempt] = list(prior_result.trace.attempts) if prior_result else []
        telemetry: list[GuessTelemetry] = list(prior_result.telemetry) if prior_result else []
        attempted: set[str] = {item.word for item in traces}
        solved: set[str] = {item.entry_id for item in telemetry if item.correct}
        misses = telemetry[-1].consecutive_misses if telemetry else 0
        give_up_reason: str | None = None

        while misses < self.GIVE_UP_LIMITS[persona]:
            entry = _select_entry(current_public, attempted)
            if entry is None:
                break
            pattern = _entry_pattern(current_public, entry)
            relevant = _retrieve_articles(entry.clue, articles, self.config)
            try:
                guess_result = self._guess(entry.id, entry.clue, pattern, entry.length, relevant)
            except PlayerInfrastructureError as error:
                error.partial_result = self._result(
                    public_puzzle,
                    current_public,
                    persona,
                    traces,
                    telemetry,
                    solved,
                    misses,
                    f"infrastructure failure: {error}",
                )
                raise
            guess = _normalize_guess(guess_result.data.guess, entry.length)
            outcome = evaluator.evaluate(current_public, entry.id, guess)
            attempted.add(entry.id)
            traces.append(Attempt(word=entry.id, guess=guess))
            if outcome.correct:
                solved.add(entry.id)
                misses = 0
            else:
                misses += 1
            current_public = outcome.public_puzzle
            telemetry.append(
                GuessTelemetry(
                    persona=persona,
                    entry_id=entry.id,
                    guess=guess,
                    correct=outcome.correct,
                    attempt_order=len(traces),
                    pattern_before=pattern,
                    consecutive_misses=misses,
                    provider=guess_result.provider,
                    model=guess_result.model,
                    input_tokens=guess_result.usage.prompt_tokens,
                    output_tokens=guess_result.usage.completion_tokens,
                    reasoning_tokens=guess_result.usage.reasoning_tokens,
                    total_tokens=guess_result.usage.total_tokens,
                    latency_ms=guess_result.latency_ms,
                    api_requests=guess_result.request_count,
                    retries=guess_result.retry_count,
                    retrieval_article_ids=tuple(article.article_id for article in relevant),
                )
            )
        if misses >= self.GIVE_UP_LIMITS[persona]:
            give_up_reason = f"{misses} consecutive incorrect guesses"

        return self._result(
            public_puzzle,
            current_public,
            persona,
            traces,
            telemetry,
            solved,
            misses,
            give_up_reason,
        )

    @staticmethod
    def _result(
        initial_public: PublicPuzzle,
        current_public: PublicPuzzle,
        persona: Persona,
        traces: list[Attempt],
        telemetry: list[GuessTelemetry],
        solved: set[str],
        misses: int,
        give_up_reason: str | None,
    ) -> PlayerResult:
        del initial_public
        give_up_limit = FixedPersonaPlayer.GIVE_UP_LIMITS[persona]
        return PlayerResult(
            trace=PlayTrace(
                persona=persona,
                attempts=traces,
                gave_up=misses >= give_up_limit,
                words_solved=len(solved),
            ),
            telemetry=tuple(telemetry),
            token_report=_token_report(telemetry),
            final_public_puzzle=current_public,
            give_up_reason=give_up_reason,
        )

    def _guess(
        self,
        entry_id: str,
        clue: str,
        pattern: str,
        length: int,
        articles: Sequence[PlayerArticle],
    ) -> LLMResult[GuessResponse]:
        evidence = [
            {
                "title": article.title,
                "body": article.body[: self.config.max_evidence_chars]
                if article.body is not None
                else None,
            }
            for article in articles
        ]
        prompt = (
            "Return exactly one uppercase English word and nothing else. "
            f"It must contain exactly {length} letters and match known crossing letters. "
            f"Entry={entry_id}; pattern={pattern}; clue={clue}; authorized evidence={evidence}"
        )
        try:
            if not hasattr(self.llm, "generate_text"):
                return self.llm.generate(prompt, GuessResponse)
            last_error: PlayerInfrastructureError | None = None
            for _ in range(self.config.max_malformed_retries + 1):
                result = self.llm.generate_text(prompt)
                guess, reason = _normalize_plain_guess(result.text, length, pattern)
                if guess is not None:
                    return LLMResult(
                        data=GuessResponse(guess=guess),
                        provider=result.provider,
                        model=result.model,
                        latency_ms=result.latency_ms,
                        usage=result.usage,
                        request_count=result.request_count,
                        retry_count=result.retry_count,
                    )
                last_error = PlayerInfrastructureError(
                    f"player model returned an invalid guess format: {reason}"
                )
            raise last_error or PlayerInfrastructureError(
                "player model returned an invalid guess format"
            )
        except (LLMQuotaExhaustedError, LLMTemporaryRateLimitError) as error:
            raise PlayerInfrastructureError("player model free quota exhausted") from error
        except LLMError as error:
            raise PlayerInfrastructureError(f"player model request failed: {error}") from error

    def _llm_config(self):
        from .config import LLMConfig

        return LLMConfig(
            provider=self.config.provider,
            model=self.config.model,
            temperature=self.config.temperature,
            timeout_seconds=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
            max_output_tokens=self.config.max_output_tokens,
        )


class DeterministicRetrievalPlayer:
    """Zero-token player using only public clues and persona-authorized news text."""

    GIVE_UP_LIMITS = FixedPersonaPlayer.GIVE_UP_LIMITS

    def play(
        self,
        public_puzzle: PublicPuzzle,
        articles: Sequence[PlayerArticle],
        persona: Persona,
        evaluator: GuessEvaluator,
        prior_result: PlayerResult | None = None,
    ) -> PlayerResult:
        current_public = prior_result.final_public_puzzle if prior_result else public_puzzle
        traces = list(prior_result.trace.attempts) if prior_result else []
        telemetry = list(prior_result.telemetry) if prior_result else []
        attempted = {item.word for item in traces}
        solved = {item.entry_id for item in telemetry if item.correct}
        misses = traces[-1].guess == "" if traces else False
        misses = 0
        if traces:
            for item in traces:
                misses = 0 if item.guess else misses + 1
        while misses < self.GIVE_UP_LIMITS[persona]:
            entry = _select_entry(current_public, attempted)
            if entry is None:
                break
            pattern = _entry_pattern(current_public, entry)
            guess = _retrieval_guess(entry, current_public, articles)
            outcome = evaluator.evaluate(current_public, entry.id, guess)
            attempted.add(entry.id)
            traces.append(Attempt(word=entry.id, guess=guess))
            if outcome.correct:
                solved.add(entry.id)
                misses = 0
            else:
                misses += 1
            current_public = outcome.public_puzzle
            telemetry.append(
                GuessTelemetry(
                    persona=persona,
                    entry_id=entry.id,
                    guess=guess,
                    correct=outcome.correct,
                    attempt_order=len(traces),
                    pattern_before=pattern,
                    consecutive_misses=misses,
                    provider="none",
                    model="deterministic_retrieval_v2",
                    input_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    latency_ms=0,
                    api_requests=0,
                    retries=0,
                    retrieval_article_ids=tuple(article.article_id for article in articles),
                )
            )
        gave_up = misses >= self.GIVE_UP_LIMITS[persona]
        return PlayerResult(
            trace=PlayTrace(
                persona=persona,
                attempts=traces,
                gave_up=gave_up,
                words_solved=len(solved),
            ),
            telemetry=tuple(telemetry),
            token_report=PlayerTokenReport(
                input_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                api_requests=0,
                retries=0,
            ),
            final_public_puzzle=current_public,
            give_up_reason=(f"{misses} consecutive incorrect guesses" if gave_up else None),
        )


def _select_entry(public: PublicPuzzle, attempted: set[str]):
    available = [entry for entry in public.entries if entry.id not in attempted]
    if not available:
        return None
    return min(
        available,
        key=lambda entry: (
            -sum(letter != "." for letter in _entry_pattern(public, entry)),
            len(entry.clue),
            entry.id,
        ),
    )


def _entry_pattern(public: PublicPuzzle, entry) -> str:
    grid = public.grid
    row_step, col_step = (0, 1) if entry.direction == "across" else (1, 0)
    row, col = entry.row - 1, entry.col - 1
    return "".join(grid[row + row_step * i][col + col_step * i] for i in range(entry.length))


def _retrieval_guess(entry, public: PublicPuzzle, articles: Sequence[PlayerArticle]) -> str:
    ranked = _retrieval_ranked_candidates(entry, public, articles)
    return ranked[0][0] if ranked else ""


def _retrieval_ranked_candidates(
    entry, public: PublicPuzzle, articles: Sequence[PlayerArticle]
) -> list[tuple[str, float]]:
    pattern = _entry_pattern(public, entry)
    clue_tokens = _retrieval_tokens(entry.clue)
    candidates: dict[str, float] = {}
    for article in articles:
        for sentence, is_headline in _retrieval_sentences(article):
            tokens = re.findall(r"[A-Za-z]{3,}", sentence.upper())
            words = set(tokens)
            source_tokens = re.findall(r"[A-Za-z]{3,}", sentence)
            words.update(
                source_tokens[index].upper() + source_tokens[index + 1].upper()
                for index in range(len(source_tokens) - 1)
                if source_tokens[index].istitle() and source_tokens[index + 1].istitle()
            )
            relevance = len(clue_tokens & _retrieval_tokens(sentence))
            for word in words:
                if len(word) != entry.length or any(
                    known != "." and known != word[index] for index, known in enumerate(pattern)
                ):
                    continue
                score = 4.0 * relevance + (3.0 if is_headline else 0.0) + min(1.5, len(word) * 0.15)
                candidates[word] = max(candidates.get(word, float("-inf")), score)
    return sorted(candidates.items(), key=lambda item: (-item[1], item[0]))


def _retrieval_sentences(article: PlayerArticle) -> list[tuple[str, bool]]:
    sentences = [(article.title, True)]
    if article.body:
        sentences.extend((part, False) for part in re.split(r"(?<=[.!?])\s+", article.body))
    return [(sentence, is_headline) for sentence, is_headline in sentences if sentence.strip()]


def _retrieval_tokens(value: str) -> set[str]:
    stopwords = {
        "about",
        "after",
        "also",
        "been",
        "from",
        "into",
        "more",
        "that",
        "than",
        "their",
        "these",
        "this",
        "through",
        "under",
        "were",
        "where",
        "with",
    }
    return {
        token.casefold()
        for token in re.findall(r"[A-Za-z]{3,}", value)
        if token.casefold() not in stopwords
    }


def _retrieve_articles(
    clue: str, articles: Sequence[PlayerArticle], config: PlayerConfig
) -> list[PlayerArticle]:
    clue_tokens = set(re.findall(r"[A-Za-z]{3,}", clue.casefold()))

    def score(article: PlayerArticle) -> tuple[int, str]:
        text = f"{article.title} {article.body or ''}".casefold()
        return (sum(token in text for token in clue_tokens), article.article_id)

    ranked = sorted(articles, key=score, reverse=True)
    return [article for article in ranked[: config.max_evidence_articles] if score(article)[0] > 0]


def _normalize_guess(value: str, length: int) -> str:
    guess = re.sub(r"[^A-Za-z]", "", value).upper()
    if len(guess) != length:
        raise PlayerInfrastructureError("player model returned an invalid guess format")
    return guess


def _normalize_plain_guess(value: str, length: int, pattern: str) -> tuple[str | None, str]:
    words = re.findall(r"[A-Za-z]+", value.strip())
    if not words:
        return None, "empty response"
    if len(words) != 1:
        return None, "multiple tokens"
    guess = words[0].upper()
    if len(guess) != length:
        return None, "wrong length"
    if any(known != "." and known != guess[index] for index, known in enumerate(pattern)):
        return None, "crossing mismatch"
    return guess, "ok"


def _token_report(telemetry: Sequence[GuessTelemetry]) -> PlayerTokenReport:
    return PlayerTokenReport(
        input_tokens=_sum_tokens([item.input_tokens for item in telemetry]),
        output_tokens=_sum_tokens([item.output_tokens for item in telemetry]),
        reasoning_tokens=_sum_tokens([item.reasoning_tokens for item in telemetry]),
        total_tokens=_sum_tokens([item.total_tokens for item in telemetry]),
        api_requests=sum(item.api_requests for item in telemetry),
        retries=sum(item.retries for item in telemetry),
    )


def _sum_tokens(values: Sequence[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value or 0 for value in values)
