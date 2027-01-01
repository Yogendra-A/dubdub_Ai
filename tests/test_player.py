import re
from datetime import UTC, date, datetime

import pytest

from crossword_engine.llm import (
    LLMQuotaExhaustedError,
    LLMResult,
    LLMStructuredOutputError,
    LLMTextResult,
    TokenUsage,
)
from crossword_engine.models import SubmissionPuzzle
from crossword_engine.news import (
    DailyNewsCorpus,
    NewsArticle,
    content_digest,
    filter_articles_for_persona,
)
from crossword_engine.player import (
    DeterministicRetrievalPlayer,
    FixedPersonaPlayer,
    PlayerConfig,
    PlayerInfrastructureError,
    PrivateEvaluator,
)
from crossword_engine.public_view import build_public_view


class FakeGuessLLM:
    def __init__(self, guess_for_call=None, *, fail=False) -> None:
        self.prompts: list[str] = []
        self.calls = 0
        self.guess_for_call = guess_for_call
        self.fail = fail

    def generate(self, prompt, response_model):
        self.prompts.append(prompt)
        self.calls += 1
        if self.fail:
            raise LLMStructuredOutputError("mock malformed output")
        pattern = re.search(r"pattern=([A-Z.]+)", prompt).group(1)
        guess = (
            self.guess_for_call(self.calls, prompt, len(pattern))
            if self.guess_for_call
            else "Z" * len(pattern)
        )
        return LLMResult(
            data=response_model.model_validate({"guess": guess}),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            latency_ms=2,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13),
        )


class FakeTextGuessLLM:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    def generate_text(self, prompt: str) -> LLMTextResult:
        self.prompts.append(prompt)
        return LLMTextResult(
            text=self.text,
            provider="gemini",
            model="gemini-test",
            latency_ms=2,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
        )


def make_articles() -> DailyNewsCorpus:
    articles = []
    for index, topic in enumerate(("sports", "entertainment", "current_affairs", "other")):
        title = f"Synthetic {topic} briefing {index}"
        body = f"Authorized evidence about {topic} event {index}."
        url = f"https://example.test/player/{index}"
        articles.append(
            NewsArticle(
                article_id=f"player-{index}",
                title=title,
                url=url,
                publisher="Synthetic player fixture",
                published_at=datetime(2025, 11, 10, 12, tzinfo=UTC),
                news_date=date(2025, 11, 10),
                topic=topic,
                body=body,
                source_kind="other",
                content_hash=content_digest(title, body, url),
            )
        )
    return DailyNewsCorpus(
        corpus_id="player-fixture",
        news_date=date(2025, 11, 10),
        provider="synthetic",
        retrieved_at=datetime(2025, 11, 10, 13, tzinfo=UTC),
        articles=articles,
    )


def run_player(sample_puzzle, persona: str, fake: FakeGuessLLM):
    public = build_public_view(sample_puzzle)
    articles = filter_articles_for_persona(make_articles(), persona)
    player = FixedPersonaPlayer(PlayerConfig(max_evidence_articles=2), llm=fake)
    return player.play(public, articles, persona, PrivateEvaluator(sample_puzzle))


@pytest.mark.parametrize(
    ("persona", "limit"),
    [("sports_fan", 3), ("entertainment_fan", 4), ("current_affairs_fan", 6)],
)
def test_exact_consecutive_miss_limits(sample_puzzle, persona: str, limit: int) -> None:
    result = run_player(sample_puzzle, persona, FakeGuessLLM())

    assert result.trace.gave_up is True
    assert len(result.trace.attempts) == limit
    assert result.trace.words_solved == 0
    assert result.give_up_reason == f"{limit} consecutive incorrect guesses"


def test_success_resets_miss_streak_and_reveals_crossing_letters(sample_puzzle) -> None:
    answers = {word.id: word.answer for word in sample_puzzle.words}

    def guesses(call: int, prompt: str, length: int) -> str:
        entry_id = re.search(r"Entry=([^;]+)", prompt).group(1)
        return answers[entry_id] if call == 1 else "Z" * length

    result = run_player(sample_puzzle, "sports_fan", FakeGuessLLM(guesses))

    assert result.trace.attempts[0].word == "5D"
    assert result.trace.attempts[0].guess == "MEDAL"
    assert result.telemetry[0].correct is True
    assert result.telemetry[0].consecutive_misses == 0
    assert result.final_public_puzzle.grid[2][4] == "M"


def test_player_prompt_contains_only_public_clue_pattern_and_authorized_evidence(
    sample_puzzle,
) -> None:
    fake = FakeGuessLLM()
    run_player(sample_puzzle, "sports_fan", fake)

    joined = " ".join(fake.prompts)
    assert "TRAILER" not in joined
    assert "last-ball-wicket-seals" not in joined
    assert "answer key" not in joined.casefold()
    assert "completed grid" not in joined.casefold()
    assert all("pattern=" in prompt and "authorized evidence=" in prompt for prompt in fake.prompts)


def test_persona_access_restrictions_are_applied() -> None:
    corpus = make_articles()

    sports = {
        article.topic: article.body for article in filter_articles_for_persona(corpus, "sports_fan")
    }
    entertainment = {
        article.topic: article.body
        for article in filter_articles_for_persona(corpus, "entertainment_fan")
    }
    affairs = {
        article.topic: article.body
        for article in filter_articles_for_persona(corpus, "current_affairs_fan")
    }

    assert sports["sports"] is not None and sports["entertainment"] is None
    assert entertainment["entertainment"] is not None and entertainment["sports"] is None
    assert affairs["current_affairs"] is not None and affairs["sports"] is None


def test_no_cross_round_state_leakage(sample_puzzle) -> None:
    first = run_player(sample_puzzle, "sports_fan", FakeGuessLLM())
    second = run_player(sample_puzzle, "sports_fan", FakeGuessLLM())

    assert first.trace == second.trace
    assert first.telemetry[0].attempt_order == 1


def test_malformed_model_output_is_infrastructure_failure(sample_puzzle) -> None:
    with pytest.raises(PlayerInfrastructureError, match="model request failed"):
        run_player(sample_puzzle, "sports_fan", FakeGuessLLM(fail=True))


def test_quota_failure_is_not_counted_as_a_wrong_guess(sample_puzzle) -> None:
    class QuotaLLM(FakeGuessLLM):
        def generate(self, prompt, response_model):
            raise LLMQuotaExhaustedError("quota")

    with pytest.raises(PlayerInfrastructureError, match="quota exhausted"):
        run_player(sample_puzzle, "sports_fan", QuotaLLM())


def test_plain_text_invalid_guess_reports_sanitized_reason(sample_puzzle) -> None:
    player = FixedPersonaPlayer(
        PlayerConfig(max_malformed_retries=0), llm=FakeTextGuessLLM("MEDAL EXTRA")
    )

    with pytest.raises(PlayerInfrastructureError, match="multiple tokens"):
        player.play(
            build_public_view(sample_puzzle),
            filter_articles_for_persona(make_articles(), "sports_fan"),
            "sports_fan",
            PrivateEvaluator(sample_puzzle),
        )


def test_retrieval_player_returns_full_word_from_authorized_news(sample_puzzle) -> None:
    corpus = make_articles()
    player = DeterministicRetrievalPlayer()
    result = player.play(
        build_public_view(sample_puzzle),
        filter_articles_for_persona(corpus, "sports_fan"),
        "sports_fan",
        PrivateEvaluator(sample_puzzle),
    )

    assert all(len(attempt.guess) != 1 for attempt in result.trace.attempts)
    assert result.token_report.total_tokens == 0


def test_telemetry_is_chronological_and_official_trace_compatible(sample_puzzle) -> None:
    result = run_player(sample_puzzle, "sports_fan", FakeGuessLLM())
    assert [item.attempt_order for item in result.telemetry] == list(
        range(1, len(result.telemetry) + 1)
    )
    submission = SubmissionPuzzle(
        **sample_puzzle.model_dump(exclude={"plays"}),
        plays=[
            result.trace,
            result.trace.model_copy(update={"persona": "entertainment_fan"}),
            result.trace.model_copy(update={"persona": "current_affairs_fan"}),
        ],
    )
    assert len(submission.plays) == 3
