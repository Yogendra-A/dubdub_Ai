"""Offline synthetic components used by the reproducible CLI demonstration."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

from .creator import (
    CandidateFeatures,
    CreatorCandidate,
    CreatorDiagnostics,
    CreatorResult,
    TokenReport,
)
from .crossword import SolverConfig, build_crossword
from .llm import LLMResult, TokenUsage
from .models import CandidateAnswer, PrivatePuzzle, SourceMetadata
from .news import DailyNewsCorpus, NewsArticle, content_digest
from .player import FixedPersonaPlayer, PlayerConfig
from .public_view import build_public_view
from .training import ExperimentConfig, TrainingRunner
from .validation import validate_puzzle_structure

DEMO_ANSWERS = "TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER".split()


def synthetic_corpus(news_date: date) -> DailyNewsCorpus:
    articles = []
    for index, answer in enumerate(DEMO_ANSWERS):
        topic = (
            "sports",
            "sports",
            "entertainment",
            "entertainment",
            "current_affairs",
            "current_affairs",
            "other",
            "other",
        )[index]
        title = f"{answer} event briefing {news_date.isoformat()}"
        body = f"Specific event details describe {answer.lower()} in the synthetic fixture."
        url = f"https://example.test/demo/{news_date.isoformat()}/{index}"
        articles.append(
            NewsArticle(
                article_id=f"demo-{news_date.isoformat()}-{index}",
                title=title,
                url=url,
                publisher="Synthetic fixture only",
                published_at=datetime.combine(news_date, datetime.min.time(), tzinfo=UTC),
                news_date=news_date,
                topic=topic,
                body=body,
                source_kind="other",
                content_hash=content_digest(title, body, url),
            )
        )
    return DailyNewsCorpus(
        corpus_id=f"demo-{news_date.isoformat()}",
        news_date=news_date,
        provider="synthetic-fixture",
        retrieved_at=datetime.combine(news_date, datetime.min.time(), tzinfo=UTC),
        articles=articles,
    )


class SyntheticCreator:
    def extract_candidates(self, corpus):
        candidates = []
        for index, answer in enumerate(DEMO_ANSWERS):
            article = corpus.articles[index]
            candidates.append(
                CreatorCandidate(
                    candidate=CandidateAnswer(
                        candidate_id=f"{article.article_id}:{answer}",
                        answer=answer,
                        clue=f"Event detail {index}",
                        topic=article.topic,
                        source=SourceMetadata(
                            title=article.title,
                            url=str(article.url),
                            published_date=corpus.news_date,
                        ),
                    ),
                    evidence=f"Specific event details describe {answer.lower()}.",
                    features=CandidateFeatures(
                        topic=article.topic,
                        answer_length=len(answer),
                        headline_visibility=True,
                        source_article_id=article.article_id,
                        answer_type="headline_term",
                        estimated_familiarity=0.5,
                    ),
                )
            )
        return candidates, Counter()

    def create_from_candidates(self, corpus, candidates, *, puzzle_id, rejected=None):
        words = [
            item.candidate.model_copy(update={"clue": f"Event detail {index}"})
            for index, item in enumerate(candidates)
        ]
        built = build_crossword(
            words,
            puzzle_id=puzzle_id,
            news_date=corpus.news_date,
            config=SolverConfig(max_nodes=100_000, max_seconds=5),
        )
        validate_puzzle_structure(built.puzzle)
        private = built.puzzle
        public = build_public_view(private)
        diagnostics = CreatorDiagnostics(
            article_count=len(corpus.articles),
            extraction_batches=0,
            extracted_candidates=len(candidates),
            accepted_candidates=len(candidates),
            rejected_candidates={},
            clue_batches=0,
            clue_retries=0,
            solver_nodes=built.stats.nodes_explored,
            solver_backtracks=built.stats.backtracks,
            tokens=TokenReport(
                api_requests=0,
                retries=0,
                cache_hits=0,
                input_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
            ),
            operation_tokens={},
        )
        return CreatorResult(
            private_puzzle=private,
            public_puzzle=public,
            candidates=tuple(candidates),
            provenance={item.candidate_id: item.candidate.source for item in candidates},
            diagnostics=diagnostics,
        )


class _DemoGuessLLM:
    def __init__(self, puzzle: PrivatePuzzle, target: int) -> None:
        self.answers = {word.id: word.answer for word in puzzle.words}
        self.target = target
        self.calls = 0

    def generate(self, prompt: str, response_model: type[BaseModel]) -> LLMResult:
        self.calls += 1
        entry_id = re.search(r"Entry=([^;]+)", prompt).group(1)
        guess = (
            self.answers[entry_id]
            if self.calls <= self.target
            else "Z" * len(self.answers[entry_id])
        )
        return LLMResult(
            data=response_model.model_validate({"guess": guess}),
            provider="synthetic",
            model="synthetic-player",
            latency_ms=0,
            usage=TokenUsage(
                prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, total_tokens=0
            ),
        )


class SyntheticPlayer:
    def play(self, public_puzzle, articles, persona, evaluator, prior_result=None):
        offset = {"sports_fan": 0, "entertainment_fan": 1, "current_affairs_fan": 2}[persona]
        target = 4 + ((public_puzzle.news_date.day + offset) % 3)
        player = FixedPersonaPlayer(
            PlayerConfig(provider="gemini", model="synthetic-player"),
            llm=_DemoGuessLLM(_private_from_public(public_puzzle, evaluator), target),
        )
        return player.play(public_puzzle, articles, persona, evaluator, prior_result=prior_result)


def _private_from_public(public, evaluator):
    return (
        evaluator._puzzle
        if hasattr(evaluator, "_puzzle")
        else PrivatePuzzle(
            puzzle_id=public.puzzle_id,
            news_date=public.news_date,
            grid=[row.replace(".", "A") for row in public.grid],
            words=[],
        )
    )


def make_demo_runner(output_dir: Path) -> TrainingRunner:
    training_dates = tuple(date(2026, 1, index) for index in range(1, 6))
    evaluation_dates = tuple(date(2026, 2, index) for index in range(1, 4))
    return TrainingRunner(
        ExperimentConfig(training_dates, evaluation_dates, output_dir),
        corpus_loader=synthetic_corpus,
        creator_factory=lambda policy: SyntheticCreator(),
        player_factory=SyntheticPlayer,
    )
