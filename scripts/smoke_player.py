"""One opt-in three-persona Gemini smoke test using a synthetic puzzle and corpus."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

from crossword_engine.crossword import build_crossword
from crossword_engine.models import CandidateAnswer, SourceMetadata, SubmissionPuzzle
from crossword_engine.news import (
    DailyNewsCorpus,
    NewsArticle,
    content_digest,
    filter_articles_for_persona,
)
from crossword_engine.player import (
    FixedPersonaPlayer,
    PlayerConfig,
    PlayerInfrastructureError,
    PrivateEvaluator,
)
from crossword_engine.public_view import build_public_view

ANSWERS_AND_CLUES = [
    ("CRICKET", "A bat-and-ball sport played between two teams", "sports"),
    ("PLANET", "A large body orbiting a star", "current_affairs"),
    ("IDEAL", "A perfect standard or model", "entertainment"),
    ("ENERGY", "Capacity to do work", "current_affairs"),
    ("LORRY", "A truck in British English", "current_affairs"),
    ("CIRCLE", "A round shape with every point equally distant from its centre", "other"),
    ("RATER", "One who assigns a score", "entertainment"),
    ("PEOPLE", "Human beings collectively", "other"),
]
SMOKE_DATE = date(2025, 12, 1)


def make_puzzle():
    candidates = []
    for index, (answer, clue, topic) in enumerate(ANSWERS_AND_CLUES):
        url = f"https://example.test/player-smoke/{index}"
        candidates.append(
            CandidateAnswer(
                candidate_id=f"player-smoke-{index}",
                answer=answer,
                clue=clue,
                topic=topic,
                source=SourceMetadata(
                    title=f"Synthetic {topic} background {index}",
                    url=url,
                    published_date=SMOKE_DATE,
                ),
            )
        )
    return build_crossword(candidates, puzzle_id="player-smoke", news_date=SMOKE_DATE).puzzle


def make_corpus() -> DailyNewsCorpus:
    articles = []
    for index, topic in enumerate(("sports", "entertainment", "current_affairs", "other")):
        title = f"Synthetic {topic} background"
        body = (
            "This permitted synthetic fixture naturally mentions cricket, planet, ideal, energy, "
            "lorry, circle, rater, and people for retrieval testing."
        )
        url = f"https://example.test/player-corpus/{index}"
        articles.append(
            NewsArticle(
                article_id=f"player-corpus-{index}",
                title=title,
                url=url,
                publisher="Synthetic player smoke",
                published_at=datetime(2025, 12, 1, 12, tzinfo=UTC),
                news_date=SMOKE_DATE,
                topic=topic,
                body=body,
                source_kind="other",
                content_hash=content_digest(title, body, url),
            )
        )
    return DailyNewsCorpus(
        corpus_id="player-smoke-corpus",
        news_date=SMOKE_DATE,
        provider="synthetic-player-smoke",
        retrieved_at=datetime(2025, 12, 1, 13, tzinfo=UTC),
        articles=articles,
    )


def main() -> int:
    private = make_puzzle()
    corpus = make_corpus()
    public = build_public_view(private)
    player = FixedPersonaPlayer(PlayerConfig.from_env())
    results = []
    traces = []
    try:
        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
            run = player.play(
                public,
                filter_articles_for_persona(corpus, persona),
                persona,
                PrivateEvaluator(private),
            )
            traces.append(run.trace)
            results.append(
                {
                    "persona": persona,
                    "words_solved": run.trace.words_solved,
                    "attempts": len(run.trace.attempts),
                    "gave_up": run.trace.gave_up,
                    "tokens": run.token_report.__dict__,
                }
            )
    except PlayerInfrastructureError as error:
        print(f"incomplete smoke: {error}")
        return 1
    submission = SubmissionPuzzle(**private.model_dump(), plays=traces)
    print(json.dumps(results, indent=2))
    print("official-shape-valid:", len(submission.plays) == 3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
