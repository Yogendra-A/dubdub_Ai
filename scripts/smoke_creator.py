"""One opt-in authenticated creator smoke test using synthetic news only."""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime

from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.news import DailyNewsCorpus, NewsArticle, content_digest

ANSWERS = "TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER".split()


def synthetic_corpus() -> DailyNewsCorpus:
    articles = []
    for index, answer in enumerate(ANSWERS):
        title = f"{answer} headline report"
        body = (
            f"The {answer.lower()} story was reported in this synthetic fixture. "
            "A distinct event detail describes the outcome."
        )
        url = f"https://example.test/creator-smoke/{index}"
        articles.append(
            NewsArticle(
                article_id=f"creator-smoke-{index}",
                title=title,
                url=url,
                publisher="Synthetic smoke fixture",
                published_at=datetime(2025, 11, 10, 12, tzinfo=UTC),
                news_date=date(2025, 11, 10),
                topic="sports"
                if index < 2
                else "entertainment"
                if index < 4
                else "current_affairs",
                body=body,
                source_kind="other",
                content_hash=content_digest(title, body, url),
            )
        )
    return DailyNewsCorpus(
        corpus_id="creator-smoke",
        news_date=date(2025, 11, 10),
        provider="synthetic-smoke",
        retrieved_at=datetime(2025, 11, 10, 13, tzinfo=UTC),
        articles=articles,
    )


def main() -> int:
    result = Creator(config=CreatorConfig.from_env()).create(
        synthetic_corpus(), puzzle_id="creator-smoke"
    )
    print("private grid:")
    print("\n".join(result.private_puzzle.grid))
    print("clues:")
    for word in result.private_puzzle.words:
        print(f"{word.id}: {word.clue}")
    print("token report:", result.diagnostics.tokens.model_dump())
    print("public fields:", sorted(result.public_puzzle.model_dump()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
