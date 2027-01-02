"""Combined PIB/Newsonair ingestion and metadata-only manifest persistence."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from .news import DailyNewsCorpus, deduplicate_articles
from .news_cache import load_corpus_json, save_corpus_json
from .newsonair import NewsonairImporter, _rate_limited_fetcher
from .pib import PibImporter

logger = logging.getLogger(__name__)


class SourceIngestion:
    """Fetch the complete dated set from PIB and Newsonair, with one rate limiter."""

    def __init__(
        self,
        *,
        fetch_html: Callable[[str], str] | None = None,
        min_interval_seconds: float = 1.0,
    ) -> None:
        shared_fetcher = fetch_html or _rate_limited_fetcher(
            min_interval_seconds=min_interval_seconds, sleep=time.sleep
        )
        self.pib = PibImporter(fetch_html=shared_fetcher)
        self.newsonair = NewsonairImporter(
            fetch_html=shared_fetcher, min_interval_seconds=min_interval_seconds
        )

    def fetch_corpus(self, news_date: date) -> DailyNewsCorpus:
        pib_articles = [
            self.pib.fetch_article(
                url,
                expected_date=news_date,
            )
            for _, url in self.pib.discover_urls(news_date)
        ]
        current_affairs_seen = 0
        capped_pib_articles = []
        for article in pib_articles:
            if article.topic == "current_affairs":
                if current_affairs_seen >= 10:
                    continue
                current_affairs_seen += 1
            capped_pib_articles.append(article)
        newsonair_corpus = self.newsonair.fetch_corpus(news_date)
        articles = deduplicate_articles(capped_pib_articles + newsonair_corpus.articles)
        counts = Counter(article.topic for article in articles)
        logger.info(
            "news counts date=%s sports=%d entertainment=%d current_affairs=%d other=%d",
            news_date,
            counts["sports"],
            counts["entertainment"],
            counts["current_affairs"],
            counts["other"],
        )
        return DailyNewsCorpus(
            corpus_id=f"pib-newsonair-{news_date.isoformat()}",
            news_date=news_date,
            provider="pib.gov.in+newsonair.gov.in",
            retrieved_at=datetime.now(UTC),
            articles=articles,
        )


def write_url_manifest(path: Path, corpora: dict[date, DailyNewsCorpus]) -> None:
    """Persist only dates, titles, and URLs; article bodies never enter this file."""

    payload = {
        "dates": [
            {
                "date": news_date.isoformat(),
                "articles": [
                    {"title": article.title, "url": str(article.url)} for article in corpus.articles
                ],
            }
            for news_date, corpus in sorted(corpora.items())
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def topic_counts(corpus: DailyNewsCorpus) -> dict[str, int]:
    counts = Counter(article.topic for article in corpus.articles)
    return {
        topic: counts[topic]
        for topic in ("sports", "entertainment", "current_affairs", "other")
    }


def fetch_or_load_corpora(
    importer: SourceIngestion, dates: tuple[date, ...], cache_dir: Path
) -> dict[date, DailyNewsCorpus]:
    """Load date-keyed article caches and fetch only dates that are absent."""

    corpora: dict[date, DailyNewsCorpus] = {}
    for news_date in dates:
        path = cache_dir / f"{news_date.isoformat()}.json"
        if path.exists():
            corpus = load_corpus_json(path)
        else:
            corpus = importer.fetch_corpus(news_date)
            save_corpus_json(corpus, path)
        if corpus.news_date != news_date:
            raise ValueError(
                f"cached corpus date mismatch: expected {news_date}, got {corpus.news_date}"
            )
        corpora[news_date] = corpus
    return corpora
