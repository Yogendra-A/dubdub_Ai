from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from crossword_engine.news import (
    DailyNewsCorpus,
    NewsArticle,
    check_corpus_completeness,
    classify_topic,
    content_digest,
    deduplicate_articles,
    filter_articles_for_persona,
)
from crossword_engine.news_cache import (
    CorpusCache,
    CorpusCacheExpired,
    load_corpus_json,
    save_corpus_json,
)

DEVELOPMENT_DATE = date(2025, 11, 10)


def make_article(article_id: str, topic: str, url: str | None = None) -> NewsArticle:
    title = f"{topic} development {article_id}"
    body = f"Synthetic fixture body for {topic} on the development date."
    return NewsArticle(
        article_id=article_id,
        title=title,
        url=url or f"https://example.test/{article_id}",
        publisher="Synthetic fixture only",
        published_at=datetime(2025, 11, 10, 12, tzinfo=UTC),
        news_date=DEVELOPMENT_DATE,
        topic=topic,
        body=body,
        source_kind="other",
        license_name="Synthetic test fixture",
        attribution="Tests only",
        content_hash=content_digest(title, body, url or f"https://example.test/{article_id}"),
    )


@pytest.fixture
def corpus() -> DailyNewsCorpus:
    return DailyNewsCorpus(
        corpus_id="fixture-2025-11-10",
        news_date=DEVELOPMENT_DATE,
        provider="synthetic-fixture",
        retrieved_at=datetime(2025, 11, 10, 13, tzinfo=UTC),
        articles=[
            make_article("sports-1", "sports"),
            make_article("entertainment-1", "entertainment"),
            make_article("affairs-1", "current_affairs"),
            make_article("other-1", "other"),
        ],
    )


def test_news_article_requires_timezone_and_matching_news_date() -> None:
    article = make_article("valid", "sports")
    assert article.published_at.tzinfo is not None
    payload = article.model_dump()
    payload["news_date"] = date(2025, 11, 11)
    with pytest.raises(ValidationError, match="news_date"):
        NewsArticle.model_validate(payload)


def test_invalid_url_is_rejected() -> None:
    with pytest.raises((ValidationError, ValueError)):
        make_article("bad-url", "sports", "not-a-url")


def test_topic_classifier_is_deterministic_and_category_aware() -> None:
    assert classify_topic("Cricket team wins the final", section_hint="sport") == "sports"
    assert classify_topic("Actor announces a new film", section_hint="film") == "entertainment"
    assert (
        classify_topic("Government announces technology policy", section_hint="politics")
        == "current_affairs"
    )
    assert classify_topic("A quiet local story") == "other"


def test_topic_classifier_prioritizes_article_subject_over_incidental_terms() -> None:
    assert (
        classify_topic(
            "World Girmitiya Games 2027",
            "Athletes from 12 countries are competing in football and swimming.",
            section_hint="Ministry of External Affairs",
        )
        == "sports"
    )
    assert (
        classify_topic(
            "National Games preparations reviewed by Union Sports Minister",
            "The meeting covered venues, athletes and sporting arrangements.",
        )
        == "sports"
    )
    assert (
        classify_topic(
            "Telecommunications (Television, Radio and Associated Services) Rules 2026",
            "The government notified regulations administered by the ministry.",
        )
        == "current_affairs"
    )


def test_television_regulation_is_not_entertainment() -> None:
    assert classify_topic("Government notifies television service regulations") == "current_affairs"


def test_deduplication_keeps_first_url_and_digest() -> None:
    first = make_article("first", "sports", "https://example.test/story/")
    duplicate_url = first.model_copy(update={"article_id": "second"})
    duplicate_content = make_article("third", "sports", "https://example.test/other")
    duplicate_content = duplicate_content.model_copy(update={"content_hash": first.content_hash})
    result = deduplicate_articles([first, duplicate_url, duplicate_content])
    assert [article.article_id for article in result] == ["first"]


def test_completeness_reports_missing_topics(corpus: DailyNewsCorpus) -> None:
    complete = check_corpus_completeness(corpus)
    assert complete.complete is True
    reduced = corpus.model_copy(update={"articles": corpus.articles[:2]})
    result = check_corpus_completeness(reduced)
    assert result.complete is False
    assert result.missing_topics == ["current_affairs"]


def test_persona_filter_exposes_only_permitted_full_bodies(corpus: DailyNewsCorpus) -> None:
    sports_view = filter_articles_for_persona(corpus, "sports_fan")
    bodies = {article.topic: article.body for article in sports_view}
    assert bodies["sports"] is not None
    assert bodies["entertainment"] is None
    assert bodies["current_affairs"] is None
    assert bodies["other"] is None


def test_json_loader_and_retention_cache_round_trip(tmp_path, corpus: DailyNewsCorpus) -> None:
    json_path = tmp_path / "corpus.json"
    save_corpus_json(corpus, json_path)
    assert load_corpus_json(json_path).corpus_id == corpus.corpus_id

    cache = CorpusCache(tmp_path / "cache", retention_days=2)
    cache_path = cache.save(corpus, now=datetime(2025, 11, 10, 14, tzinfo=UTC))
    assert cache_path.exists()
    loaded = cache.load(DEVELOPMENT_DATE, now=datetime(2025, 11, 11, tzinfo=UTC))
    assert loaded.corpus_id == corpus.corpus_id
    with pytest.raises(CorpusCacheExpired):
        cache.load(DEVELOPMENT_DATE, now=datetime(2025, 11, 13, tzinfo=UTC))


def test_cache_rejects_naive_save_timestamp(tmp_path, corpus: DailyNewsCorpus) -> None:
    with pytest.raises(ValueError, match="timezone"):
        CorpusCache(tmp_path).save(corpus, now=datetime(2025, 11, 10))
