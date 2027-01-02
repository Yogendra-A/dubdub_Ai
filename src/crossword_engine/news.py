"""Provider-independent news corpus contracts and deterministic helpers."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, HttpUrl, field_validator, model_validator

from .models import Persona, StrictModel, Topic

NewsSourceKind = Literal["api", "rss", "publisher", "government", "wikimedia", "other"]


class NewsArticle(StrictModel):
    """A complete, date-validated article retained in a local corpus."""

    article_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: HttpUrl
    publisher: str = Field(min_length=1)
    published_at: datetime
    news_date: date
    topic: Topic
    body: str = Field(min_length=1)
    source_kind: NewsSourceKind
    license_name: str | None = None
    attribution: str | None = None
    content_hash: str = Field(pattern=r"[0-9a-f]{64}")

    @field_validator("published_at")
    @classmethod
    def require_timezone_and_normalize(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("published_at must include a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def date_matches_timestamp(self) -> NewsArticle:
        if self.published_at.date() != self.news_date:
            raise ValueError("news_date must match the UTC date of published_at")
        return self


class DailyNewsCorpus(StrictModel):
    """The reproducible article set used for one news date."""

    corpus_id: str = Field(min_length=1)
    news_date: date
    provider: str = Field(min_length=1)
    retrieved_at: datetime
    articles: list[NewsArticle]

    @field_validator("retrieved_at")
    @classmethod
    def require_retrieval_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must include a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_articles(self) -> DailyNewsCorpus:
        ids = [article.article_id for article in self.articles]
        if len(ids) != len(set(ids)):
            raise ValueError("article_id values must be unique within a corpus")
        wrong_date = [
            article.article_id for article in self.articles if article.news_date != self.news_date
        ]
        if wrong_date:
            raise ValueError(f"articles do not match corpus news_date: {wrong_date}")
        return self


class PlayerArticle(StrictModel):
    """Article view exposed to a persona, with body access controlled by topic."""

    article_id: str
    title: str
    url: HttpUrl
    publisher: str
    published_at: datetime
    news_date: date
    topic: Topic
    body: str | None


class CorpusCompleteness(StrictModel):
    complete: bool
    article_count: int = Field(ge=0)
    topic_counts: dict[Topic, int]
    missing_topics: list[Topic]


class CorpusValidationError(ValueError):
    """Raised when a corpus cannot satisfy a required ingestion invariant."""


_TOPIC_KEYWORDS: dict[Topic, tuple[str, ...]] = {
    "sports": (
        "sport",
        "cricket",
        "football",
        "soccer",
        "tennis",
        "basketball",
        "rugby",
        "olympic",
        "athlete",
        "tournament",
        "match",
        "league",
        "goal",
    ),
    "entertainment": (
        "film",
        "movie",
        "cinema",
        "music",
        "album",
        "singer",
        "actor",
        "celebrity",
        "television",
        "tv",
        "streaming",
        "concert",
        "festival",
        "award",
    ),
    "current_affairs": (
        "politic",
        "election",
        "government",
        "president",
        "minister",
        "parliament",
        "business",
        "company",
        "market",
        "economy",
        "technology",
        "tech",
        "software",
        "artificial intelligence",
        "cybersecurity",
    ),
}

_SECTION_HINTS: dict[Topic, tuple[str, ...]] = {
    "sports": ("sport", "football", "cricket"),
    "entertainment": ("film", "music", "culture", "entertainment"),
    "current_affairs": ("politic", "business", "technology", "world", "news"),
}


def classify_topic(title: str, body: str = "", section_hint: str | None = None) -> Topic:
    """Classify an article using subject signals before incidental keywords.

    Government publishers often mention a ministry or a media channel in
    articles whose subject is actually sport or regulation.  Subject phrases
    therefore get a deterministic override; the broader keyword score remains
    the fallback for ordinary articles.
    """

    text = f"{title} {body}".casefold()
    hint = (section_hint or "").casefold()
    sports_subject = (
        r"\b(world|national|international|olympic)\s+(?:girmitiya\s+)?games\b|"
        r"\b(sport|sports|athlete|athletes|olympian|swimmer|football|cricket|"
        r"athletics|tournament|medal|sporting venues|national games|weightlifting|"
        r"cycling|cycle race|sundays on cycle)\b"
    )
    entertainment_subject = (
        r"\b(film|films|movie|cinema|music|singer|actor|actress|celebrity|"
        r"entertainment|concert|film festival|television series|award ceremony)\b"
    )
    regulation_subject = (
        r"\b(regulation|regulations|rules|policy|legislation|act|notification|"
        r"telecommunications|emission targets|carbon market|government scheme)\b"
    )
    if re.search(sports_subject, title.casefold()):
        return "sports"
    if re.search(entertainment_subject, title.casefold()) and not re.search(
        regulation_subject, title.casefold()
    ):
        return "entertainment"
    if re.search(regulation_subject, title.casefold()):
        return "current_affairs"
    scores: dict[Topic, int] = {topic: 0 for topic in _TOPIC_KEYWORDS}
    for topic, keywords in _TOPIC_KEYWORDS.items():
        scores[topic] += sum(
            len(re.findall(rf"\b{re.escape(keyword)}\b", text)) for keyword in keywords
        )
        scores[topic] += 2 * sum(keyword in hint for keyword in _SECTION_HINTS[topic])
    priority = ("sports", "entertainment", "current_affairs")
    best_topic = max(scores, key=lambda topic: (scores[topic], priority.index(topic)))
    return best_topic if scores[best_topic] else "other"


def content_digest(title: str, body: str, url: str) -> str:
    """Return a stable digest for duplicate detection and cache diagnostics."""

    payload = "\n".join((title.strip(), body.strip(), canonical_url(url)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_url(url: str | HttpUrl) -> str:
    """Normalize URL spelling without fetching or changing the publisher path."""

    parsed = urlsplit(str(url))
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise CorpusValidationError(f"invalid article URL: {url}")
    return urlunsplit(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), parsed.query, "")
    )


def deduplicate_articles(articles: list[NewsArticle]) -> list[NewsArticle]:
    """Keep the first article for each canonical URL and content digest."""

    unique: list[NewsArticle] = []
    seen_urls: set[str] = set()
    seen_digests: set[str] = set()
    for article in articles:
        normalized_url = canonical_url(article.url)
        if normalized_url in seen_urls or article.content_hash in seen_digests:
            continue
        seen_urls.add(normalized_url)
        seen_digests.add(article.content_hash)
        unique.append(article)
    return unique


def check_corpus_completeness(
    corpus: DailyNewsCorpus,
    *,
    min_articles_per_topic: int = 1,
) -> CorpusCompleteness:
    """Report whether the corpus has at least one article for each required persona topic."""

    if min_articles_per_topic < 1:
        raise ValueError("min_articles_per_topic must be at least one")
    required_topics: tuple[Topic, ...] = ("sports", "entertainment", "current_affairs")
    counts = {
        topic: sum(article.topic == topic for article in corpus.articles)
        for topic in required_topics
    }
    missing = [topic for topic in required_topics if counts[topic] < min_articles_per_topic]
    return CorpusCompleteness(
        complete=not missing,
        article_count=len(corpus.articles),
        topic_counts=counts,
        missing_topics=missing,
    )


def filter_articles_for_persona(corpus: DailyNewsCorpus, persona: Persona) -> list[PlayerArticle]:
    """Return full bodies only for topics that the persona may read in the assignment."""

    allowed_topic: Topic = {
        "sports_fan": "sports",
        "entertainment_fan": "entertainment",
        "current_affairs_fan": "current_affairs",
    }[persona]
    return [
        PlayerArticle(
            article_id=article.article_id,
            title=article.title,
            url=article.url,
            publisher=article.publisher,
            published_at=article.published_at,
            news_date=article.news_date,
            topic=article.topic,
            body=article.body if article.topic == allowed_topic else None,
        )
        for article in corpus.articles
    ]
