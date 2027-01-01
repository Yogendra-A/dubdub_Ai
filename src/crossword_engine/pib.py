"""Small standard-library importer for English PIB press releases."""

from __future__ import annotations

import re
import urllib.request
from datetime import UTC, date, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlparse

from .models import Topic
from .news import DailyNewsCorpus, NewsArticle, classify_topic, content_digest

PIB_PUBLISHER = "Press Information Bureau, Government of India"
PIB_LICENSE = "PIB Copyright Policy - free reproduction with attribution"


class PibFetchError(RuntimeError):
    """Raised when a PIB release cannot be fetched or parsed safely."""


class _ReleaseParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.title: list[str] = []
        self.published: list[str] = []
        self.body: list[str] = []
        self.ministry: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        self.stack.append((tag, dict(attrs)))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data: str) -> None:
        text = " ".join(unescape(data).split())
        if not text:
            return
        ids = {attrs.get("id", "") for _, attrs in self.stack}
        classes = " ".join(attrs.get("class", "") for _, attrs in self.stack)
        if any(identifier.endswith("Titleh2") for identifier in ids):
            self.title.append(text)
        elif any(identifier.endswith("PrDateTime") for identifier in ids):
            self.published.append(text)
        elif any(identifier.endswith("MinistryName") for identifier in ids):
            self.ministry.append(text)
        elif "pibReleaseBody" in ids:
            self.body.append(text)
        elif "font-size:16px" in classes or any(
            "font-size:16px" in attrs.get("style", "") for _, attrs in self.stack
        ):
            self.body.append(text)


class PibImporter:
    """Fetch and validate one or more PIB release pages into a daily corpus."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        user_agent: str = "dubdub-crossword-engine/0.1",
    ):
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent

    def fetch_article(
        self, url: str, *, expected_date: date, topic: Topic | None = None
    ) -> NewsArticle:
        parsed = urlparse(url)
        if parsed.netloc.casefold() not in {"www.pib.gov.in", "pib.gov.in"}:
            raise PibFetchError("only pib.gov.in URLs are accepted")
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                if response.status != 200:
                    raise PibFetchError(f"PIB returned HTTP {response.status}")
                html = response.read().decode("utf-8", errors="replace")
        except (OSError, ValueError) as error:
            raise PibFetchError(f"PIB request failed: {type(error).__name__}") from error
        parser = _ReleaseParser()
        parser.feed(html)
        title = _clean_join(parser.title) or _title_from_html(html)
        published = _parse_posted_date(_clean_join(parser.published)) or _parse_posted_date(
            re.sub(r"<[^>]+>", " ", html)
        )
        body = _clean_join(parser.body)
        ministry = _clean_join(parser.ministry)
        if not title or not published or not body:
            raise PibFetchError(f"PIB page did not contain a complete English release: {url}")
        if published.date() != expected_date:
            raise PibFetchError(
                f"publication date mismatch: expected {expected_date}, got {published.date()}"
            )
        selected_topic = topic or classify_topic(title, body, ministry)
        return NewsArticle(
            article_id=_release_id(url),
            title=title,
            url=url,
            publisher=PIB_PUBLISHER,
            published_at=published,
            news_date=expected_date,
            topic=selected_topic,
            body=body,
            source_kind="government",
            license_name=PIB_LICENSE,
            attribution=PIB_PUBLISHER,
            content_hash=content_digest(title, body, url),
        )

    def fetch_corpus(
        self, news_date: date, urls: list[str], *, corpus_id: str | None = None
    ) -> DailyNewsCorpus:
        articles = [self.fetch_article(url, expected_date=news_date) for url in urls]
        if len({article.article_id for article in articles}) != len(articles):
            raise PibFetchError("duplicate PIB release IDs")
        return DailyNewsCorpus(
            corpus_id=corpus_id or f"pib-{news_date.isoformat()}",
            news_date=news_date,
            provider="pib.gov.in",
            retrieved_at=datetime.now(UTC),
            articles=articles,
        )


def _parse_posted_date(value: str) -> datetime | None:
    match = re.search(r"Posted On:\s*(\d{2} [A-Z]{3} \d{4} \d{1,2}:\d{2}[AP]M)", value)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%d %b %Y %I:%M%p").replace(tzinfo=UTC)


def _title_from_html(html: str) -> str:
    match = re.search(
        r'<h1[^>]+id=["\']Titleh2["\'][^>]*>(.*?)</h1>', html, re.IGNORECASE | re.DOTALL
    )
    if not match:
        return ""
    return _clean_join(re.sub(r"<[^>]+>", " ", match.group(1)).split())


def _release_id(url: str) -> str:
    match = re.search(r"PRID=(\d+)", url, re.I)
    return f"pib-{match.group(1)}" if match else f"pib-{abs(hash(url))}"


def _clean_join(parts: list[str]) -> str:
    return " ".join(dict.fromkeys(part for part in parts if part)).strip()
