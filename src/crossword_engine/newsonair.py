"""Rate-limited Newsonair archive discovery and full-article ingestion."""

from __future__ import annotations

import hashlib
import re
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from .models import Topic
from .news import DailyNewsCorpus, NewsArticle, content_digest

NEWSONAIR_ROOT = "https://newsonair.gov.in/"
NEWSONAIR_PUBLISHER = "News On AIR"
_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "param", "source", "track", "wbr",
}


class NewsOnAirFetchError(RuntimeError):
    """Raised when a Newsonair page is blocked, incomplete, or date-invalid."""


class _ArchiveRecord:
    def __init__(self) -> None:
        self.url = ""
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.published_at: datetime | None = None

    @property
    def title(self) -> str:
        return " ".join(self.title_parts).strip()


class _ArchiveParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.root_depth: int | None = None
        self.current: _ArchiveRecord | None = None
        self.capture_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _VOID_TAGS:
            return
        self.depth += 1
        attributes = dict(attrs)
        element_id = attributes.get("id", "")
        if self.current is None and (tag == "article" or element_id.startswith("post-")):
            self.current = _ArchiveRecord()
            self.root_depth = self.depth
        if self.current is None:
            return
        if tag == "a" and not self.current.url:
            href = attributes.get("href", "")
            if href and "newsonair.gov.in" in urlparse(urljoin(NEWSONAIR_ROOT, href)).netloc:
                self.current.url = urljoin(NEWSONAIR_ROOT, href)
        if tag in {"h2", "h3", "h4"}:
            self.capture_title = True
        if tag == "time" and attributes.get("datetime"):
            self.current.published_at = _parse_datetime(attributes["datetime"])

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        if self.current is not None and tag in {"h2", "h3", "h4"}:
            self.capture_title = False
        if self.current is not None and self.root_depth == self.depth:
            if self.current.url and self.current.title and self.current.published_at is None:
                self.current.published_at = _parse_datetime(" ".join(self.current.text_parts))
            self._finish()
        self.depth = max(0, self.depth - 1)

    def handle_data(self, data: str) -> None:
        text = _clean_text(data)
        if self.current is None or not text:
            return
        self.current.text_parts.append(text)
        if self.capture_title:
            self.current.title_parts.append(text)

    def _finish(self) -> None:
        if self.current is not None:
            _ARCHIVE_RECORDS.append(self.current)
        self.current = None
        self.root_depth = None
        self.capture_title = False


class _DetailParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.body_depth: int | None = None
        self.article_depth: int | None = None
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []
        self.date_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _VOID_TAGS:
            return
        self.depth += 1
        attributes = dict(attrs)
        if tag == "h1":
            self._capture_title = True
        if tag == "time":
            self._capture_date = True
            if attributes.get("datetime"):
                self.date_parts.append(attributes["datetime"])
        classes = attributes.get("class", "")
        element_id = attributes.get("id", "")
        if tag == "article":
            self.article_depth = self.depth
        if any(
            marker in f"{classes} {element_id}".casefold()
            for marker in (
                "entry-content",
                "post-content",
                "single-post-content",
                "td-post-content",
            )
        ):
            self.body_depth = self.depth

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        if tag == "h1":
            self._capture_title = False
        if tag == "time":
            self._capture_date = False
        if self.body_depth == self.depth:
            self.body_depth = None
        if self.article_depth == self.depth:
            self.article_depth = None
        self.depth = max(0, self.depth - 1)

    def handle_data(self, data: str) -> None:
        text = _clean_text(data)
        if not text:
            return
        if getattr(self, "_capture_title", False):
            self.title_parts.append(text)
        if getattr(self, "_capture_date", False):
            self.date_parts.append(text)
        if self.body_depth is not None or self.article_depth is not None:
            self.body_parts.append(text)


_ARCHIVE_RECORDS: list[_ArchiveRecord] = []


class NewsonairImporter:
    """Discover and fetch all dated sports and entertainment articles."""

    def __init__(
        self,
        *,
        fetch_html: Callable[[str], str] | None = None,
        min_interval_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        max_archive_pages: int = 100,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must not be negative")
        self._fetch_html = fetch_html or _rate_limited_fetcher(
            min_interval_seconds=min_interval_seconds, sleep=sleep
        )
        self.max_archive_pages = max_archive_pages

    def discover_urls(self, news_date: date, topic: Topic) -> list[tuple[str, str]]:
        if topic not in {"sports", "entertainment"}:
            raise ValueError("Newsonair supports sports and entertainment only")
        records: list[_ArchiveRecord] = []
        for page_number in range(1, self.max_archive_pages + 1):
            path = (
                f"category/{topic}/"
                if page_number == 1
                else f"category/{topic}/page/{page_number}/"
            )
            try:
                page_records = _parse_archive(self._fetch_html(urljoin(NEWSONAIR_ROOT, path)))
            except NewsOnAirFetchError as error:
                if "HTTP 404" in str(error):
                    break
                raise
            if not page_records:
                break
            records.extend(page_records)
            dated = [item.published_at.date() for item in page_records if item.published_at]
            if dated and min(dated) < news_date:
                break
        return [
            (item.title, item.url)
            for item in records
            if item.published_at is not None and item.published_at.date() == news_date
        ]

    def fetch_corpus(
        self,
        news_date: date,
        topics: tuple[Topic, ...] = ("sports", "entertainment"),
    ) -> DailyNewsCorpus:
        articles: list[NewsArticle] = []
        seen_urls: set[str] = set()
        for topic in topics:
            for _, url in self.discover_urls(news_date, topic):
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                articles.append(self.fetch_article(url, expected_date=news_date, topic=topic))
        return DailyNewsCorpus(
            corpus_id=f"newsonair-{news_date.isoformat()}",
            news_date=news_date,
            provider="newsonair.gov.in",
            retrieved_at=datetime.now(UTC),
            articles=articles,
        )

    def fetch_article(self, url: str, *, expected_date: date, topic: Topic) -> NewsArticle:
        if urlparse(url).netloc.casefold() not in {"newsonair.gov.in", "www.newsonair.gov.in"}:
            raise NewsOnAirFetchError("only newsonair.gov.in URLs are accepted")
        parser = _parse_detail(self._fetch_html(url))
        title = " ".join(parser.title_parts).strip()
        body = " ".join(parser.body_parts).strip()
        published = _parse_datetime(" ".join(parser.date_parts))
        if not title or not body or published is None:
            raise NewsOnAirFetchError(f"Newsonair page did not contain a complete article: {url}")
        if published.date() != expected_date:
            raise NewsOnAirFetchError(
                f"publication date mismatch: expected {expected_date}, got {published.date()}"
            )
        article_id = "newsonair-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return NewsArticle(
            article_id=article_id,
            title=title,
            url=url,
            publisher=NEWSONAIR_PUBLISHER,
            published_at=published,
            news_date=expected_date,
            topic=topic,
            body=body,
            source_kind="publisher",
            attribution=NEWSONAIR_PUBLISHER,
            content_hash=content_digest(title, body, url),
        )


def _parse_archive(html: str) -> list[_ArchiveRecord]:
    global _ARCHIVE_RECORDS
    _ARCHIVE_RECORDS = []
    parser = _ArchiveParser()
    parser.feed(html)
    return list(_ARCHIVE_RECORDS)


def _parse_detail(html: str) -> _DetailParser:
    parser = _DetailParser()
    parser.feed(html)
    return parser


def _clean_text(value: str) -> str:
    return " ".join(unescape(value).split())


def _parse_datetime(value: str) -> datetime | None:
    text = _clean_text(value)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        pass
    match = re.search(
        r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}(?:\s+\d{1,2}:\d{2}\s*(?:AM|PM))?)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group(1)
    for pattern in ("%B %d, %Y %I:%M %p", "%B %d, %Y"):
        try:
            return datetime.strptime(value.title(), pattern).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _rate_limited_fetcher(
    *, min_interval_seconds: float, sleep: Callable[[float], None]
) -> Callable[[str], str]:
    last_request = [0.0]

    def fetch(url: str) -> str:
        wait = min_interval_seconds - (time.monotonic() - last_request[0])
        if last_request[0] and wait > 0:
            sleep(wait)
        request = urllib.request.Request(url, headers={"User-Agent": "dubdub-crossword-engine/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=30.0) as response:
                if response.status == 429:
                    raise NewsOnAirFetchError(f"Newsonair rate limit response for {url}")
                if response.status != 200:
                    raise NewsOnAirFetchError(f"Newsonair returned HTTP {response.status}: {url}")
                body = response.read().decode("utf-8", errors="replace")
        except NewsOnAirFetchError:
            raise
        except (OSError, ValueError) as error:
            raise NewsOnAirFetchError(
                f"Newsonair request failed: {type(error).__name__}: {url}"
            ) from error
        last_request[0] = time.monotonic()
        return body

    return fetch
