"""Small standard-library importer for English PIB press releases."""

from __future__ import annotations

import re
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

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
        fetch_html: Callable[[str], str] | None = None,
    ):
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self._fetch_html = fetch_html

    def discover_urls(self, news_date: date) -> list[tuple[str, str]]:
        """Return all English PIB release links listed for one date."""

        url = (
            "https://www.pib.gov.in/AllReleasem.aspx?lang=1&reg=1&"
            f"day={news_date.day}&month={news_date.month}&year={news_date.year}"
        )
        parser = _ReleaseIndexParser()
        parser.feed(self._download(url))
        return parser.records

    def fetch_article(
        self, url: str, *, expected_date: date, topic: Topic | None = None
    ) -> NewsArticle:
        parsed = urlparse(url)
        if parsed.netloc.casefold() not in {"www.pib.gov.in", "pib.gov.in"}:
            raise PibFetchError("only pib.gov.in URLs are accepted")
        html = self._download(url)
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

    def _download(self, url: str) -> str:
        if self._fetch_html is not None:
            return self._fetch_html(url)
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                if response.status == 429:
                    raise PibFetchError(f"PIB rate limit response for {url}")
                if response.status != 200:
                    raise PibFetchError(f"PIB returned HTTP {response.status}")
                return response.read().decode("utf-8", errors="replace")
        except PibFetchError:
            raise
        except (OSError, ValueError) as error:
            raise PibFetchError(f"PIB request failed: {type(error).__name__}") from error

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


class _ReleaseIndexParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.records: list[tuple[str, str]] = []
        self._href = ""
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href", "")
        if "PressReleasePage.aspx?PRID=" in href:
            self._href = urljoin("https://www.pib.gov.in/", href)
            self._parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href:
            title = " ".join(self._parts).strip()
            self.records.append((title, self._href))
            self._href = ""
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._href:
            self._parts.append(" ".join(unescape(data).split()))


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
