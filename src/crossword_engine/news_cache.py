"""Local JSON corpus loading and retention-aware caching."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .news import DailyNewsCorpus


class CorpusCacheError(RuntimeError):
    """Base class for local corpus cache failures."""


class CorpusCacheMiss(CorpusCacheError):
    """Raised when a requested corpus is not present."""


class CorpusCacheExpired(CorpusCacheError):
    """Raised when a requested corpus is past its configured retention time."""


def load_corpus_json(path: Path) -> DailyNewsCorpus:
    """Load and validate a corpus JSON file."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return DailyNewsCorpus.model_validate(payload)
    except FileNotFoundError as exc:
        raise CorpusCacheMiss(f"corpus file not found: {path}") from exc
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        raise CorpusCacheError(f"invalid corpus file {path}: {exc}") from exc


def save_corpus_json(corpus: DailyNewsCorpus, path: Path) -> None:
    """Write a validated corpus as readable JSON, creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(corpus.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


class CorpusCache:
    """A small date-keyed JSON cache with explicit retention."""

    def __init__(self, directory: Path, retention_days: int = 30) -> None:
        if retention_days < 1:
            raise ValueError("retention_days must be at least one")
        self.directory = directory
        self.retention_days = retention_days

    def path_for(self, news_date: date) -> Path:
        return self.directory / f"{news_date.isoformat()}.json"

    def save(self, corpus: DailyNewsCorpus, now: datetime | None = None) -> Path:
        if corpus.articles and corpus.news_date != corpus.articles[0].news_date:
            raise CorpusCacheError("corpus contains an article from a different date")
        saved_at = _utc(now or datetime.now(UTC))
        payload = {
            "saved_at": saved_at.isoformat(),
            "expires_at": (saved_at + timedelta(days=self.retention_days)).isoformat(),
            "corpus": corpus.model_dump(mode="json"),
        }
        path = self.path_for(corpus.news_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(f"{path.suffix}.tmp")
        temporary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
        return path

    def load(self, news_date: date, now: datetime | None = None) -> DailyNewsCorpus:
        path = self.path_for(news_date)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            expires_at = _utc(datetime.fromisoformat(payload["expires_at"]))
            if expires_at <= _utc(now or datetime.now(UTC)):
                raise CorpusCacheExpired(f"corpus cache expired: {path}")
            corpus = DailyNewsCorpus.model_validate(payload["corpus"])
            if corpus.news_date != news_date:
                raise CorpusCacheError(f"cache filename/date mismatch: {path}")
            return corpus
        except FileNotFoundError as exc:
            raise CorpusCacheMiss(f"corpus file not found: {path}") from exc
        except CorpusCacheError:
            raise
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise CorpusCacheError(f"invalid corpus cache {path}: {exc}") from exc


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("cache timestamps must include a timezone")
    return value.astimezone(UTC)
