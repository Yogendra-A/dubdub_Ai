"""Fetch a date-validated PIB corpus into a local, ignored JSON cache."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from crossword_engine.news_cache import save_corpus_json
from crossword_engine.pib import PibImporter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("urls", nargs="+", help="official pib.gov.in release URLs")
    args = parser.parse_args()
    corpus = PibImporter().fetch_corpus(args.date, args.urls)
    save_corpus_json(corpus, args.output)
    print(f"saved {len(corpus.articles)} PIB articles for {corpus.news_date} to {args.output}")
    for article in corpus.articles:
        print(f"{article.article_id}: {article.topic}: {article.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
