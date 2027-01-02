"""Audit and materialize subject-corrected local news corpora."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from crossword_engine.news import classify_topic  # noqa: E402
from crossword_engine.news_cache import load_corpus_json, save_corpus_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/experiment_config.v1.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--output", type=Path, default=Path("runs/submission-compliance"))
    args = parser.parse_args()
    frozen = json.loads(args.config.read_text(encoding="utf-8"))
    dates = _dates(frozen)
    audit: dict[str, object] = {"source_dir": str(args.corpus_dir), "dates": {}, "changes": []}
    corrected_dir = args.output / "corrected_corpora"
    for news_date in dates:
        source = args.corpus_dir / f"{news_date.isoformat()}.json"
        if not source.is_file():
            continue
        corpus = load_corpus_json(source)
        corrected = []
        for article in corpus.articles:
            topic = classify_topic(article.title, article.body)
            corrected.append(article.model_copy(update={"topic": topic}))
            if article.topic != topic:
                change = {
                    "date": news_date.isoformat(),
                    "article_id": article.article_id,
                    "title": article.title,
                    "original_topic": article.topic,
                    "corrected_topic": topic,
                    "reason": _reason(article.title, topic),
                }
                audit["changes"].append(change)
        corrected_corpus = corpus.model_copy(update={"articles": corrected})
        save_corpus_json(corrected_corpus, corrected_dir / source.name)
        audit["dates"][news_date.isoformat()] = {
            "article_count": len(corpus.articles),
            "original_topics": _counts(corpus.articles),
            "corrected_topics": _counts(corrected),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "topic_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"changes": len(audit["changes"]), "output": str(args.output)}))
    return 0


def _dates(config: dict) -> list[date]:
    values = (
        config["dates"]["development"] + config["dates"]["training"] + config["dates"]["heldout"]
    )
    return list(dict.fromkeys(date.fromisoformat(value) for value in values))


def _counts(articles) -> dict[str, int]:
    counts = {topic: 0 for topic in ("sports", "entertainment", "current_affairs", "other")}
    for article in articles:
        counts[article.topic] += 1
    return counts


def _reason(title: str, topic: str) -> str:
    if topic == "sports":
        return "title identifies a sports competition, athlete or sporting preparation"
    if topic == "entertainment":
        return "title identifies film, music, celebrity or entertainment-event subject matter"
    if topic == "current_affairs":
        return "title identifies government regulation, policy, technology, politics or business"
    return f"subject-based classifier selected {topic}"


if __name__ == "__main__":
    raise SystemExit(main())
