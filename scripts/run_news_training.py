"""Fetch the five configured training dates and run all five rounds."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.news_cache import load_corpus_json, save_corpus_json
from crossword_engine.news_ingestion import SourceIngestion, write_url_manifest
from crossword_engine.player import FixedPersonaPlayer, PlayerConfig
from crossword_engine.training import DatasetManifest, ExperimentConfig, TrainingRunner


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch PIB/Newsonair corpora and run exactly five training rounds."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=Path("config/dataset_manifest.json")
    )
    parser.add_argument(
        "--url-manifest", type=Path, default=Path("config/news_url_manifest.json")
    )
    parser.add_argument("--corpus-cache", type=Path, default=Path("data/cache/news"))
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dataset = DatasetManifest.load(args.dataset_manifest)
    importer = SourceIngestion()
    corpora = {}
    for news_date in dataset.training_dates:
        corpus = importer.fetch_corpus(news_date)
        corpora[news_date] = corpus
        save_corpus_json(corpus, args.corpus_cache / f"{news_date.isoformat()}.json")
    write_url_manifest(args.url_manifest, corpora)

    experiment = ExperimentConfig(
        tuple(dataset.training_dates),
        tuple(dataset.heldout_dates),
        args.output,
        dataset.development_date,
    )
    creator_config = CreatorConfig.from_env()
    player_config = PlayerConfig.from_env()
    runner = TrainingRunner(
        experiment,
        corpus_loader=lambda news_date: load_corpus_json(
            args.corpus_cache / f"{news_date.isoformat()}.json"
        ),
        creator_factory=lambda policy: Creator(config=creator_config, adaptive_policy=policy),
        player_factory=lambda: FixedPersonaPlayer(player_config),
    )
    policy = runner.train()
    print(
        json.dumps(
            {
                "completed_rounds": policy.round_number,
                "url_manifest": str(args.url_manifest),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
