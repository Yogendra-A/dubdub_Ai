"""Fetch the five configured training dates and run all five rounds."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.news_ingestion import (
    SourceIngestion,
    fetch_or_load_corpora,
    write_url_manifest,
)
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
    parser.add_argument("final_dates", nargs=3, type=date.fromisoformat, metavar="FINAL_DATE")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dataset = DatasetManifest.load(args.dataset_manifest)
    importer = SourceIngestion()
    all_dates = tuple(dataset.training_dates) + tuple(args.final_dates)
    corpora = fetch_or_load_corpora(importer, all_dates, args.corpus_cache)
    write_url_manifest(args.url_manifest, corpora)

    experiment = ExperimentConfig(
        tuple(dataset.training_dates),
        tuple(args.final_dates),
        args.output,
        dataset.development_date,
    )
    creator_config = CreatorConfig.from_env()
    player_config = PlayerConfig.from_env()
    runner = TrainingRunner(
        experiment,
        corpus_loader=corpora.__getitem__,
        creator_factory=lambda policy: Creator(config=creator_config, adaptive_policy=policy),
        player_factory=lambda: FixedPersonaPlayer(player_config),
    )
    policy = runner.train()
    summaries = runner.evaluate()
    print(
        json.dumps(
            {
                "completed_rounds": policy.round_number,
                "url_manifest": str(args.url_manifest),
                "evaluation": {
                    label: summary.model_dump(mode="json") for label, summary in summaries.items()
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
