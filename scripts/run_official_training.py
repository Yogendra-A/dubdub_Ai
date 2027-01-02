"""Run the frozen five-round real-news training experiment only."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from crossword_engine.config import LLMConfig
from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.news_cache import load_corpus_json
from crossword_engine.player import FixedPersonaPlayer, PlayerConfig
from crossword_engine.training import ExperimentConfig, TrainingRunner


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/experiment_config.v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    frozen = json.loads(args.config.read_text(encoding="utf-8"))
    training_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["training"])
    heldout_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["heldout"])
    development_date = date.fromisoformat(frozen["dates"]["development"][0])
    generation = frozen["creator"]["generation"]
    llm = LLMConfig(
        provider=frozen["creator"]["provider"],
        model=frozen["creator"]["model"],
        max_output_tokens=512,
        max_retries=2,
    )
    creator_config = CreatorConfig(
        llm_config=llm,
        extraction_batch_size=generation["extraction_batch_size"],
        max_candidates=generation["max_candidates"],
        clue_directness=generation["clue_directness"],
        max_clue_retries=generation["max_clue_retries"],
    )
    player_config = PlayerConfig.from_env()
    experiment = ExperimentConfig(
        training_dates,
        heldout_dates,
        args.output,
        development_date=development_date,
    )
    runner = TrainingRunner(
        experiment,
        corpus_loader=lambda news_date: load_corpus_json(
            args.corpus_dir / f"{news_date.isoformat()}.json"
        ),
        creator_factory=lambda policy: Creator(config=creator_config, adaptive_policy=policy),
        player_factory=lambda: FixedPersonaPlayer(player_config),
    )
    policy = runner.resume() if args.resume else runner.train()
    print(
        json.dumps(
            {
                "completed_rounds": policy.round_number,
                "global_difficulty": policy.global_difficulty,
                "clue_directness": policy.clue_directness,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
