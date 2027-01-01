"""Run the frozen paired held-out evaluation without touching training artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crossword_engine.config import LLMConfig
from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.news_cache import load_corpus_json
from crossword_engine.player import DeterministicRetrievalPlayer
from crossword_engine.training import ExperimentConfig, TrainingRunner


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/experiment_config.v1.json"))
    parser.add_argument(
        "--training-run", type=Path, default=Path("runs/official-training-2027-01-02-v2")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/official-evaluation-2027-01-02"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/real"))
    args = parser.parse_args()

    load_dotenv()
    frozen = json.loads(args.config.read_text(encoding="utf-8"))
    evaluation_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["heldout"])
    training_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["training"])
    development_date = date.fromisoformat(frozen["dates"]["development"][0])
    _verify_inputs(args, evaluation_dates, training_dates)

    args.output.mkdir(parents=True, exist_ok=True)
    policy_dir = args.output / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        args.training_run / "policies" / "initial_frozen.json", policy_dir / "initial.json"
    )
    shutil.copyfile(
        args.training_run / "policies" / "learned_frozen.json", policy_dir / "learned.json"
    )
    (args.output / "evaluation_input.json").write_text(
        json.dumps(
            {
                "config_sha256": _sha256(args.config),
                "training_run": str(args.training_run),
                "evaluation_dates": [item.isoformat() for item in evaluation_dates],
                "player": frozen["player"],
                "creator": frozen["creator"],
                "learning_updates": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    generation = frozen["creator"]["generation"]
    creator_config = CreatorConfig(
        llm_config=LLMConfig(
            provider=frozen["creator"]["provider"],
            model=frozen["creator"]["model"],
            max_output_tokens=512,
            max_retries=2,
        ),
        extraction_batch_size=generation["extraction_batch_size"],
        max_candidates=generation["max_candidates"],
        clue_directness=generation["clue_directness"],
        max_clue_retries=generation["max_clue_retries"],
    )
    experiment = ExperimentConfig(
        training_dates,
        evaluation_dates,
        args.output,
        development_date=development_date,
    )
    runner = TrainingRunner(
        experiment,
        corpus_loader=lambda news_date: load_corpus_json(
            args.corpus_dir / f"{news_date.isoformat()}.json"
        ),
        creator_factory=lambda policy: Creator(config=creator_config, adaptive_policy=policy),
        player_factory=DeterministicRetrievalPlayer,
    )
    summaries = runner.evaluate()
    _copy_submissions(args.output, Path("final_submissions"), "learned")
    _copy_submissions(args.output, Path("evaluation_artifacts/baseline_submissions"), "baseline")
    print(
        json.dumps({label: summary.model_dump(mode="json") for label, summary in summaries.items()})
    )
    return 0


def _verify_inputs(args, evaluation_dates, training_dates) -> None:
    if not (args.training_run / "policies" / "initial_frozen.json").is_file():
        raise SystemExit("missing initial frozen policy in training run")
    if not (args.training_run / "policies" / "learned_frozen.json").is_file():
        raise SystemExit("missing learned frozen policy in training run")
    missing = [
        item.isoformat()
        for item in evaluation_dates
        if not (args.corpus_dir / f"{item.isoformat()}.json").is_file()
    ]
    if missing:
        raise SystemExit(f"held-out corpus files are missing; refusing evaluation: {missing}")
    if set(evaluation_dates) & set(training_dates):
        raise SystemExit("training and held-out dates overlap")


def _copy_submissions(output: Path, destination: Path, label: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for index in range(1, 4):
        source = (
            output
            / ("submissions" if label == "learned" else "evaluation/baseline")
            / (f"final-{index}.json" if label == "learned" else f"date-{index:02d}/submission.json")
        )
        if not source.is_file():
            raise SystemExit(f"expected {label} submission is missing: {source}")
        shutil.copyfile(source, destination / f"{label}-{index}.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
