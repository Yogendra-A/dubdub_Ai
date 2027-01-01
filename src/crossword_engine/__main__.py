"""Command-line entry point for training, evaluation, validation, and demo runs."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .creator import Creator, CreatorConfig
from .demo import make_demo_runner
from .news_cache import load_corpus_json
from .player import FixedPersonaPlayer, PlayerConfig
from .training import ExperimentConfig, TrainingRunner


def main() -> int:
    parser = argparse.ArgumentParser(prog="crossword_engine")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "resume"):
        command = commands.add_parser(name)
        _add_experiment_arguments(command)
    validate = commands.add_parser("validate")
    validate.add_argument("path", type=Path)
    demo = commands.add_parser("demo")
    demo.add_argument("--output", type=Path, default=Path("artifacts/synthetic-demo"))
    args = parser.parse_args()

    if args.command == "demo":
        runner = make_demo_runner(args.output)
        runner.train()
        summaries = runner.evaluate()
        print(
            json.dumps(
                {key: value.model_dump(mode="json") for key, value in summaries.items()}, indent=2
            )
        )
        print(f"Synthetic artifacts written to {args.output}")
        return 0
    if args.command == "validate":
        return _validate_path(args.path)
    runner = _make_runner(args)
    if args.command in {"train", "resume"}:
        policy = runner.resume() if args.command == "resume" else runner.train()
        print(f"Completed {args.command}; policy round={policy.round_number}")
    else:
        summaries = runner.evaluate()
        for label, summary in summaries.items():
            print(
                f"{label}: mean_loss={summary.mean_calibration_loss:.3f}, "
                f"target_rate={summary.target_achievement_rate:.3f}, "
                f"tokens={summary.total_tokens}"
            )
    return 0


def _add_experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-dates", required=True, help="comma-separated ISO dates")
    parser.add_argument("--evaluation-dates", required=True, help="comma-separated ISO dates")


def _make_runner(args) -> TrainingRunner:
    training_dates = tuple(date.fromisoformat(item) for item in args.training_dates.split(","))
    evaluation_dates = tuple(date.fromisoformat(item) for item in args.evaluation_dates.split(","))
    config = ExperimentConfig(training_dates, evaluation_dates, args.output)

    def corpus_loader(news_date: date):
        return load_corpus_json(args.corpus_dir / f"{news_date.isoformat()}.json")

    creator_config = CreatorConfig.from_env()
    player_config = PlayerConfig.from_env()
    return TrainingRunner(
        config,
        corpus_loader=corpus_loader,
        creator_factory=lambda policy: Creator(
            config=creator_config,
            adaptive_policy=policy,
        ),
        player_factory=lambda: FixedPersonaPlayer(player_config),
    )


def _validate_path(path: Path) -> int:
    import check_puzzle

    files = sorted(path.glob("**/*.json")) if path.is_dir() else [path]
    submissions = [
        item for item in files if item.name.startswith("final-") or item.name == "submission.json"
    ]
    if not submissions:
        print(f"No submission JSON files found under {path}")
        return 1
    failed = False
    for item in submissions:
        errors = check_puzzle.check(json.loads(item.read_text(encoding="utf-8")))
        print(f"{'FAIL' if errors else 'PASS'} {item}")
        for error in errors:
            print(f"  - {error}")
        failed |= bool(errors)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
