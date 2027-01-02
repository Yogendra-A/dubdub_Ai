"""Run the frozen paired held-out evaluation without touching training artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

# The script is intentionally runnable without installing the local src package.
# ruff: noqa: E402
from crossword_engine.config import LLMConfig
from crossword_engine.creator import Creator, CreatorConfig
from crossword_engine.learner import (
    AdaptivePolicy,
    calibration_report,
    feedback_from_player_results,
)
from crossword_engine.news_cache import load_corpus_json
from crossword_engine.player import FixedPersonaPlayer, PlayerConfig
from crossword_engine.training import (
    ExperimentConfig,
    TrainingRunner,
    _official_checker_errors,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/experiment_config.v1.json"))
    parser.add_argument(
        "--training-run", type=Path, default=Path("runs/official-training-2027-01-02-v2")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/official-evaluation-2027-01-02"))
    parser.add_argument("--learned-output", type=Path, default=Path("final_submissions"))
    parser.add_argument(
        "--baseline-output", type=Path, default=Path("evaluation_artifacts/baseline_submissions")
    )
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--dates", nargs="+", type=date.fromisoformat)
    args = parser.parse_args()

    load_dotenv()
    frozen = json.loads(args.config.read_text(encoding="utf-8"))
    evaluation_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["heldout"])
    training_dates = tuple(date.fromisoformat(item) for item in frozen["dates"]["training"])
    development_date = date.fromisoformat(frozen["dates"]["development"][0])
    selected_dates = tuple(args.dates) if args.dates else evaluation_dates
    _verify_inputs(args, evaluation_dates, training_dates, selected_dates)

    args.output.mkdir(parents=True, exist_ok=True)
    policy_dir = args.output / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        args.training_run / "policies" / "initial_frozen.json", policy_dir / "initial.json"
    )
    shutil.copyfile(
        args.training_run / "policies" / "learned_frozen.json", policy_dir / "learned.json"
    )
    input_metadata = {
        "config_sha256": _sha256(args.config),
        "training_run": str(args.training_run),
        "evaluation_dates": [item.isoformat() for item in evaluation_dates],
        "player": frozen["player"],
        "creator": frozen["creator"],
        "learning_updates": False,
        "corpus_sha256": {
            item.isoformat(): _sha256(args.corpus_dir / f"{item.isoformat()}.json")
            for item in evaluation_dates
            if (args.corpus_dir / f"{item.isoformat()}.json").is_file()
        },
    }
    (args.output / "evaluation_input.json").write_text(
        json.dumps(input_metadata, indent=2) + "\n", encoding="utf-8"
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
    player_config = PlayerConfig.from_env()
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
        player_factory=lambda: FixedPersonaPlayer(player_config),
    )
    partial = _evaluate_dates(runner, args, selected_dates, input_metadata)
    completed = _completed_dates(args.output, evaluation_dates, input_metadata)
    finalised = set(completed) == {item.isoformat() for item in evaluation_dates}
    if finalised:
        summaries = runner.evaluate()
        _copy_submissions(args.output, args.learned_output, "learned")
        _copy_submissions(args.output, args.baseline_output, "baseline")
        payload = {label: summary.model_dump(mode="json") for label, summary in summaries.items()}
        payload["status"] = "complete"
    else:
        payload = {"status": "partial", "completed_dates": completed, "dates": partial}
    print(json.dumps(payload))
    return 0


def _verify_inputs(args, evaluation_dates, training_dates, selected_dates) -> None:
    if not (args.training_run / "policies" / "initial_frozen.json").is_file():
        raise SystemExit("missing initial frozen policy in training run")
    if not (args.training_run / "policies" / "learned_frozen.json").is_file():
        raise SystemExit("missing learned frozen policy in training run")
    invalid = sorted(set(selected_dates) - set(evaluation_dates))
    if invalid:
        raise SystemExit(f"requested dates are not in the frozen held-out set: {invalid}")
    missing = [
        item.isoformat()
        for item in selected_dates
        if not (args.corpus_dir / f"{item.isoformat()}.json").is_file()
    ]
    if missing:
        raise SystemExit(f"requested corpus files are missing; refusing evaluation: {missing}")
    if set(evaluation_dates) & set(training_dates):
        raise SystemExit("training and held-out dates overlap")


def _evaluate_dates(runner, args, dates, input_metadata) -> dict:
    output: dict[str, dict] = {}
    policies = {
        "baseline": runner.initial_policy_path.read_text(encoding="utf-8"),
        "learned": (runner.policy_store.path).read_text(encoding="utf-8"),
    }
    for label, policy_json in policies.items():
        frozen_policy = AdaptivePolicy.model_validate_json(policy_json).freeze()
        for news_date in dates:
            index = runner.config.evaluation_dates.index(news_date) + 1
            date_dir = args.output / "evaluation" / label / f"date-{index:02d}"
            complete_path = date_dir / "complete.json"
            if complete_path.is_file() and _checkpoint_matches(
                complete_path, input_metadata, news_date
            ):
                output.setdefault(news_date.isoformat(), {})[label] = json.loads(
                    (date_dir / "summary.json").read_text(encoding="utf-8")
                )
                continue
            corpus = runner._load_corpus(news_date)
            _refresh_shared_candidate_cache(args.output, index, input_metadata, news_date)
            candidates = runner._load_or_extract_eval_candidates(corpus, index, frozen_policy)
            runner._write_json(
                args.output
                / "evaluation"
                / "shared"
                / f"date-{index:02d}"
                / "candidate_input.json",
                {
                    "config_sha256": input_metadata["config_sha256"],
                    "corpus_sha256": input_metadata["corpus_sha256"][news_date.isoformat()],
                },
            )
            artifact = runner._load_or_create_puzzle(date_dir, corpus, candidates, frozen_policy)
            players = runner._run_personas(date_dir, artifact, corpus)
            submission = runner._submission(artifact.private_puzzle, players)
            runner._write_json(date_dir / "submission.json", submission.model_dump())
            checker_errors = _official_checker_errors(submission)
            runner._write_json(date_dir / "checker.json", {"errors": checker_errors})
            feedback = feedback_from_player_results(
                puzzle=artifact.private_puzzle,
                candidates=list(artifact.candidates),
                results=players,
                round_id=f"heldout-{label}-{news_date}",
                clue_directness=frozen_policy.clue_directness,
            )
            calibration = calibration_report(feedback)
            summary = {
                "date": news_date.isoformat(),
                "policy": label,
                "selected_answers": [word.answer for word in artifact.private_puzzle.words],
                "scores": calibration.solved,
                "calibration_loss": calibration.loss,
                "mean_calibration_loss": calibration.mean_loss,
                "target_personas": calibration.personas_in_target,
                "give_ups": calibration.give_ups,
                "checker_errors": checker_errors,
                "topic_counts": _topic_counts(artifact),
                "source_count": len(artifact.provenance),
                "creator_tokens": artifact.diagnostics.tokens.model_dump(mode="json"),
                "player_tokens": {
                    persona: asdict(result.token_report) for persona, result in players.items()
                },
            }
            runner._write_json(date_dir / "summary.json", summary)
            runner._write_json(
                complete_path,
                {
                    "config_sha256": input_metadata["config_sha256"],
                    "corpus_sha256": input_metadata["corpus_sha256"][news_date.isoformat()],
                    "date": news_date.isoformat(),
                    "checker_errors": checker_errors,
                },
            )
            output.setdefault(news_date.isoformat(), {})[label] = summary
    return output


def _checkpoint_matches(path: Path, metadata: dict, news_date: date) -> bool:
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    return (
        checkpoint
        == {
            "config_sha256": metadata["config_sha256"],
            "corpus_sha256": metadata["corpus_sha256"][news_date.isoformat()],
            "date": news_date.isoformat(),
            "checker_errors": checkpoint["checker_errors"],
        }
        and (path.parent / "summary.json").is_file()
    )


def _refresh_shared_candidate_cache(
    output: Path, index: int, metadata: dict, news_date: date
) -> None:
    directory = output / "evaluation" / "shared" / f"date-{index:02d}"
    fingerprint_path = directory / "candidate_input.json"
    expected = {
        "config_sha256": metadata["config_sha256"],
        "corpus_sha256": metadata["corpus_sha256"][news_date.isoformat()],
    }
    if fingerprint_path.is_file():
        try:
            current = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = None
        if current == expected:
            return
    for name in ("candidates.json", "candidate_rejections.json"):
        path = directory / name
        if path.is_file():
            path.unlink()


def _completed_dates(output: Path, dates, metadata: dict) -> list[str]:
    completed = []
    for news_date in dates:
        paths = [
            output / "evaluation" / label / f"date-{index + 1:02d}" / "complete.json"
            for label in ("baseline", "learned")
            for index, item in enumerate(dates)
            if item == news_date
        ]
        if len(paths) == 2 and all(
            path.is_file() and _checkpoint_matches(path, metadata, news_date) for path in paths
        ):
            completed.append(news_date.isoformat())
    return completed


def _topic_counts(artifact) -> dict[str, int]:
    counts = {topic: 0 for topic in ("sports", "entertainment", "current_affairs", "other")}
    for word in artifact.private_puzzle.words:
        counts[word.topic] = counts.get(word.topic, 0) + 1
    return counts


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
        payload = json.loads(source.read_text(encoding="utf-8"))
        if label == "learned":
            payload["puzzle_id"] = f"final-{index}"
        destination_name = f"final-{index}.json" if label == "learned" else f"baseline-{index}.json"
        (destination / destination_name).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
