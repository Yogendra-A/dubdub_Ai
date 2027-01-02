"""Checkpointed training and paired held-out evaluation orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .creator import Creator, CreatorCandidate, CreatorDiagnostics, CreatorError, CreatorResult
from .crossword import CrosswordSearchError
from .learner import (
    AdaptiveLearner,
    AdaptivePolicy,
    PolicyStore,
    calibration_report,
    feedback_from_player_results,
)
from .models import Persona, PlayTrace, PrivatePuzzle, PublicPuzzle, SourceMetadata
from .news import DailyNewsCorpus, filter_articles_for_persona
from .player import (
    FixedPersonaPlayer,
    GuessTelemetry,
    PlayerInfrastructureError,
    PlayerResult,
    PlayerTokenReport,
    PrivateEvaluator,
)

PERSONAS: tuple[Persona, ...] = (
    "sports_fan",
    "entertainment_fan",
    "current_affairs_fan",
)


class TrainingError(RuntimeError):
    """Raised when an experiment cannot safely advance its checkpoint."""


class CorpusLoader(Protocol):
    def __call__(self, news_date: date) -> DailyNewsCorpus: ...


class CreatorFactory(Protocol):
    def __call__(self, policy: AdaptivePolicy) -> Creator: ...


class PlayerFactory(Protocol):
    def __call__(self) -> FixedPersonaPlayer: ...


@dataclass(frozen=True)
class ExperimentConfig:
    training_dates: tuple[date, ...]
    evaluation_dates: tuple[date, ...]
    output_dir: Path
    development_date: date | None = None

    def __post_init__(self) -> None:
        if len(self.training_dates) != 5:
            raise ValueError("exactly five training dates are required")
        if len(self.evaluation_dates) != 3:
            raise ValueError("exactly three evaluation dates are required")
        if set(self.training_dates) & set(self.evaluation_dates):
            raise ValueError("training and evaluation dates must be disjoint")
        all_dates = set(self.training_dates) | set(self.evaluation_dates)
        if self.development_date in all_dates:
            raise ValueError("development date must be disjoint from training and evaluation dates")


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    development_date: date
    additional_development_dates: list[date] = Field(default_factory=list)
    training_dates: list[date] = Field(min_length=5, max_length=5)
    heldout_dates: list[date] = Field(min_length=3, max_length=3)
    pending_dates: list[date] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_separation(self) -> DatasetManifest:
        groups = [
            self.training_dates,
            self.heldout_dates,
            [self.development_date, *self.additional_development_dates],
        ]
        flattened = [item for group in groups for item in group]
        if len(flattened) != len(set(flattened)):
            raise ValueError("development, training and held-out dates must be disjoint")
        return self

    @classmethod
    def load(cls, path: Path) -> DatasetManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def experiment_config(self, output_dir: Path) -> ExperimentConfig:
        return ExperimentConfig(
            tuple(self.training_dates), tuple(self.heldout_dates), output_dir, self.development_date
        )


class ExperimentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str
    dates: list[date]
    mean_calibration_loss: float
    target_achievement_rate: float
    give_up_frequency: float
    solved_by_persona: dict[Persona, float]
    puzzle_validation_pass_rate: float
    api_calls: int
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    retries: int
    cache_hits: int


class TrainingRunner:
    """Runs fixed training rounds and frozen paired evaluation with filesystem checkpoints."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        corpus_loader: CorpusLoader,
        creator_factory: CreatorFactory,
        player_factory: PlayerFactory,
    ) -> None:
        self.config = config
        self.corpus_loader = corpus_loader
        self.creator_factory = creator_factory
        self.player_factory = player_factory
        self.policy_store = PolicyStore(config.output_dir / "policies" / "learned.json")
        self.initial_policy_path = config.output_dir / "policies" / "initial.json"
        self.learner = AdaptiveLearner()

    def train(self, *, resume: bool = False) -> AdaptivePolicy:
        root = self.config.output_dir
        root.mkdir(parents=True, exist_ok=True)
        policy = self._load_or_create_initial()
        for number, news_date in enumerate(self.config.training_dates, start=1):
            round_dir = root / "training" / f"round-{number:02d}"
            complete = round_dir / "complete.json"
            if complete.exists():
                policy = AdaptivePolicy.model_validate_json(
                    (round_dir / "policy_after.json").read_text(encoding="utf-8")
                )
                continue
            round_dir.mkdir(parents=True, exist_ok=True)
            recovered_after = round_dir / "policy_after.json"
            if recovered_after.exists() and (round_dir / "improvement.json").exists():
                policy = AdaptivePolicy.model_validate_json(
                    recovered_after.read_text(encoding="utf-8")
                )
                self.policy_store.save(policy)
                self._write_json(complete, {"round": number, "news_date": news_date.isoformat()})
                continue
            before_path = round_dir / "policy_before.json"
            if before_path.exists():
                policy = AdaptivePolicy.model_validate_json(before_path.read_text(encoding="utf-8"))
            corpus = self._load_corpus(news_date)
            self._write_json(round_dir / "policy_before.json", policy.model_dump())
            candidates = self._load_or_extract_candidates(round_dir, corpus, policy)
            result = self._load_or_create_puzzle(round_dir, corpus, candidates, policy)
            player_results = self._run_personas(round_dir, result, corpus)
            feedback = feedback_from_player_results(
                puzzle=result.private_puzzle,
                candidates=list(result.candidates),
                results=player_results,
                round_id=f"training-{number:02d}",
                clue_directness=policy.clue_directness,
            )
            report = calibration_report(feedback)
            self._write_json(round_dir / "feedback.json", feedback.model_dump())
            self._write_json(round_dir / "calibration.json", report.model_dump())
            updated, log = self.learner.update(policy, feedback)
            self._write_json(round_dir / "improvement.json", log.model_dump())
            self._write_json(round_dir / "policy_after.json", updated.model_dump())
            self.policy_store.save(updated)
            self._write_json(complete, {"round": number, "news_date": news_date.isoformat()})
            policy = updated
        return policy

    def evaluate(self, *, resume: bool = False) -> dict[str, ExperimentSummary]:
        initial = AdaptivePolicy.model_validate_json(
            self.initial_policy_path.read_text(encoding="utf-8")
        )
        learned = self.policy_store.load()
        self._write_json(
            self.config.output_dir / "policies" / "learned_frozen.json", learned.model_dump()
        )
        self._write_json(
            self.config.output_dir / "policies" / "initial_frozen.json", initial.model_dump()
        )
        summaries: dict[str, ExperimentSummary] = {}
        for label, policy in (("baseline", initial.freeze()), ("learned", learned.freeze())):
            results: list[dict] = []
            for index, news_date in enumerate(self.config.evaluation_dates, start=1):
                date_dir = self.config.output_dir / "evaluation" / label / f"date-{index:02d}"
                date_dir.mkdir(parents=True, exist_ok=True)
                corpus = self._load_corpus(news_date)
                candidates = self._load_or_extract_eval_candidates(corpus, index, policy)
                artifact = self._load_or_create_puzzle(date_dir, corpus, candidates, policy)
                players = self._run_personas(date_dir, artifact, corpus)
                submission = self._submission(artifact.private_puzzle, players)
                self._write_json(date_dir / "submission.json", submission.model_dump())
                errors = _official_checker_errors(submission)
                self._write_json(date_dir / "checker.json", {"errors": errors})
                if label == "learned":
                    self._write_json(
                        self.config.output_dir / "submissions" / f"final-{index}.json",
                        submission.model_copy(update={"puzzle_id": f"final-{index}"}).model_dump(),
                    )
                results.append(
                    {
                        "date": news_date,
                        "artifact": artifact,
                        "players": players,
                        "checker_errors": errors,
                    }
                )
            summaries[label] = self._summarize(label, results)
        self._write_json(
            self.config.output_dir / "evaluation_summary.json",
            {label: summary.model_dump() for label, summary in summaries.items()},
        )
        self._write_json(
            self.config.output_dir / "token_usage_report.json",
            {label: summary.model_dump(exclude={"dates"}) for label, summary in summaries.items()},
        )
        return summaries

    def resume(self) -> AdaptivePolicy:
        return self.train(resume=True)

    def _load_or_create_initial(self) -> AdaptivePolicy:
        if self.initial_policy_path.exists():
            return AdaptivePolicy.model_validate_json(
                self.initial_policy_path.read_text(encoding="utf-8")
            )
        policy = AdaptivePolicy.initial()
        self._write_json(self.initial_policy_path, policy.model_dump())
        return policy

    def _load_corpus(self, news_date: date) -> DailyNewsCorpus:
        corpus = self.corpus_loader(news_date)
        if corpus.news_date != news_date:
            raise TrainingError(
                f"corpus date mismatch: expected {news_date}, got {corpus.news_date}"
            )
        return corpus

    def _load_or_extract_candidates(
        self, round_dir: Path, corpus: DailyNewsCorpus, policy: AdaptivePolicy
    ) -> list[CreatorCandidate]:
        path = round_dir / "candidates.json"
        if path.exists():
            return [CreatorCandidate.model_validate(item) for item in self._read_json(path)]
        creator = self.creator_factory(policy)
        candidates, rejected = creator.extract_candidates(corpus)
        self._write_json(path, [candidate.model_dump() for candidate in candidates])
        self._write_json(round_dir / "candidate_rejections.json", dict(rejected))
        return candidates

    def _load_or_extract_eval_candidates(
        self, corpus: DailyNewsCorpus, index: int, policy: AdaptivePolicy
    ) -> list[CreatorCandidate]:
        path = (
            self.config.output_dir
            / "evaluation"
            / "shared"
            / f"date-{index:02d}"
            / "candidates.json"
        )
        if path.exists():
            return [CreatorCandidate.model_validate(item) for item in self._read_json(path)]
        path.parent.mkdir(parents=True, exist_ok=True)
        creator = self.creator_factory(policy)
        candidates, rejected = creator.extract_candidates(corpus)
        self._write_json(path, [candidate.model_dump() for candidate in candidates])
        self._write_json(path.with_name("candidate_rejections.json"), dict(rejected))
        return candidates

    def _load_or_create_puzzle(
        self,
        directory: Path,
        corpus: DailyNewsCorpus,
        candidates: list[CreatorCandidate],
        policy: AdaptivePolicy,
    ) -> CreatorResult:
        puzzle_path = directory / "puzzle.json"
        if puzzle_path.exists():
            payload = self._read_json(puzzle_path)
            return CreatorResult(
                private_puzzle=PrivatePuzzle.model_validate(payload["private_puzzle"]),
                public_puzzle=PublicPuzzle.model_validate(payload["public_puzzle"]),
                candidates=tuple(
                    CreatorCandidate.model_validate(item) for item in payload["candidates"]
                ),
                provenance={
                    key: SourceMetadata.model_validate(value)
                    for key, value in payload["provenance"].items()
                },
                diagnostics=CreatorDiagnostics.model_validate(payload["diagnostics"]),
            )
        creator = self.creator_factory(policy)
        try:
            result = creator.create_from_candidates(
                corpus, candidates, puzzle_id=f"{directory.parent.name}-{directory.name}"
            )
        except (CreatorError, CrosswordSearchError) as error:
            raise TrainingError(
                f"{corpus.news_date.isoformat()} could not yield a grid: {error}"
            ) from error
        self._write_json(
            puzzle_path,
            {
                "private_puzzle": result.private_puzzle.model_dump(),
                "public_puzzle": result.public_puzzle.model_dump(),
                "candidates": [item.model_dump() for item in result.candidates],
                "provenance": {key: value.model_dump() for key, value in result.provenance.items()},
                "diagnostics": result.diagnostics.model_dump(),
            },
        )
        return result

    def _run_personas(
        self, directory: Path, result: CreatorResult, corpus: DailyNewsCorpus
    ) -> dict[Persona, PlayerResult]:
        player_dir = directory / "players"
        player_dir.mkdir(parents=True, exist_ok=True)
        output: dict[Persona, PlayerResult] = {}
        for persona in PERSONAS:
            path = player_dir / f"{persona}.json"
            if path.exists():
                output[persona] = _load_player_result(path)
                continue
            player = self.player_factory()
            try:
                partial_path = path.with_suffix(".partial.json")
                prior = _load_player_result(partial_path) if partial_path.exists() else None
                output[persona] = player.play(
                    result.public_puzzle,
                    filter_articles_for_persona(corpus, persona),
                    persona,
                    PrivateEvaluator(result.private_puzzle),
                    prior_result=prior,
                )
            except PlayerInfrastructureError as error:
                if error.partial_result is not None:
                    self._write_json(
                        path.with_suffix(".partial.json"), _dump_player_result(error.partial_result)
                    )
                raise TrainingError(
                    f"{persona} infrastructure failure; checkpoint preserved"
                ) from error
            self._write_json(path, _dump_player_result(output[persona]))
            partial_path = path.with_suffix(".partial.json")
            if partial_path.exists():
                partial_path.unlink()
        return output

    def _submission(self, puzzle: PrivatePuzzle, players: dict[Persona, PlayerResult]):
        from .models import SubmissionPuzzle

        return SubmissionPuzzle(
            **puzzle.model_dump(),
            plays=[players[persona].trace for persona in PERSONAS],
        )

    def _summarize(self, label: str, results: list[dict]) -> ExperimentSummary:
        reports = []
        for item in results:
            feedback = feedback_from_player_results(
                puzzle=item["artifact"].private_puzzle,
                candidates=list(item["artifact"].candidates),
                results=item["players"],
                round_id=f"{label}-{item['date']}",
                clue_directness="moderate",
            )
            reports.append(calibration_report(feedback))
        total_persona = len(reports) * len(PERSONAS)
        solved_by_persona = {
            persona: sum(report.solved[persona] for report in reports) / len(reports)
            for persona in PERSONAS
        }
        token_reports = [item["artifact"].diagnostics.tokens for item in results] + [
            player.token_report for item in results for player in item["players"].values()
        ]
        return ExperimentSummary(
            mode=label,
            dates=[item["date"] for item in results],
            mean_calibration_loss=sum(report.mean_loss for report in reports) / len(reports),
            target_achievement_rate=sum(report.personas_in_target for report in reports)
            / total_persona,
            give_up_frequency=sum(sum(report.give_ups.values()) for report in reports)
            / total_persona,
            solved_by_persona=solved_by_persona,
            puzzle_validation_pass_rate=sum(not item["checker_errors"] for item in results)
            / len(results),
            api_calls=sum(report.api_requests for report in token_reports),
            input_tokens=_sum_tokens(token_reports, "input_tokens"),
            output_tokens=_sum_tokens(token_reports, "output_tokens"),
            reasoning_tokens=_sum_tokens(token_reports, "reasoning_tokens"),
            total_tokens=_sum_tokens(token_reports, "total_tokens"),
            retries=sum(report.retries for report in token_reports),
            cache_hits=sum(report.cache_hits for report in token_reports),
        )

    @staticmethod
    def _read_json(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write_json(path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
        temporary.replace(path)


def _dump_player_result(result: PlayerResult) -> dict:
    return {
        "trace": result.trace.model_dump(),
        "telemetry": [asdict(item) for item in result.telemetry],
        "token_report": asdict(result.token_report),
        "final_public_puzzle": result.final_public_puzzle.model_dump(),
        "give_up_reason": result.give_up_reason,
    }


def _load_player_result(path: Path) -> PlayerResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    telemetry = tuple(GuessTelemetry(**item) for item in payload["telemetry"])
    return PlayerResult(
        trace=PlayTrace.model_validate(payload["trace"]),
        telemetry=telemetry,
        token_report=PlayerTokenReport(**payload["token_report"]),
        final_public_puzzle=PublicPuzzle.model_validate(payload["final_public_puzzle"]),
        give_up_reason=payload["give_up_reason"],
    )


def _sum_tokens(reports, field: str) -> int | None:
    values = [getattr(report, field) for report in reports]
    return None if any(value is None for value in values) else sum(values)


def _official_checker_errors(submission) -> list[str]:
    try:
        import check_puzzle
    except ImportError as error:
        raise TrainingError(
            "official checker is not importable from the repository root"
        ) from error
    return list(check_puzzle.check(submission.model_dump(mode="json")))
