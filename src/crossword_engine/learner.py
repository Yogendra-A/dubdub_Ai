"""Zero-token, bounded feedback learning for creator difficulty calibration."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import Persona, Topic

if TYPE_CHECKING:
    from .creator import CreatorCandidate
    from .models import PrivatePuzzle
    from .player import PlayerResult

FeatureKind = Literal["topic", "headline_visibility", "length_bucket", "clue_directness"]
FEATURE_KINDS: tuple[FeatureKind, ...] = (
    "topic",
    "headline_visibility",
    "length_bucket",
    "clue_directness",
)
PERSONAS: tuple[Persona, ...] = ("sports_fan", "entertainment_fan", "current_affairs_fan")
_DIRECTNESS_ORDER = ("indirect", "moderate", "direct")


class FeatureObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    persona: Persona
    topic: Topic
    headline_visibility: bool
    answer_length: int = Field(ge=3, le=9)
    clue_directness: str = Field(pattern=r"^(indirect|moderate|direct)$")
    attempted: bool
    solved: bool


class RoundFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    round_id: str
    news_date: date
    persona_solved: dict[Persona, int]
    gave_up: dict[Persona, int]
    observations: list[FeatureObservation]


class FeatureRate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_rate: float = Field(ge=0.0, le=1.0)
    solve_rate: float = Field(ge=0.0, le=1.0)
    observation_count: int = Field(ge=0)
    attempted_count: int = Field(ge=0)
    solved_count: int = Field(ge=0)


class PersonaPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, FeatureRate] = Field(default_factory=dict)


class AdaptivePolicy(BaseModel):
    """Versioned mutable policy; updates return a new instance."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    round_number: int = Field(ge=0)
    global_difficulty: float = Field(ge=0.0, le=1.0)
    clue_directness: str = Field(pattern=r"^(indirect|moderate|direct)$")
    learning_rate: float = Field(gt=0.0, le=1.0)
    step_size: float = Field(gt=0.0, le=0.5)
    feature_prior: float = Field(ge=0.0, le=1.0)
    persona_stats: dict[Persona, PersonaPolicy]

    @classmethod
    def initial(cls, *, learning_rate: float = 0.2) -> AdaptivePolicy:
        return cls(
            round_number=0,
            global_difficulty=0.5,
            clue_directness="moderate",
            learning_rate=learning_rate,
            step_size=0.05,
            feature_prior=0.5,
            persona_stats={persona: PersonaPolicy() for persona in PERSONAS},
        )

    def freeze(self) -> FrozenPolicy:
        return FrozenPolicy.model_validate(self.model_dump())

    def score_candidate(
        self, features, *, pool_access_scores: Sequence[float] | None = None
    ) -> float:
        """Prefer candidates near the player-accessibility target.

        ``global_difficulty`` is a difficulty preference, not an access rate:
        lower values mean an easier next puzzle.  The target is deliberately
        in the observed access range so changing difficulty can change the
        ranking instead of merely changing every candidate's absolute score.
        """
        estimates = self._persona_accessibility_scores(features)
        mean_access = self.accessibility_score(features)
        target_access = self.target_accessibility(pool_access_scores)
        return 1.0 - abs(mean_access - target_access) + 0.05 * min(estimates)

    def accessibility_score(self, features) -> float:
        estimates = self._persona_accessibility_scores(features)
        return sum(estimates) / len(estimates)

    def _persona_accessibility_scores(self, features) -> list[float]:
        estimates = []
        for persona in PERSONAS:
            p_attempt = self._estimate(features, persona, "attempt_rate")
            p_correct = self._estimate(features, persona, "solve_rate")
            estimates.append(p_attempt * p_correct)
        return estimates

    def target_accessibility(self, pool_access_scores: Sequence[float] | None = None) -> float:
        """Return the desired solve probability for the shared puzzle.

        Difficulty selects a percentile from the current candidate pool: easy
        policies seek the 75th percentile and hard policies seek the 25th.
        The no-pool fallback preserves the standalone policy API for callers
        that score one feature in isolation; creator selection always supplies
        the active pool scores.
        """
        if pool_access_scores:
            percentile = 0.75 - 0.5 * self.global_difficulty
            return _percentile(pool_access_scores, percentile)
        target = 0.25 + (0.5 - self.global_difficulty) * 0.5
        return max(0.15, min(0.35, target))

    def _estimate(self, features, persona: Persona, field: str) -> float:
        values = []
        for kind in FEATURE_KINDS:
            key = (
                f"clue:{self.clue_directness}"
                if kind == "clue_directness"
                else feature_key(features, kind)
            )
            stat = self.persona_stats[persona].features.get(key)
            values.append(getattr(stat, field) if stat else self.feature_prior)
        return sum(values) / len(values)


class FrozenPolicy(AdaptivePolicy):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    solved: dict[Persona, int]
    loss: dict[Persona, int]
    mean_loss: float
    personas_in_target: int
    give_ups: dict[Persona, int]
    feature_rates: dict[str, FeatureRate]


class ParameterChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter: str
    previous: float | str
    updated: float | str
    explanation: str


class ImprovementLog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    round_id: str
    news_date: date
    policy_before: AdaptivePolicy
    persona_results: dict[Persona, int]
    calibration: CalibrationReport
    relevant_observations: list[FeatureObservation]
    parameters_changed: list[ParameterChange]
    policy_after: AdaptivePolicy


def feature_key(features, kind: str) -> str:
    if kind == "topic":
        return f"topic:{features.topic}"
    if kind == "headline_visibility":
        return f"headline:{str(features.headline_visibility).lower()}"
    if kind == "length_bucket":
        length = features.answer_length
        return f"length:{'short' if length <= 4 else 'medium' if length <= 6 else 'long'}"
    if kind == "clue_directness":
        return f"clue:{features.clue_directness}"
    raise ValueError(f"unknown feature kind: {kind}")


def calibration_report(feedback: RoundFeedback) -> CalibrationReport:
    solved = {persona: feedback.persona_solved.get(persona, 0) for persona in PERSONAS}
    loss = {persona: max(0, 5 - count, count - 6) for persona, count in solved.items()}
    rates: dict[str, FeatureRate] = {}
    for observation in feedback.observations:
        key = f"{observation.persona}:{feature_key(observation, 'topic')}"
        old = rates.get(
            key,
            FeatureRate(
                attempt_rate=0.0,
                solve_rate=0.0,
                observation_count=0,
                attempted_count=0,
                solved_count=0,
            ),
        )
        rates[key] = old.model_copy(
            update={
                "observation_count": old.observation_count + 1,
                "attempted_count": old.attempted_count + int(observation.attempted),
                "solved_count": old.solved_count + int(observation.solved),
                "attempt_rate": (old.attempted_count + int(observation.attempted))
                / (old.observation_count + 1),
                "solve_rate": (old.solved_count + int(observation.solved))
                / max(1, old.attempted_count + int(observation.attempted)),
            }
        )
    return CalibrationReport(
        solved=solved,
        loss=loss,
        mean_loss=sum(loss.values()) / len(PERSONAS),
        personas_in_target=sum(5 <= count <= 6 for count in solved.values()),
        give_ups={persona: feedback.gave_up.get(persona, 0) for persona in PERSONAS},
        feature_rates=rates,
    )


class AdaptiveLearner:
    """Applies one observation per word per round using conservative EMAs."""

    def update(
        self, policy: AdaptivePolicy, feedback: RoundFeedback
    ) -> tuple[AdaptivePolicy, ImprovementLog]:
        report = calibration_report(feedback)
        updated = policy.model_copy(deep=True)
        updated.round_number += 1
        changes: list[ParameterChange] = []
        low = sum(value < 5 for value in report.solved.values())
        high = sum(value > 6 for value in report.solved.values())
        direction = -1 if low >= 2 else 1 if high >= 2 else 0
        pool_access_scores = _feedback_access_scores(feedback)
        if direction:
            previous = updated.global_difficulty
            proposed = round(
                max(0.0, min(1.0, previous + direction * updated.step_size)), 6
            )
            previous_target = policy.target_accessibility(pool_access_scores)
            proposed_target = policy.model_copy(
                update={"global_difficulty": proposed}
            ).target_accessibility(pool_access_scores)
            if proposed != previous and proposed_target != previous_target:
                updated.global_difficulty = proposed
                changes.append(
                    ParameterChange(
                        parameter="global_difficulty",
                        previous=previous,
                        updated=updated.global_difficulty,
                        explanation=(
                            "two-persona majority moved the active-pool accessibility "
                            "percentile target"
                        ),
                    )
                )
        for observation in feedback.observations:
            stats = updated.persona_stats[observation.persona]
            for kind in FEATURE_KINDS:
                key = feature_key(observation, kind)
                old = stats.features.get(
                    key,
                    FeatureRate(
                        attempt_rate=updated.feature_prior,
                        solve_rate=updated.feature_prior,
                        observation_count=0,
                        attempted_count=0,
                        solved_count=0,
                    ),
                )
                alpha = updated.learning_rate
                new_attempt = (1 - alpha) * old.attempt_rate + alpha * int(observation.attempted)
                new_solve = old.solve_rate
                if observation.attempted:
                    new_solve = (1 - alpha) * old.solve_rate + alpha * int(observation.solved)
                stats.features[key] = FeatureRate(
                    attempt_rate=round(new_attempt, 6),
                    solve_rate=round(new_solve, 6),
                    observation_count=old.observation_count + 1,
                    attempted_count=old.attempted_count + int(observation.attempted),
                    solved_count=old.solved_count + int(observation.solved),
                )
        if direction == -1:
            previous_directness = updated.clue_directness
            updated.clue_directness = _move_directness(previous_directness, step=1)
            if updated.clue_directness != previous_directness:
                changes.append(
                    ParameterChange(
                        parameter="clue_directness",
                        previous=previous_directness,
                        updated=updated.clue_directness,
                        explanation="make clues more direct after a low-solve majority",
                    )
                )
        elif direction == 1:
            previous_directness = updated.clue_directness
            updated.clue_directness = _move_directness(previous_directness, step=-1)
            if updated.clue_directness != previous_directness:
                changes.append(
                    ParameterChange(
                        parameter="clue_directness",
                        previous=previous_directness,
                        updated=updated.clue_directness,
                        explanation="make clues less direct after a high-solve majority",
                    )
                )
        log = ImprovementLog(
            round_id=feedback.round_id,
            news_date=feedback.news_date,
            policy_before=policy,
            persona_results=report.solved,
            calibration=report,
            relevant_observations=feedback.observations,
            parameters_changed=changes,
            policy_after=updated,
        )
        return updated, log


def _feedback_access_scores(feedback: RoundFeedback) -> list[float]:
    by_candidate: dict[str, list[float]] = defaultdict(list)
    for observation in feedback.observations:
        by_candidate[observation.candidate_id].append(
            float(observation.attempted and observation.solved)
        )
    return [sum(values) / len(values) for values in by_candidate.values() if values]


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("at least one value is required")
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 6)


def _move_directness(value: str, *, step: int) -> str:
    index = _DIRECTNESS_ORDER.index(value)
    return _DIRECTNESS_ORDER[max(0, min(len(_DIRECTNESS_ORDER) - 1, index + step))]


def feedback_from_player_results(
    *,
    puzzle: PrivatePuzzle,
    candidates: list[CreatorCandidate] | tuple[CreatorCandidate, ...],
    results: dict[Persona, PlayerResult],
    round_id: str,
    clue_directness: str,
) -> RoundFeedback:
    """Convert private evaluation telemetry into one observation per word/persona."""
    by_answer = {item.candidate.answer: item for item in candidates}
    observations: list[FeatureObservation] = []
    solved: dict[Persona, int] = {}
    gave_up: dict[Persona, int] = {}
    for persona in PERSONAS:
        result = results[persona]
        solved[persona] = result.trace.words_solved
        gave_up[persona] = int(result.trace.gave_up)
        attempted = {item.entry_id for item in result.telemetry}
        correct = {item.entry_id for item in result.telemetry if item.correct}
        for word in puzzle.words:
            candidate = by_answer[word.answer]
            feature = candidate.features
            observations.append(
                FeatureObservation(
                    candidate_id=candidate.candidate_id,
                    persona=persona,
                    topic=feature.topic,
                    headline_visibility=feature.headline_visibility,
                    answer_length=feature.answer_length,
                    clue_directness=clue_directness,
                    attempted=word.id in attempted,
                    solved=word.id in correct,
                )
            )
    return RoundFeedback(
        round_id=round_id,
        news_date=puzzle.news_date,
        persona_solved=solved,
        gave_up=gave_up,
        observations=observations,
    )


class PolicyStore:
    """JSON policy store with atomic replacement and immutable snapshots."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.snapshot_dir = self.path.with_name(f"{self.path.stem}_snapshots")

    def load(self) -> AdaptivePolicy:
        if not self.path.exists():
            return AdaptivePolicy.initial()
        return AdaptivePolicy.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, policy: AdaptivePolicy) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        payload = policy.model_dump_json(indent=2)
        fd, temporary = tempfile.mkstemp(prefix="policy-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        snapshot = self.snapshot_dir / f"round-{policy.round_number:03d}.json"
        snapshot.write_text(payload, encoding="utf-8")
