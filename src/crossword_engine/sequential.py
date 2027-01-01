"""Offline, creator-side estimates of sequential crossword difficulty."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from .learner import PERSONAS, AdaptivePolicy
from .models import Persona, PrivatePuzzle

if TYPE_CHECKING:
    from .creator import CreatorCandidate


@dataclass(frozen=True)
class SequentialEstimate:
    score_distribution: dict[Persona, tuple[float, ...]]
    expected_loss: dict[Persona, float]
    joint_expected_loss: float
    states_explored: int


class SequentialDifficultyEstimator:
    """Approximate player trajectories using a small memoized state model.

    Clue text is unavailable during planning, so answer length is used as a stable
    proxy for clue length. The model estimates an actual solve probability as
    attempt probability multiplied by conditional correctness, then adjusts only
    for acronym-like answers and currently revealed crossing letters.
    """

    def __init__(self, *, crossing_bonus: float = 0.12, acronym_penalty: float = 0.08):
        self.crossing_bonus = crossing_bonus
        self.acronym_penalty = acronym_penalty

    def estimate(
        self,
        puzzle: PrivatePuzzle,
        candidates: list[CreatorCandidate] | tuple[CreatorCandidate, ...],
        policy: AdaptivePolicy,
    ) -> SequentialEstimate:
        by_answer = {item.candidate.answer: item for item in candidates}
        candidate_features = [by_answer[word.answer].features for word in puzzle.words]
        intersections = _intersections(puzzle)
        distributions: dict[Persona, tuple[float, ...]] = {}
        losses: dict[Persona, float] = {}
        total_states = 0
        for persona in PERSONAS:
            distribution, states = self._distribution(
                puzzle, candidate_features, intersections, policy, persona
            )
            distributions[persona] = distribution
            losses[persona] = sum(
                probability * max(0, 5 - score, score - 6)
                for score, probability in enumerate(distribution)
            )
            total_states += states
        return SequentialEstimate(
            score_distribution=distributions,
            expected_loss=losses,
            joint_expected_loss=sum(losses.values()) / len(PERSONAS),
            states_explored=total_states,
        )

    def _distribution(
        self,
        puzzle: PrivatePuzzle,
        features,
        intersections: tuple[tuple[int, ...], ...],
        policy: AdaptivePolicy,
        persona: Persona,
    ) -> tuple[tuple[float, ...], int]:
        miss_limit = {
            "sports_fan": 3,
            "entertainment_fan": 4,
            "current_affairs_fan": 6,
        }[persona]
        state_count = 0

        @cache
        def walk(solved_mask: int, attempted_mask: int, misses: int) -> tuple[float, ...]:
            nonlocal state_count
            state_count += 1
            if attempted_mask == (1 << len(puzzle.words)) - 1 or misses >= miss_limit:
                result = [0.0] * (len(puzzle.words) + 1)
                result[solved_mask.bit_count()] = 1.0
                return tuple(result)
            entry_index = _next_entry(puzzle, intersections, solved_mask, attempted_mask)
            revealed = sum(1 for other in intersections[entry_index] if solved_mask & (1 << other))
            p_solve = _solve_probability(
                policy,
                persona,
                features[entry_index],
                revealed,
                len(intersections[entry_index]),
                self.crossing_bonus,
                self.acronym_penalty,
            )
            success = walk(
                solved_mask | (1 << entry_index),
                attempted_mask | (1 << entry_index),
                0,
            )
            failure = walk(
                solved_mask,
                attempted_mask | (1 << entry_index),
                misses + 1,
            )
            return tuple(
                p_solve * success[index] + (1 - p_solve) * failure[index]
                for index in range(len(success))
            )

        return walk(0, 0, 0), state_count


def _solve_probability(
    policy: AdaptivePolicy,
    persona: Persona,
    features,
    revealed: int,
    crossing_count: int,
    crossing_bonus: float,
    acronym_penalty: float,
) -> float:
    attempt = policy._estimate(features, persona, "attempt_rate")
    conditional_correct = policy._estimate(features, persona, "solve_rate")
    probability = attempt * conditional_correct
    if features.answer_length <= 4:
        probability -= acronym_penalty
    if crossing_count:
        probability += crossing_bonus * revealed / max(1, crossing_count)
    return max(0.0, min(1.0, probability))


def _intersections(puzzle: PrivatePuzzle) -> tuple[tuple[int, ...], ...]:
    cells: list[set[tuple[int, int]]] = []
    for word in puzzle.words:
        dr, dc = (0, 1) if word.direction == "across" else (1, 0)
        cells.append(
            {
                (word.row - 1 + dr * offset, word.col - 1 + dc * offset)
                for offset in range(len(word.answer))
            }
        )
    return tuple(
        tuple(
            index
            for index, other in enumerate(cells)
            if index != current and cells[current] & other
        )
        for current in range(len(cells))
    )


def _next_entry(puzzle, intersections, solved_mask: int, attempted_mask: int) -> int:
    choices = [index for index in range(len(puzzle.words)) if not attempted_mask & (1 << index)]
    return min(
        choices,
        key=lambda index: (
            -sum(1 for other in intersections[index] if solved_mask & (1 << other)),
            len(puzzle.words[index].answer),
            puzzle.words[index].id,
        ),
    )
