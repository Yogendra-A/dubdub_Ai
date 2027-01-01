from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from crossword_engine.crossword import (
    CandidatePoolError,
    CrosswordSearchError,
    SolverConfig,
    build_crossword,
    build_crossword_layouts,
    empty_grid,
    generate_legal_placements,
    is_legal_placement,
)
from crossword_engine.models import CandidateAnswer, SourceMetadata
from crossword_engine.validation import validate_puzzle_structure


def candidate(candidate_id: str, answer: str) -> CandidateAnswer:
    return CandidateAnswer(
        candidate_id=candidate_id,
        answer=answer,
        clue=f"Synthetic clue for {answer}",
        topic="other",
        source=SourceMetadata(
            title="Synthetic solver fixture",
            url=f"https://example.test/{candidate_id}",
            published_date=date(2000, 1, 1),
        ),
    )


@pytest.fixture
def compatible_pool() -> list[CandidateAnswer]:
    answers = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
    return [candidate(f"fixture-{index}", answer) for index, answer in enumerate(answers)]


def test_solver_generates_eight_entries_and_preserves_candidate_identity(compatible_pool) -> None:
    result = build_crossword(compatible_pool, seed=7)
    validate_puzzle_structure(result.puzzle)
    assert len(result.puzzle.words) == 8
    assert {placement.candidate_id for placement in result.placements} == {
        item.candidate_id for item in compatible_pool
    }
    assert all("#" in row or row.isalpha() for row in result.puzzle.grid)


def test_duplicate_answers_fail_before_search(compatible_pool) -> None:
    duplicate = compatible_pool + [candidate("duplicate", compatible_pool[0].answer)]
    with pytest.raises(CandidatePoolError, match="answers must be unique"):
        build_crossword(duplicate)


def test_incompatible_pool_is_reported_as_impossible() -> None:
    pool = [candidate(str(index), chr(65 + index) * 3) for index in range(8)]
    with pytest.raises(CrosswordSearchError) as error:
        build_crossword(pool, config=SolverConfig(max_nodes=10_000))
    assert error.value.reason == "impossible_candidate_pool"
    assert error.value.stats.nodes_explored > 0


def test_search_budget_exhaustion_is_distinguished(compatible_pool) -> None:
    with pytest.raises(CrosswordSearchError) as error:
        build_crossword(compatible_pool, config=SolverConfig(max_nodes=1))
    assert error.value.reason == "budget_exhausted"
    assert error.value.stats.nodes_explored == 1


def test_boundary_and_overlap_rules() -> None:
    grid = empty_grid()
    assert is_legal_placement(grid, "CAT", "across", 0, 0)
    assert is_legal_placement(grid, "DOG", "down", 0, 2)
    grid[0][0:3] = list("CAT")
    assert not is_legal_placement(grid, "CAR", "across", 0, 0)
    assert not is_legal_placement(grid, "DOG", "across", 1, 0)


def test_legal_placement_generation_includes_boundary_starts() -> None:
    placements = generate_legal_placements(
        empty_grid(), candidate("edge", "CAT"), require_crossing=False
    )
    assert any(placement.row == 0 and placement.col == 0 for placement in placements)
    assert any(placement.direction == "down" and placement.row == 0 for placement in placements)


def test_backtracking_recovers_from_a_bad_first_candidate(compatible_pool) -> None:
    decoy = candidate("aaa-decoy", "ZZZ")
    result = build_crossword([decoy, *compatible_pool], seed=3)
    assert len(result.placements) == 8
    assert result.stats.backtracks > 0


def test_deterministic_reproducibility(compatible_pool) -> None:
    first = build_crossword(compatible_pool, seed=21)
    second = build_crossword(compatible_pool, seed=21)
    assert first.puzzle.model_dump(mode="json") == second.puzzle.model_dump(mode="json")
    assert first.placements == second.placements
    assert first.stats.nodes_explored == second.stats.nodes_explored
    assert first.stats.backtracks == second.stats.backtracks


def test_layout_enumerator_returns_distinct_valid_layouts(compatible_pool) -> None:
    result = build_crossword_layouts(
        compatible_pool, max_layouts=5, config=SolverConfig(max_nodes=20_000, max_seconds=3)
    )
    assert 1 <= len(result.layouts) <= 5
    assert len({tuple(item.puzzle.grid) for item in result.layouts}) == len(result.layouts)
    for layout in result.layouts:
        validate_puzzle_structure(layout.puzzle)


def test_layout_enumerator_is_reproducible(compatible_pool) -> None:
    config = SolverConfig(max_nodes=20_000, max_seconds=3)
    first = build_crossword_layouts(compatible_pool, max_layouts=5, config=config)
    second = build_crossword_layouts(compatible_pool, max_layouts=5, config=config)
    assert [item.puzzle.grid for item in first.layouts] == [
        item.puzzle.grid for item in second.layouts
    ]


@given(st.integers(min_value=0, max_value=3))
def test_any_successful_seed_produces_a_structurally_valid_puzzle(seed: int) -> None:
    compatible_pool = [
        candidate(str(index), answer)
        for index, answer in enumerate(
            "TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER".split()
        )
    ]
    result = build_crossword(compatible_pool, seed=seed)
    validate_puzzle_structure(result.puzzle)
