"""Bounded backtracking construction of valid 9x9 crosswords."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from time import monotonic
from typing import Literal

from .grid import GRID_SIZE, derive_runs
from .models import CandidateAnswer, PrivatePuzzle, PuzzleWord
from .validation import validate_puzzle_structure

Direction = Literal["across", "down"]
CandidateRanker = Callable[[CandidateAnswer], float]
Grid = list[list[str | None]]


@dataclass(frozen=True)
class SolverConfig:
    max_nodes: int = 100_000
    max_seconds: float | None = None
    initial_placement_limit: int = 81

    def __post_init__(self) -> None:
        if self.max_nodes < 1:
            raise ValueError("max_nodes must be at least one")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive when provided")
        if self.initial_placement_limit < 1:
            raise ValueError("initial_placement_limit must be at least one")


@dataclass
class SolverStats:
    nodes_explored: int = 0
    placements_tried: int = 0
    backtracks: int = 0
    max_depth: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class CandidatePlacement:
    candidate_id: str
    answer: str
    direction: Direction
    row: int
    col: int
    overlap_count: int


@dataclass(frozen=True)
class SolverResult:
    puzzle: PrivatePuzzle
    placements: tuple[CandidatePlacement, ...]
    stats: SolverStats


@dataclass(frozen=True)
class LayoutCollectionResult:
    layouts: tuple[SolverResult, ...]
    stats: SolverStats
    search_exhausted: bool


class CandidatePoolError(ValueError):
    """Raised before search when the candidate pool violates basic invariants."""


class CrosswordSearchError(RuntimeError):
    """Raised when a bounded search cannot return a crossword."""

    def __init__(self, reason: str, stats: SolverStats, diagnostics: str) -> None:
        self.reason = reason
        self.stats = stats
        self.diagnostics = diagnostics
        super().__init__(f"{reason}: {diagnostics}")


def empty_grid() -> Grid:
    return [[None for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]


def _in_bounds(row: int, col: int, length: int, direction: Direction) -> bool:
    end_row = row + (length - 1 if direction == "down" else 0)
    end_col = col + (length - 1 if direction == "across" else 0)
    return (
        0 <= row < GRID_SIZE
        and 0 <= col < GRID_SIZE
        and end_row < GRID_SIZE
        and end_col < GRID_SIZE
    )


def _step(direction: Direction) -> tuple[int, int]:
    return (0, 1) if direction == "across" else (1, 0)


def _perpendicular_step(direction: Direction) -> tuple[int, int]:
    return (1, 0) if direction == "across" else (0, 1)


def _cell(grid: Grid, row: int, col: int) -> str | None:
    if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
        return grid[row][col]
    return None


def _placement_details(
    grid: Grid,
    answer: str,
    direction: Direction,
    row: int,
    col: int,
    *,
    require_crossing: bool,
) -> tuple[bool, int]:
    """Check crossing, adjacency, and collinear-overlap rules for one placement."""

    if not _in_bounds(row, col, len(answer), direction):
        return False, 0
    dr, dc = _step(direction)
    pdr, pdc = _perpendicular_step(direction)
    before = (row - dr, col - dc)
    after = (row + dr * len(answer), col + dc * len(answer))
    if _cell(grid, *before) is not None or _cell(grid, *after) is not None:
        return False, 0

    overlap_count = 0
    for offset, letter in enumerate(answer):
        current_row = row + dr * offset
        current_col = col + dc * offset
        existing = grid[current_row][current_col]
        if existing is not None:
            if existing != letter:
                return False, 0
            same_before = _cell(grid, current_row - dr, current_col - dc)
            same_after = _cell(grid, current_row + dr, current_col + dc)
            if same_before is not None or same_after is not None:
                return False, 0
            overlap_count += 1
            continue

        if (
            _cell(grid, current_row - pdr, current_col - pdc) is not None
            or _cell(grid, current_row + pdr, current_col + pdc) is not None
        ):
            return False, 0

    if require_crossing and overlap_count == 0:
        return False, 0
    return True, overlap_count


def is_legal_placement(
    grid: Grid,
    answer: str,
    direction: Direction,
    row: int,
    col: int,
    *,
    require_crossing: bool = False,
) -> bool:
    """Expose placement validation for tests and creator diagnostics."""

    return _placement_details(
        grid,
        answer,
        direction,
        row,
        col,
        require_crossing=require_crossing,
    )[0]


def generate_legal_placements(
    grid: Grid,
    candidate: CandidateAnswer,
    *,
    require_crossing: bool,
) -> list[CandidatePlacement]:
    placements: list[CandidatePlacement] = []
    for direction in ("across", "down"):
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                legal, overlap_count = _placement_details(
                    grid,
                    candidate.answer,
                    direction,
                    row,
                    col,
                    require_crossing=require_crossing,
                )
                if legal:
                    placements.append(
                        CandidatePlacement(
                            candidate_id=candidate.candidate_id,
                            answer=candidate.answer,
                            direction=direction,
                            row=row,
                            col=col,
                            overlap_count=overlap_count,
                        )
                    )
    return placements


def _apply_placement(grid: Grid, placement: CandidatePlacement) -> Grid:
    updated = [row[:] for row in grid]
    dr, dc = _step(placement.direction)
    for offset, letter in enumerate(placement.answer):
        updated[placement.row + dr * offset][placement.col + dc * offset] = letter
    return updated


def _rank_placements(placements: list[CandidatePlacement]) -> list[CandidatePlacement]:
    return sorted(
        placements,
        key=lambda placement: (
            -placement.overlap_count,
            abs(placement.row - 4) + abs(placement.col - 4),
            placement.direction,
            placement.row,
            placement.col,
        ),
    )


def _prepare_candidates(candidates: list[CandidateAnswer]) -> None:
    if len(candidates) < 8:
        raise CandidatePoolError("candidate pool must contain at least eight answers")
    ids = [candidate.candidate_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise CandidatePoolError("candidate_id values must be unique")
    answers = [candidate.answer for candidate in candidates]
    if len(answers) != len(set(answers)):
        raise CandidatePoolError("candidate answers must be unique")


def _build_private_puzzle(
    grid: Grid,
    placements: tuple[CandidatePlacement, ...],
    candidates_by_id: dict[str, CandidateAnswer],
    *,
    puzzle_id: str,
    news_date: date,
) -> PrivatePuzzle:
    grid_rows = ["".join(cell or "#" for cell in row) for row in grid]
    placement_keys = {
        (placement.direction, placement.row + 1, placement.col + 1, placement.answer): placement
        for placement in placements
    }
    words: list[PuzzleWord] = []
    for run in derive_runs(grid_rows):
        placement = placement_keys.get((run.direction, run.row, run.col, run.answer))
        if placement is None:
            raise CrosswordSearchError(
                "internal_validation_failure",
                SolverStats(),
                f"derived run {run.id} was not one of the placed candidates",
            )
        candidate = candidates_by_id[placement.candidate_id]
        words.append(
            PuzzleWord(
                id=run.id,
                direction=run.direction,
                row=run.row,
                col=run.col,
                answer=run.answer,
                clue=candidate.clue,
                topic=candidate.topic,
                source=candidate.source,
            )
        )
    puzzle = PrivatePuzzle(puzzle_id=puzzle_id, news_date=news_date, grid=grid_rows, words=words)
    validate_puzzle_structure(puzzle)
    return puzzle


def build_crossword(
    candidates: list[CandidateAnswer],
    *,
    puzzle_id: str = "solver-demo",
    news_date: date = date(2000, 1, 1),
    config: SolverConfig | None = None,
    seed: int | None = None,
    candidate_score: CandidateRanker | None = None,
) -> SolverResult:
    """Build a valid 9x9 crossword using bounded depth-first backtracking.

    The optional score function only affects search order. It is deliberately kept outside
    the solver so a future adaptive creator can rank candidates without changing construction.
    """

    del seed  # The current search order is deterministic; retained for future policies.
    _prepare_candidates(candidates)
    config = config or SolverConfig()
    scores = {
        candidate.candidate_id: candidate_score(candidate) if candidate_score else 0.0
        for candidate in candidates
    }
    ordered_candidates = sorted(
        candidates,
        key=lambda candidate: (
            -scores[candidate.candidate_id],
            -len(candidate.answer),
            candidate.candidate_id,
        ),
    )
    candidates_by_id = {candidate.candidate_id: candidate for candidate in ordered_candidates}
    stats = SolverStats()
    started = monotonic()
    hit_budget = False
    solution: tuple[Grid, tuple[CandidatePlacement, ...]] | None = None

    def budget_exhausted() -> bool:
        return stats.nodes_explored >= config.max_nodes or (
            config.max_seconds is not None and monotonic() - started >= config.max_seconds
        )

    def search(
        grid: Grid,
        selected_ids: frozenset[str],
        placements: tuple[CandidatePlacement, ...],
    ) -> bool:
        nonlocal hit_budget, solution
        stats.nodes_explored += 1
        stats.max_depth = max(stats.max_depth, len(placements))
        if budget_exhausted():
            hit_budget = True
            return False
        if len(placements) == 8:
            solution = grid, placements
            return True

        # Keep the partial layout connected. Any connected final crossword has an
        # ordering in which every entry after the first crosses an earlier entry.
        require_crossing = bool(placements)
        options: list[tuple[CandidateAnswer, list[CandidatePlacement]]] = []
        for candidate in ordered_candidates:
            if candidate.candidate_id in selected_ids:
                continue
            legal = generate_legal_placements(
                grid,
                candidate,
                require_crossing=require_crossing,
            )
            if legal:
                ranked = _rank_placements(legal)
                if not placements:
                    ranked = sorted(
                        ranked,
                        key=lambda placement: (
                            -placement.overlap_count,
                            placement.row,
                            placement.col,
                            0 if placement.direction == "down" else 1,
                        ),
                    )[: config.initial_placement_limit]
                options.append((candidate, ranked))
        if not placements:
            options.sort(
                key=lambda item: (
                    -scores[item[0].candidate_id],
                    -len(item[0].answer),
                    item[0].candidate_id,
                )
            )
        else:
            options.sort(
                key=lambda item: (
                    -scores[item[0].candidate_id],
                    -max(placement.overlap_count for placement in item[1]),
                    len(item[1]),
                    item[0].candidate_id,
                )
            )
        for candidate, legal_placements in options:
            for placement in legal_placements:
                stats.placements_tried += 1
                next_grid = _apply_placement(grid, placement)
                if search(
                    next_grid,
                    selected_ids | {candidate.candidate_id},
                    placements + (placement,),
                ):
                    return True
                stats.backtracks += 1
                if hit_budget:
                    return False
        return False

    search(empty_grid(), frozenset(), tuple())
    stats.elapsed_seconds = monotonic() - started
    if solution is None:
        reason: Literal["budget_exhausted", "impossible_candidate_pool"] = (
            "budget_exhausted" if hit_budget else "impossible_candidate_pool"
        )
        raise CrosswordSearchError(
            reason,
            stats,
            f"searched {stats.nodes_explored} nodes for eight connected entries; "
            f"placements tried={stats.placements_tried}",
        )

    solved_grid, solved_placements = solution
    puzzle = _build_private_puzzle(
        solved_grid,
        solved_placements,
        candidates_by_id,
        puzzle_id=puzzle_id,
        news_date=news_date,
    )
    return SolverResult(puzzle=puzzle, placements=solved_placements, stats=stats)


def build_crossword_layouts(
    candidates: list[CandidateAnswer],
    *,
    puzzle_id: str = "solver-demo",
    news_date: date = date(2000, 1, 1),
    config: SolverConfig | None = None,
    seed: int | None = None,
    candidate_score: CandidateRanker | None = None,
    max_layouts: int = 10,
) -> LayoutCollectionResult:
    """Enumerate bounded, distinct layouts without changing the V1 search path."""

    del seed
    if max_layouts < 1:
        raise ValueError("max_layouts must be at least one")
    _prepare_candidates(candidates)
    config = config or SolverConfig()
    scores = {
        candidate.candidate_id: candidate_score(candidate) if candidate_score else 0.0
        for candidate in candidates
    }
    ordered_candidates = sorted(
        candidates,
        key=lambda candidate: (
            -scores[candidate.candidate_id],
            -len(candidate.answer),
            candidate.candidate_id,
        ),
    )
    candidates_by_id = {candidate.candidate_id: candidate for candidate in ordered_candidates}
    stats = SolverStats()
    started = monotonic()
    hit_budget = False
    layouts: list[SolverResult] = []
    signatures: set[tuple[str, ...]] = set()

    def budget_exhausted() -> bool:
        return stats.nodes_explored >= config.max_nodes or (
            config.max_seconds is not None and monotonic() - started >= config.max_seconds
        )

    def search(
        grid: Grid,
        selected_ids: frozenset[str],
        placements: tuple[CandidatePlacement, ...],
    ) -> None:
        nonlocal hit_budget
        stats.nodes_explored += 1
        stats.max_depth = max(stats.max_depth, len(placements))
        if budget_exhausted():
            hit_budget = True
            return
        if len(layouts) >= max_layouts:
            return
        if len(placements) == 8:
            puzzle = _build_private_puzzle(
                grid,
                placements,
                candidates_by_id,
                puzzle_id=puzzle_id,
                news_date=news_date,
            )
            signature = tuple(puzzle.grid)
            if signature not in signatures:
                signatures.add(signature)
                layouts.append(SolverResult(puzzle=puzzle, placements=placements, stats=stats))
            return

        require_crossing = bool(placements)
        options: list[tuple[CandidateAnswer, list[CandidatePlacement]]] = []
        for candidate in ordered_candidates:
            if candidate.candidate_id in selected_ids:
                continue
            legal = generate_legal_placements(grid, candidate, require_crossing=require_crossing)
            if legal:
                ranked = _rank_placements(legal)
                if not placements:
                    ranked = sorted(
                        ranked,
                        key=lambda placement: (
                            -placement.overlap_count,
                            placement.row,
                            placement.col,
                            0 if placement.direction == "down" else 1,
                        ),
                    )[: config.initial_placement_limit]
                options.append((candidate, ranked))
        if not placements:
            options.sort(
                key=lambda item: (
                    -scores[item[0].candidate_id],
                    -len(item[0].answer),
                    item[0].candidate_id,
                )
            )
        else:
            options.sort(
                key=lambda item: (
                    -scores[item[0].candidate_id],
                    -max(placement.overlap_count for placement in item[1]),
                    len(item[1]),
                    item[0].candidate_id,
                )
            )
        for candidate, legal_placements in options:
            for placement in legal_placements:
                stats.placements_tried += 1
                search(
                    _apply_placement(grid, placement),
                    selected_ids | {candidate.candidate_id},
                    placements + (placement,),
                )
                stats.backtracks += 1
                if hit_budget or len(layouts) >= max_layouts:
                    return

    search(empty_grid(), frozenset(), tuple())
    stats.elapsed_seconds = monotonic() - started
    if not layouts:
        reason: Literal["budget_exhausted", "impossible_candidate_pool"] = (
            "budget_exhausted" if hit_budget else "impossible_candidate_pool"
        )
        raise CrosswordSearchError(
            reason,
            stats,
            f"searched {stats.nodes_explored} nodes for eight connected entries; "
            f"placements tried={stats.placements_tried}",
        )
    return LayoutCollectionResult(layouts=tuple(layouts), stats=stats, search_exhausted=hit_budget)
