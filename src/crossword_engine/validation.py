"""Independent crossword structural validation."""

from collections import deque

from .grid import GRID_SIZE, GridRun, derive_runs
from .models import PrivatePuzzle


class StructuralValidationError(ValueError):
    """Raised when a puzzle violates an independent structural invariant."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _connected_cells(grid: list[str]) -> bool:
    cells = {
        (row, col) for row in range(GRID_SIZE) for col in range(GRID_SIZE) if grid[row][col] != "#"
    }
    if not cells:
        return False
    seen: set[tuple[int, int]] = set()
    queue = deque([next(iter(cells))])
    while queue:
        row, col = queue.popleft()
        if (row, col) in seen or (row, col) not in cells:
            continue
        seen.add((row, col))
        queue.extend(((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)))
    return seen == cells


def _run_key(run: GridRun) -> tuple[str, int, int, str]:
    return run.direction, run.row, run.col, run.answer


def validate_puzzle_structure(puzzle: PrivatePuzzle) -> None:
    """Validate grid dimensions, slots, numbering, intersections, and connectivity.

    The official checker remains authoritative for submission validation. This validator is
    intentionally independent and is used before gameplay to catch structural errors early.
    """

    errors: list[str] = []
    if len(puzzle.grid) != GRID_SIZE or any(len(row) != GRID_SIZE for row in puzzle.grid):
        errors.append("grid must contain exactly nine rows of nine characters")
        raise StructuralValidationError(errors)

    derived = derive_runs(puzzle.grid)
    listed = {word.id: word for word in puzzle.words}

    if len(puzzle.words) != 8 or len(listed) != 8:
        errors.append("puzzle must contain exactly eight unique word ids")
    if len({word.answer for word in puzzle.words}) != len(puzzle.words):
        errors.append("answers must be unique")

    short_runs = [run.id for run in derived if len(run.answer) < 3]
    if short_runs:
        errors.append(f"runs shorter than three letters: {', '.join(short_runs)}")

    expected_keys = {run.id: (run.direction, run.row, run.col, run.answer) for run in derived}
    actual_keys = {
        word.id: (word.direction, word.row, word.col, word.answer) for word in puzzle.words
    }
    if set(expected_keys) != set(actual_keys):
        errors.append("word ids do not match independently derived grid slots")
    for word_id in sorted(set(expected_keys) | set(actual_keys)):
        if expected_keys.get(word_id) != actual_keys.get(word_id):
            errors.append(f"grid and word metadata disagree for {word_id}")

    if not _connected_cells(puzzle.grid):
        errors.append("all letter cells must be connected")

    if errors:
        raise StructuralValidationError(errors)
