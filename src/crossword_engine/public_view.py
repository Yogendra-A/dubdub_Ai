"""Construction of the answer-free player view."""

from .grid import derive_runs
from .models import PrivatePuzzle, PublicEntry, PublicPuzzle


def build_public_view(puzzle: PrivatePuzzle) -> PublicPuzzle:
    """Return a masked puzzle containing no answer or private source metadata."""

    masked_grid = ["".join("#" if cell == "#" else "." for cell in row) for row in puzzle.grid]
    entries_by_id = {word.id: word for word in puzzle.words}
    entries: list[PublicEntry] = []
    for run in derive_runs(puzzle.grid):
        word = entries_by_id[run.id]
        entries.append(
            PublicEntry(
                id=word.id,
                direction=word.direction,
                row=word.row,
                col=word.col,
                length=len(word.answer),
                clue=word.clue,
            )
        )
    return PublicPuzzle(
        puzzle_id=puzzle.puzzle_id,
        news_date=puzzle.news_date,
        grid=masked_grid,
        entries=entries,
    )


def reveal_entry(public: PublicPuzzle, entry_id: str, answer: str) -> PublicPuzzle:
    """Reveal one already-verified answer while retaining all other cells as masked.

    The caller must perform private answer verification before calling this function. The
    public model stores only the resulting letters, not the private answer or source data.
    """

    entry = next((candidate for candidate in public.entries if candidate.id == entry_id), None)
    if entry is None:
        raise ValueError(f"unknown public entry: {entry_id}")
    if len(answer) != entry.length or not answer.isalpha() or not answer.isupper():
        raise ValueError("revealed answer must be uppercase letters matching the entry length")

    grid = [list(row) for row in public.grid]
    row_index, col_index = entry.row - 1, entry.col - 1
    row_step, col_step = (0, 1) if entry.direction == "across" else (1, 0)
    for offset, letter in enumerate(answer):
        row = row_index + row_step * offset
        col = col_index + col_step * offset
        if grid[row][col] == "#":
            raise ValueError("cannot reveal a letter in a block cell")
        if grid[row][col] not in {".", letter}:
            raise ValueError("revealed letter conflicts with an existing crossing letter")
        grid[row][col] = letter

    return public.model_copy(update={"grid": ["".join(row) for row in grid]})
