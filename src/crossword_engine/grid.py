"""Grid run derivation used by independent structural validation."""

from dataclasses import dataclass

GRID_SIZE = 9


@dataclass(frozen=True)
class GridRun:
    id: str
    direction: str
    row: int
    col: int
    answer: str


def _cell(grid: list[str], row: int, col: int) -> str:
    if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
        return grid[row][col]
    return "#"


def derive_runs(grid: list[str]) -> list[GridRun]:
    """Derive the same crossword runs as the official checker."""

    runs: list[GridRun] = []
    number = 0
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if _cell(grid, row, col) == "#":
                continue
            starts: list[tuple[str, int, int]] = []
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if (
                    _cell(grid, row - dr, col - dc) == "#"
                    and _cell(grid, row + dr, col + dc) != "#"
                ):
                    starts.append((direction, dr, dc))
            if not starts:
                continue
            number += 1
            for direction, dr, dc in starts:
                letters: list[str] = []
                current_row, current_col = row, col
                while _cell(grid, current_row, current_col) != "#":
                    letters.append(_cell(grid, current_row, current_col))
                    current_row += dr
                    current_col += dc
                runs.append(
                    GridRun(
                        id=f"{number}{direction[0].upper()}",
                        direction=direction,
                        row=row + 1,
                        col=col + 1,
                        answer="".join(letters),
                    )
                )
    return runs
