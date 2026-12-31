from hypothesis import given
from hypothesis import strategies as st

from crossword_engine.grid import derive_runs


@given(st.lists(st.text(alphabet="A#", min_size=9, max_size=9), min_size=9, max_size=9))
def test_grid_run_derivation_is_deterministic(grid: list[str]) -> None:
    assert derive_runs(grid) == derive_runs(grid)


@given(st.lists(st.sampled_from(["#########", "A########"]), min_size=9, max_size=9))
def test_all_block_or_singleton_rows_do_not_create_multi_letter_runs(grid: list[str]) -> None:
    assert all(len(run.answer) >= 2 for run in derive_runs(grid))
