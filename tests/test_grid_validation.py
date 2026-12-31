import pytest

from crossword_engine.validation import StructuralValidationError, validate_puzzle_structure


def test_sample_passes_independent_structure_validation(sample_puzzle) -> None:
    validate_puzzle_structure(sample_puzzle)


def test_wrong_answer_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.words[0].answer = "WRONG"
    with pytest.raises(StructuralValidationError, match="grid and word metadata"):
        validate_puzzle_structure(puzzle)


def test_disconnected_letter_component_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.grid[0] = "T#####W#A"
    with pytest.raises(StructuralValidationError, match="connected"):
        validate_puzzle_structure(puzzle)


def test_duplicate_word_id_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.words[1].id = puzzle.words[0].id
    with pytest.raises(StructuralValidationError, match="exactly eight"):
        validate_puzzle_structure(puzzle)


def test_short_run_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.grid[0] = "TR####W##"
    with pytest.raises(StructuralValidationError, match="shorter than three"):
        validate_puzzle_structure(puzzle)


def test_wrong_numbering_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.words[0].id = "99D"
    with pytest.raises(StructuralValidationError, match="word ids"):
        validate_puzzle_structure(puzzle)


def test_wrong_direction_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.words[0].direction = "across"
    with pytest.raises(StructuralValidationError, match="metadata"):
        validate_puzzle_structure(puzzle)


def test_intersection_letter_mismatch_is_rejected(sample_puzzle) -> None:
    puzzle = sample_puzzle.model_copy(deep=True)
    puzzle.grid[2] = "ALBUM#X##"
    with pytest.raises(StructuralValidationError, match="metadata"):
        validate_puzzle_structure(puzzle)
