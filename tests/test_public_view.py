import json

import pytest

from crossword_engine.public_view import build_public_view, reveal_entry


def test_public_view_masks_all_letters_and_has_expected_entries(sample_puzzle) -> None:
    public = build_public_view(sample_puzzle)
    assert all(set(row) <= {"#", "."} for row in public.grid)
    assert len(public.entries) == 8
    assert all(not hasattr(entry, "answer") for entry in public.entries)


def test_public_view_serialization_contains_no_private_answer_or_source_metadata(
    sample_puzzle,
) -> None:
    public_json = json.dumps(build_public_view(sample_puzzle).model_dump(mode="json"))
    for word in sample_puzzle.words:
        assert word.answer not in public_json
        assert word.source.url not in public_json
        assert word.source.title not in public_json


def test_reveal_entry_preserves_only_legitimate_progress(sample_puzzle) -> None:
    public = build_public_view(sample_puzzle)
    revealed = reveal_entry(public, "1D", "TRAILER")

    assert revealed.grid[0][0] == "T"
    assert revealed.grid[1][0] == "R"
    assert revealed.grid[2][0] == "A"
    assert revealed.grid[2][1] == "."
    assert revealed.grid[0][6] == "."


def test_reveal_entry_rejects_conflicting_crossing(sample_puzzle) -> None:
    public = build_public_view(sample_puzzle)
    public = reveal_entry(public, "1D", "TRAILER")
    with pytest.raises(ValueError, match="conflicts"):
        reveal_entry(public, "3A", "XLBUM")
