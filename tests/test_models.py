import pytest
from pydantic import ValidationError

from crossword_engine.models import PrivatePuzzle, PublicPuzzle


def test_sample_has_official_core_shape(sample_puzzle) -> None:
    assert sample_puzzle.puzzle_id == "final-1"
    assert sample_puzzle.news_date.isoformat() == "2026-12-30"
    assert len(sample_puzzle.grid) == 9
    assert len(sample_puzzle.words) == 8
    assert len(sample_puzzle.plays) == 3


def test_private_puzzle_rejects_extra_fields(sample_puzzle) -> None:
    payload = sample_puzzle.model_dump(mode="json")
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        PrivatePuzzle.model_validate(payload)


def test_public_puzzle_rejects_answer_field() -> None:
    with pytest.raises(ValidationError):
        PublicPuzzle.model_validate(
            {
                "puzzle_id": "x",
                "news_date": "2026-12-30",
                "grid": ["#########"] * 9,
                "entries": [],
                "answer": "LEAK",
            }
        )
