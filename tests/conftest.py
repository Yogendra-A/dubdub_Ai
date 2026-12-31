import json
from pathlib import Path

import pytest

from crossword_engine.models import SubmissionPuzzle


@pytest.fixture
def sample_path() -> Path:
    return Path(__file__).parents[1] / "sample_puzzle.json"


@pytest.fixture
def sample_puzzle(sample_path: Path) -> SubmissionPuzzle:
    return SubmissionPuzzle.model_validate(json.loads(sample_path.read_text(encoding="utf-8")))
