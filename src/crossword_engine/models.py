"""Pydantic data contracts for private puzzles, public views, and gameplay."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

GridRow = Annotated[str, StringConstraints(pattern=r"[A-Z#]{9}")]
MaskedGridRow = Annotated[str, StringConstraints(pattern=r"[A-Z.#]{9}")]
Answer = Annotated[str, StringConstraints(pattern=r"[A-Z]{3,}")]
Topic = Literal["sports", "entertainment", "current_affairs", "other"]
Direction = Literal["across", "down"]
Persona = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SourceMetadata(StrictModel):
    title: str
    url: str
    published_date: date

    @field_validator("title", "url")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value


class PuzzleWord(StrictModel):
    id: str = Field(min_length=2)
    direction: Direction
    row: int = Field(ge=1, le=9)
    col: int = Field(ge=1, le=9)
    answer: Answer
    clue: str
    topic: Topic
    source: SourceMetadata

    @field_validator("id", "clue")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value


class CandidateAnswer(StrictModel):
    """Creator-side answer candidate retained before grid placement."""

    candidate_id: str = Field(min_length=1)
    answer: Answer
    clue: str
    topic: Topic
    source: SourceMetadata

    @field_validator("clue")
    @classmethod
    def non_empty_clue(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("clue must not be empty")
        return value


class Attempt(StrictModel):
    word: str = Field(min_length=1)
    guess: str


class PlayTrace(StrictModel):
    persona: Persona
    attempts: list[Attempt]
    gave_up: bool
    words_solved: int = Field(ge=0, le=8)


class PrivatePuzzle(StrictModel):
    """Puzzle truth retained by the creator/evaluator and never sent to the player."""

    puzzle_id: str = Field(min_length=1)
    news_date: date
    grid: list[GridRow] = Field(min_length=9, max_length=9)
    words: list[PuzzleWord] = Field(min_length=8, max_length=8)


class SubmissionPuzzle(PrivatePuzzle):
    """Official submission document, including the three persona play traces."""

    plays: list[PlayTrace] = Field(min_length=3, max_length=3)


class PublicEntry(StrictModel):
    """Player-visible entry metadata; deliberately contains no answer or source metadata."""

    id: str
    direction: Direction
    row: int = Field(ge=1, le=9)
    col: int = Field(ge=1, le=9)
    length: int = Field(ge=3, le=9)
    clue: str


class PublicPuzzle(StrictModel):
    """Masked puzzle view safe to pass to a player."""

    puzzle_id: str
    news_date: date
    grid: list[MaskedGridRow]
    entries: list[PublicEntry]


class WordObservation(StrictModel):
    persona: Persona
    word: str
    attempted: bool
    solved: bool
    incorrect_attempt_count: int = Field(ge=0)
    first_correct_attempt_index: int | None = Field(default=None, ge=0)


class EvaluationRecord(StrictModel):
    persona: Persona
    words_solved: int = Field(ge=0, le=8)
    gave_up: bool
    observations: list[WordObservation]
