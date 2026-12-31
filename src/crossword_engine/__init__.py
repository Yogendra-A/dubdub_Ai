"""Core data contracts and validation for the crossword engine."""

from .models import (
    Attempt,
    EvaluationRecord,
    PlayTrace,
    PrivatePuzzle,
    PublicEntry,
    PublicPuzzle,
    PuzzleWord,
    SourceMetadata,
    SubmissionPuzzle,
    WordObservation,
)
from .news import (
    CorpusCompleteness,
    CorpusValidationError,
    DailyNewsCorpus,
    NewsArticle,
    PlayerArticle,
    canonical_url,
    check_corpus_completeness,
    classify_topic,
    content_digest,
    deduplicate_articles,
    filter_articles_for_persona,
)
from .news_cache import (
    CorpusCache,
    CorpusCacheExpired,
    CorpusCacheMiss,
    load_corpus_json,
    save_corpus_json,
)
from .public_view import build_public_view, reveal_entry
from .validation import StructuralValidationError, validate_puzzle_structure

__all__ = [
    "Attempt",
    "EvaluationRecord",
    "PlayTrace",
    "PrivatePuzzle",
    "PublicEntry",
    "PublicPuzzle",
    "PuzzleWord",
    "SourceMetadata",
    "StructuralValidationError",
    "SubmissionPuzzle",
    "WordObservation",
    "build_public_view",
    "canonical_url",
    "check_corpus_completeness",
    "classify_topic",
    "content_digest",
    "CorpusCache",
    "CorpusCacheExpired",
    "CorpusCacheMiss",
    "CorpusCompleteness",
    "CorpusValidationError",
    "DailyNewsCorpus",
    "deduplicate_articles",
    "filter_articles_for_persona",
    "load_corpus_json",
    "NewsArticle",
    "PlayerArticle",
    "reveal_entry",
    "save_corpus_json",
    "validate_puzzle_structure",
]
