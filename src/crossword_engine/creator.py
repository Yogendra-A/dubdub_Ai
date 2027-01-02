"""News-grounded candidate extraction, crossword creation, and clue generation."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .config import LLMConfig
from .crossword import CrosswordSearchError, SolverConfig, build_crossword
from .llm import LLMClient, LLMResult
from .models import CandidateAnswer, PrivatePuzzle, PublicPuzzle, SourceMetadata, Topic
from .news import DailyNewsCorpus, NewsArticle
from .public_view import build_public_view
from .validation import validate_puzzle_structure

logger = logging.getLogger(__name__)


class ExtractedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class CandidateBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[ExtractedCandidate] = Field(max_length=20)

    def __init__(self, value=None, **data):
        if value is not None:
            data["candidates"] = value
        super().__init__(**data)


class ClueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    clue: str = Field(min_length=3, max_length=180)


class ClueBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clues: list[ClueItem] = Field(max_length=8)

    def __init__(self, value=None, **data):
        if value is not None:
            data["clues"] = value
        super().__init__(**data)


AnswerType = Literal["headline_term", "body_term"]

_GENERIC_CANDIDATES = {
    "about",
    "article",
    "development",
    "fixture",
    "headline",
    "news",
    "reported",
    "report",
    "story",
    "synthetic",
}
_VAGUE_ANSWERS = {"YEARS", "FUND", "ONLINE", "RULES"}
_LOW_INFORMATION_TERMS = {
    "country",
    "event",
    "government",
    "indian",
    "minister",
    "nation",
    "people",
    "state",
    "world",
}
_GENERIC_CLUE_PHRASES = ("headline report", "news report", "story about")


class CandidateFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: Topic
    answer_length: int = Field(ge=3, le=9)
    headline_visibility: bool
    source_article_id: str = Field(min_length=1)
    answer_type: AnswerType
    estimated_familiarity: float = Field(ge=0.0, le=1.0)


class CreatorCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate: CandidateAnswer
    evidence: str = Field(min_length=1)
    features: CandidateFeatures

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id


class TokenReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    api_requests: int = Field(ge=0)
    retries: int = Field(ge=0)
    cache_hits: int = Field(ge=0)


class CreatorDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_count: int = Field(ge=0)
    extraction_batches: int = Field(ge=0)
    extracted_candidates: int = Field(ge=0)
    accepted_candidates: int = Field(ge=0)
    rejected_candidates: dict[str, int]
    clue_batches: int = Field(ge=0)
    clue_retries: int = Field(ge=0)
    solver_nodes: int = Field(ge=0)
    solver_backtracks: int = Field(ge=0)
    topic_counts: dict[str, int] = Field(default_factory=dict)
    solver_recovery: list[dict[str, int | float | str | bool]] = Field(default_factory=list)
    tokens: TokenReport
    operation_tokens: dict[str, TokenReport]


@dataclass(frozen=True)
class CreatorResult:
    private_puzzle: PrivatePuzzle
    public_puzzle: PublicPuzzle
    candidates: tuple[CreatorCandidate, ...]
    provenance: dict[str, SourceMetadata]
    diagnostics: CreatorDiagnostics


class StructuredGenerator(Protocol):
    def generate(self, prompt: str, response_model: type[BaseModel]) -> LLMResult: ...


class CreatorError(RuntimeError):
    """Raised when creator input, grounding, clue generation, or construction fails."""

    def __init__(self, reason: str, diagnostics: str) -> None:
        self.reason = reason
        self.diagnostics = diagnostics
        super().__init__(f"{reason}: {diagnostics}")


@dataclass(frozen=True)
class CreatorConfig:
    llm_config: LLMConfig = field(
        default_factory=lambda: LLMConfig(
            provider="groq", model="openai/gpt-oss-20b", temperature=0.0, max_output_tokens=1536
        )
    )
    extraction_batch_size: int = 2
    max_candidates: int = 50
    clue_directness: str = "moderate"
    max_clue_retries: int = 2
    clue_cache_path: Path = Path("data/cache/clue_cache.json")
    solver_config: SolverConfig = field(
        default_factory=lambda: SolverConfig(max_nodes=100_000, max_seconds=10.0)
    )

    def __post_init__(self) -> None:
        if self.extraction_batch_size < 1:
            raise ValueError("extraction_batch_size must be positive")
        if self.max_candidates < 8:
            raise ValueError("max_candidates must be at least eight")
        if self.max_clue_retries < 0:
            raise ValueError("max_clue_retries must not be negative")
        if self.clue_directness not in {"indirect", "moderate", "direct"}:
            raise ValueError("clue_directness must be indirect, moderate, or direct")

    @classmethod
    def from_env(cls) -> CreatorConfig:
        """Load creator settings while defaulting to the approved Groq model."""

        import os

        provider = os.getenv("CREATOR_LLM_PROVIDER", "groq")
        model = os.getenv("CREATOR_LLM_MODEL", "openai/gpt-oss-20b")
        output_tokens = int(os.getenv("CREATOR_MAX_OUTPUT_TOKENS", "1536"))
        llm_config = LLMConfig.from_env(provider=provider).model_copy(
            update={"model": model, "max_output_tokens": output_tokens}
        )
        return cls(llm_config=llm_config)


class Creator:
    """Create one grounded private/public puzzle from one validated daily corpus."""

    def __init__(
        self,
        *,
        config: CreatorConfig | None = None,
        llm: StructuredGenerator | None = None,
        candidate_scorer: Callable[[CreatorCandidate], float] | None = None,
        adaptive_policy=None,
    ) -> None:
        self.config = config or CreatorConfig()
        self.llm = llm or LLMClient(self.config.llm_config)
        self.candidate_scorer = candidate_scorer or default_candidate_score
        self.adaptive_policy = adaptive_policy
        self._usage = _UsageAccumulator()
        self._solver_recovery: list[dict[str, int | float | str | bool]] = []
        self._clue_cache: dict[tuple[str, str, str], str] = _load_clue_cache(
            self.config.clue_cache_path
        )

    def create(
        self, corpus: DailyNewsCorpus, *, puzzle_id: str = "creator-puzzle"
    ) -> CreatorResult:
        if not corpus.articles:
            raise CreatorError("empty_corpus", "at least one news article is required")

        candidates, rejected = self.extract_candidates(corpus)
        if len(candidates) < 8:
            raise CreatorError(
                "insufficient_candidates",
                f"accepted {len(candidates)} grounded candidates; eight are required",
            )
        return self.create_from_candidates(
            corpus, candidates, puzzle_id=puzzle_id, rejected=rejected
        )

    def create_from_candidates(
        self,
        corpus: DailyNewsCorpus,
        candidates: Sequence[CreatorCandidate],
        *,
        puzzle_id: str = "creator-puzzle",
        rejected: Counter[str] | None = None,
    ) -> CreatorResult:
        """Create from a previously validated pool without repeating extraction."""
        candidates = list(candidates)
        self._solver_recovery = []
        if len(candidates) < 8:
            raise CreatorError(
                "insufficient_candidates",
                f"accepted {len(candidates)} grounded candidates; eight are required",
            )
        selected, base_puzzle = self._select_crossword(candidates, corpus.news_date, puzzle_id)
        topic_counts = Counter(item.features.topic for item in selected)
        logger.info("selected topic counts: %s", dict(topic_counts))
        clues = self.generate_clues(selected)
        private = _apply_clues(base_puzzle, selected, clues)
        validate_puzzle_structure(private)
        public = build_public_view(private)
        diagnostics = CreatorDiagnostics(
            article_count=len(corpus.articles),
            extraction_batches=self._usage.extraction_batches,
            extracted_candidates=self._usage.extracted_candidates,
            accepted_candidates=len(candidates),
            rejected_candidates=dict(rejected or {}),
            clue_batches=self._usage.clue_batches,
            clue_retries=self._usage.clue_retries,
            solver_nodes=self._usage.solver_nodes,
            solver_backtracks=self._usage.solver_backtracks,
            topic_counts=dict(topic_counts),
            solver_recovery=list(self._solver_recovery),
            tokens=self._usage.report(),
            operation_tokens=self._usage.operation_report(),
        )
        provenance = {item.candidate_id: item.candidate.source for item in selected}
        return CreatorResult(
            private_puzzle=private,
            public_puzzle=public,
            candidates=tuple(candidates),
            provenance=provenance,
            diagnostics=diagnostics,
        )

    def extract_candidates(
        self, corpus: DailyNewsCorpus
    ) -> tuple[list[CreatorCandidate], Counter[str]]:
        articles = corpus.articles
        accepted: list[CreatorCandidate] = []
        rejected: Counter[str] = Counter()
        seen_answers: set[str] = set()
        topics_to_read = {article.topic for article in articles}
        topics_read: set[str] = set()
        for start in range(0, len(articles), self.config.extraction_batch_size):
            batch = articles[start : start + self.config.extraction_batch_size]
            topics_read.update(article.topic for article in batch)
            remaining = max(1, self.config.max_candidates - len(accepted))
            prompt = _candidate_prompt(batch, remaining)
            response = self._generate(prompt, CandidateBatchResponse, operation="extraction")
            self._usage.extracted_candidates += len(response.data.candidates)
            by_id = {article.article_id: article for article in batch}
            for item in response.data.candidates:
                try:
                    candidate = _ground_candidate(item, by_id, seen_answers)
                except CreatorError as error:
                    rejected[error.reason] += 1
                    continue
                if len(accepted) >= self.config.max_candidates:
                    continue
                seen_answers.add(candidate.candidate.answer)
                accepted.append(candidate)
                if len(accepted) >= self.config.max_candidates and topics_to_read <= topics_read:
                    return accepted, rejected
        return accepted, rejected

    def generate_clues(self, selected: Sequence[CreatorCandidate]) -> dict[str, str]:
        pending = list(selected)
        clues: dict[str, str] = {}
        forbidden_answers = {item.candidate.answer for item in selected}
        for retry in range(self.config.max_clue_retries + 1):
            if not pending:
                return clues
            directness = (
                self.adaptive_policy.clue_directness
                if self.adaptive_policy is not None
                else self.config.clue_directness
            )
            uncached: list[CreatorCandidate] = []
            for candidate in pending:
                cache_key = (candidate.candidate.answer, candidate.evidence, directness)
                cached = self._clue_cache.get(cache_key)
                if cached is not None and clue_is_grounded(
                    cached, candidate, forbidden_answers=forbidden_answers
                ):
                    clues[candidate.candidate_id] = cached
                    self._usage.cache_hit("clue")
                else:
                    uncached.append(candidate)
            pending = uncached
            if not pending:
                return clues
            prompt = _clue_prompt(
                pending, directness, forbidden_answers=forbidden_answers
            )
            response = self._generate(prompt, ClueBatchResponse, operation="clue")
            returned = {item.candidate_id: item.clue for item in response.data.clues}
            next_pending: list[CreatorCandidate] = []
            for candidate in pending:
                clue = returned.get(candidate.candidate_id)
                if clue is not None and clue_is_grounded(
                    clue, candidate, forbidden_answers=forbidden_answers
                ):
                    normalized_clue = clue.strip()
                    clues[candidate.candidate_id] = normalized_clue
                    self._clue_cache[
                        (candidate.candidate.answer, candidate.evidence, directness)
                    ] = normalized_clue
                    _save_clue_cache(self.config.clue_cache_path, self._clue_cache)
                else:
                    next_pending.append(candidate)
            if next_pending and retry < self.config.max_clue_retries:
                self._usage.clue_retries += 1
            pending = next_pending
        if pending:
            raise CreatorError(
                "clue_generation_failed",
                f"no grounded clue after bounded retries for {len(pending)} selected answers",
            )
        return clues

    def _select_crossword(
        self, candidates: list[CreatorCandidate], news_date: date, puzzle_id: str
    ) -> tuple[list[CreatorCandidate], PrivatePuzzle]:
        by_id = {item.candidate_id: item for item in candidates}
        pool_access_scores = (
            [self.adaptive_policy.accessibility_score(item.features) for item in candidates]
            if self.adaptive_policy is not None
            else None
        )

        def score(candidate: CandidateAnswer) -> float:
            return (
                self.candidate_scorer(by_id[candidate.candidate_id])
                + 0.01 * (_quality_adjustment(by_id[candidate.candidate_id], candidates))
                + _topic_balance_adjustment(by_id[candidate.candidate_id], candidates)
                + (
                    self.adaptive_policy.score_candidate(
                        by_id[candidate.candidate_id].features,
                        pool_access_scores=pool_access_scores,
                    )
                    if self.adaptive_policy is not None
                    else 0.0
                )
            )

        prepared = [
            item.candidate.model_copy(update={"clue": "Pending clue"}) for item in candidates
        ]
        last_error: CrosswordSearchError | None = None
        for multiplier in (1, 2, 5, 10):
            config = replace(
                self.config.solver_config,
                max_nodes=self.config.solver_config.max_nodes * multiplier,
                max_seconds=(
                    min(self.config.solver_config.max_seconds * multiplier, 60.0)
                    if self.config.solver_config.max_seconds is not None
                    else None
                ),
            )
            try:
                result = build_crossword(
                    prepared,
                    puzzle_id=puzzle_id,
                    news_date=news_date,
                    config=config,
                    candidate_score=score,
                )
            except CrosswordSearchError as error:
                last_error = error
                self._solver_recovery.append(
                    {
                        "multiplier": multiplier,
                        "status": "failed",
                        "reason": error.reason,
                        "nodes": error.stats.nodes_explored,
                        "backtracks": error.stats.backtracks,
                        "elapsed_seconds": error.stats.elapsed_seconds,
                    }
                )
                if error.reason != "budget_exhausted":
                    raise
                continue
            self._solver_recovery.append(
                {
                    "multiplier": multiplier,
                    "status": "success",
                    "reason": "valid_layout",
                    "nodes": result.stats.nodes_explored,
                    "backtracks": result.stats.backtracks,
                    "elapsed_seconds": result.stats.elapsed_seconds,
                }
            )
            break
        else:
            if last_error is not None:
                raise last_error
            raise CreatorError("solver_failed", "solver recovery produced no result")
        self._usage.solver_nodes = result.stats.nodes_explored
        self._usage.solver_backtracks = result.stats.backtracks
        selected_ids = {placement.candidate_id for placement in result.placements}
        selected = [item for item in candidates if item.candidate_id in selected_ids]
        return selected, result.puzzle

    def _generate(self, prompt: str, response_model: type[BaseModel], *, operation: str):
        result = self.llm.generate(prompt, response_model)
        if operation == "extraction":
            self._usage.extraction_batches += 1
        else:
            self._usage.clue_batches += 1
        self._usage.add(result, operation)
        return result


def default_candidate_score(candidate: CreatorCandidate) -> float:
    """Small deterministic prior; adaptive accessibility remains dominant."""

    length_bonus = 0.2 if candidate.features.answer_length in {4, 5, 6} else 0.0
    headline_bonus = 0.1 if candidate.features.headline_visibility else 0.0
    return headline_bonus + length_bonus


def _quality_adjustment(candidate: CreatorCandidate, pool: Sequence[CreatorCandidate]) -> float:
    """Apply soft, non-adaptive preferences for informative and diverse entries."""

    answer = candidate.candidate.answer.casefold()
    score = -0.08 if answer in _LOW_INFORMATION_TERMS else 0.0
    if len(candidate.candidate.answer) <= 4:
        score -= 0.02
    for other in pool:
        if other.candidate_id == candidate.candidate_id:
            continue
        other_answer = other.candidate.answer.casefold()
        if len(answer) >= 4 and (answer in other_answer or other_answer in answer):
            score -= 0.06
    source_count = sum(
        item.features.source_article_id == candidate.features.source_article_id for item in pool
    )
    topic_count = sum(item.features.topic == candidate.features.topic for item in pool)
    score -= 0.01 * max(0, source_count - 2)
    score -= 0.005 * max(0, topic_count - 3)
    return score


def _topic_balance_adjustment(
    candidate: CreatorCandidate, pool: Sequence[CreatorCandidate]
) -> float:
    """Prefer candidates from less represented persona topics without imposing a quota."""

    required_topics = ("sports", "entertainment", "current_affairs")
    counts = Counter(item.features.topic for item in pool)
    if candidate.features.topic not in required_topics:
        return 0.0
    return 0.05 / max(1, counts[candidate.features.topic])


def normalize_answer(value: str) -> str:
    return re.sub(r"[^A-Za-z]", "", value).upper()


def clue_is_grounded(
    clue: str,
    candidate: CreatorCandidate,
    *,
    forbidden_answers: set[str] | None = None,
) -> bool:
    forbidden = forbidden_answers or {candidate.candidate.answer}
    if _contains_forbidden_answer(clue, forbidden):
        return False
    if any(phrase in clue.casefold() for phrase in _GENERIC_CLUE_PHRASES):
        return False
    clue_tokens = _meaningful_tokens(clue)
    evidence_tokens = _meaningful_tokens(candidate.evidence)
    return len(clue_tokens & evidence_tokens) >= 2


def _ground_candidate(
    item: ExtractedCandidate,
    articles: dict[str, NewsArticle],
    seen_answers: set[str],
) -> CreatorCandidate:
    article = articles.get(item.article_id)
    if article is None:
        raise CreatorError("invalid_source_reference", item.article_id)
    answer = normalize_answer(item.answer)
    if not re.fullmatch(r"[A-Z]{3,9}", answer):
        raise CreatorError("invalid_answer_format", answer or "empty")
    if answer.casefold() in _GENERIC_CANDIDATES:
        raise CreatorError("generic_candidate", answer)
    if answer in _VAGUE_ANSWERS:
        raise CreatorError("vague_candidate", answer)
    if answer in seen_answers:
        raise CreatorError("duplicate_candidate", answer)
    article_text = _normalized_text(f"{article.title} {article.body}")
    if answer.casefold() not in article_text:
        raise CreatorError("unsupported_answer", answer)
    if not _quote_in_article(item.evidence_quote, article):
        raise CreatorError("invalid_evidence", article.article_id)
    supporting_evidence = f"{item.evidence_quote} {_article_evidence(article)}"
    headline_visible = answer.casefold() in _normalized_text(article.title)
    candidate_id = f"{article.article_id}:{answer}"
    features = CandidateFeatures(
        topic=article.topic,
        answer_length=len(answer),
        headline_visibility=headline_visible,
        source_article_id=article.article_id,
        answer_type="headline_term" if headline_visible else "body_term",
        estimated_familiarity=_familiarity(answer, headline_visible),
    )
    return CreatorCandidate(
        candidate=CandidateAnswer(
            candidate_id=candidate_id,
            answer=answer,
            clue="Pending clue",
            topic=article.topic,
            source=SourceMetadata(
                title=article.title,
                url=str(article.url),
                published_date=article.news_date,
            ),
        ),
        evidence=supporting_evidence,
        features=features,
    )


def _candidate_prompt(articles: Sequence[NewsArticle], remaining: int) -> str:
    evidence = [
        {
            "article_id": article.article_id,
            "topic": article.topic,
            "title": article.title,
            "evidence": _article_evidence(article),
        }
        for article in articles
    ]
    payload = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    return (
        "Return JSON only as an object with a candidates array; each item has article_id, "
        "answer, and evidence_quote. Extract at most "
        f"{max(0, min(8, remaining))} exact 3-9 letter terms from these records. "
        "Answers must occur in the supplied evidence after normalization. Do not invent "
        f"facts; preserve article IDs and quote exact evidence. Records={payload}"
    )


def _clue_prompt(
    candidates: Sequence[CreatorCandidate],
    directness: str,
    *,
    forbidden_answers: Sequence[str],
) -> str:
    items = [
        {
            "candidate_id": item.candidate_id,
            "answer": item.candidate.answer,
            "evidence": item.evidence,
        }
        for item in candidates
    ]
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return (
        "Return JSON only as an object with a clues array; each item has candidate_id and "
        f"clue. Write one concise {directness} clue for each item. Use only the evidence, "
        "make each clue natural and specific to the reported event, avoid generic wording, "
        "never reveal or spell any forbidden word, including simple plurals, and preserve "
        "candidate_id. Forbidden words="
        f"{','.join(sorted(forbidden_answers))}. Items={payload}"
    )


def _article_evidence(article: NewsArticle, limit: int = 600) -> str:
    body = re.split(r"(?<=[.!?])\s+", article.body.strip())
    return " ".join([article.title, *body[:2]])[:limit]


def _quote_in_article(quote: str, article: NewsArticle) -> bool:
    return _normalized_text(quote) in _normalized_text(f"{article.title} {article.body}")


def _normalized_text(value: str) -> str:
    return re.sub(r"[^a-z]", "", value.casefold())


def _meaningful_tokens(value: str) -> set[str]:
    stopwords = {"the", "and", "for", "with", "from", "that", "this", "into", "about"}
    return {
        token.casefold()
        for token in re.findall(r"[A-Za-z]{4,}", value)
        if token.casefold() not in stopwords
    }


def _contains_forbidden_answer(clue: str, forbidden_answers: Sequence[str]) -> bool:
    clue_words = {token.casefold() for token in re.findall(r"[A-Za-z]+", clue)}
    forbidden_words = {
        form
        for answer in forbidden_answers
        for form in (answer.casefold(), f"{answer.casefold()}s")
    }
    return bool(clue_words & forbidden_words)


def _load_clue_cache(path: Path) -> dict[tuple[str, str, str], str]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("clues", [])
        return {
            (item["answer"], item["evidence"], item["directness"]): item["clue"]
            for item in entries
            if all(key in item for key in ("answer", "evidence", "directness", "clue"))
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        logger.warning("ignoring unreadable clue cache %s: %s", path, error)
        return {}


def _save_clue_cache(path: Path, cache: dict[tuple[str, str, str], str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "clues": [
            {
                "answer": answer,
                "evidence": evidence,
                "directness": directness,
                "clue": clue,
            }
            for (answer, evidence, directness), clue in sorted(cache.items())
        ],
    }
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _familiarity(answer: str, headline_visible: bool) -> float:
    base = 0.55 if headline_visible else 0.35
    length_penalty = max(0, len(answer) - 6) * 0.04
    return round(max(0.0, min(1.0, base - length_penalty)), 3)


def _apply_clues(
    puzzle: PrivatePuzzle, selected: Sequence[CreatorCandidate], clues: dict[str, str]
) -> PrivatePuzzle:
    candidate_by_answer = {item.candidate.answer: item for item in selected}
    words = [
        word.model_copy(update={"clue": clues[candidate_by_answer[word.answer].candidate_id]})
        for word in puzzle.words
    ]
    return puzzle.model_copy(update={"words": words})


class _UsageAccumulator:
    def __init__(self) -> None:
        self.input_tokens: int | None = 0
        self.output_tokens: int | None = 0
        self.reasoning_tokens: int | None = 0
        self.total_tokens: int | None = 0
        self.api_requests = 0
        self.retries = 0
        self.cache_hits = 0
        self.extraction_batches = 0
        self.extracted_candidates = 0
        self.clue_batches = 0
        self.clue_retries = 0
        self.solver_nodes = 0
        self.solver_backtracks = 0
        self.operation_tokens: dict[str, TokenReport] = {}

    def add(self, result: LLMResult, operation: str) -> None:
        self.api_requests += result.request_count
        self.retries += result.retry_count
        self.input_tokens = _sum_optional(self.input_tokens, result.usage.prompt_tokens)
        self.output_tokens = _sum_optional(self.output_tokens, result.usage.completion_tokens)
        self.reasoning_tokens = _sum_optional(self.reasoning_tokens, result.usage.reasoning_tokens)
        self.total_tokens = _sum_optional(self.total_tokens, result.usage.total_tokens)
        previous = self.operation_tokens.get(
            operation, TokenReport(api_requests=0, retries=0, cache_hits=0)
        )
        self.operation_tokens[operation] = TokenReport(
            input_tokens=_sum_optional(previous.input_tokens, result.usage.prompt_tokens),
            output_tokens=_sum_optional(previous.output_tokens, result.usage.completion_tokens),
            total_tokens=_sum_optional(previous.total_tokens, result.usage.total_tokens),
            api_requests=previous.api_requests + result.request_count,
            retries=previous.retries + result.retry_count,
            cache_hits=previous.cache_hits,
        )

    def cache_hit(self, operation: str) -> None:
        self.cache_hits += 1
        previous = self.operation_tokens.get(
            operation, TokenReport(api_requests=0, retries=0, cache_hits=0)
        )
        self.operation_tokens[operation] = previous.model_copy(
            update={"cache_hits": previous.cache_hits + 1}
        )

    def report(self) -> TokenReport:
        return TokenReport(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            total_tokens=self.total_tokens,
            api_requests=self.api_requests,
            retries=self.retries,
            cache_hits=self.cache_hits,
        )

    def operation_report(self) -> dict[str, TokenReport]:
        return dict(self.operation_tokens)


def _sum_optional(left: int | None, right: int | None) -> int | None:
    if left is None or right is None:
        return None
    return left + right
