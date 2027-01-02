import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

from crossword_engine.creator import (
    CandidateBatchResponse,
    ClueBatchResponse,
    ClueItem,
    Creator,
    CreatorConfig,
    ExtractedCandidate,
    clue_is_grounded,
    default_candidate_score,
)
from crossword_engine.crossword import SolverConfig
from crossword_engine.learner import (
    AdaptiveLearner,
    AdaptivePolicy,
    FeatureObservation,
    RoundFeedback,
)
from crossword_engine.llm import LLMResult, TokenUsage
from crossword_engine.news import DailyNewsCorpus, NewsArticle, content_digest

ANSWERS = "TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER".split()
ALTERNATE_ANSWERS = "CRICKET PLANET IDEAL ENERGY LORRY CIRCLE RATER PEOPLE".split()


class FakeLLM:
    def __init__(self, responses: list[BaseModel]) -> None:
        self.responses = iter(responses)
        self.calls = 0
        self.prompts: list[str] = []

    def generate(self, prompt: str, response_model: type[BaseModel]) -> LLMResult:
        self.calls += 1
        self.prompts.append(prompt)
        response = next(self.responses)
        return LLMResult(
            data=response_model.model_validate(response.model_dump()),
            provider="groq",
            model="openai/gpt-oss-20b",
            latency_ms=1,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )


def make_corpus(answers: list[str] = ANSWERS) -> DailyNewsCorpus:
    articles = []
    for index, answer in enumerate(answers):
        title = f"{answer} headline report"
        body = (
            f"The {answer.lower()} story was reported in this synthetic fixture. "
            "Specific event details support this report."
        )
        url = f"https://example.test/news/{index}"
        articles.append(
            NewsArticle(
                article_id=f"article-{index}",
                title=title,
                url=url,
                publisher="Synthetic fixture only",
                published_at=datetime(2025, 11, 10, 12, tzinfo=UTC),
                news_date=date(2025, 11, 10),
                topic=(
                    "sports" if index < 2 else "entertainment" if index < 4 else "current_affairs"
                ),
                body=body,
                source_kind="other",
                content_hash=content_digest(title, body, url),
            )
        )
    return DailyNewsCorpus(
        corpus_id="creator-fixture",
        news_date=date(2025, 11, 10),
        provider="synthetic-fixture",
        retrieved_at=datetime(2025, 11, 10, 13, tzinfo=UTC),
        articles=articles,
    )


def extraction_response(
    corpus: DailyNewsCorpus, answers: list[str] = ANSWERS
) -> CandidateBatchResponse:
    return CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id=f"article-{index}",
                answer=answer,
                evidence_quote=corpus.articles[index].title,
            )
            for index, answer in enumerate(answers)
        ]
    )


def clue_response(ids: list[str]) -> ClueBatchResponse:
    return ClueBatchResponse(
        [ClueItem(candidate_id=identifier, clue="specific event details") for identifier in ids]
    )


def make_creator(fake: FakeLLM, **kwargs) -> Creator:
    kwargs.setdefault("clue_cache_path", Path(tempfile.mkdtemp()) / "clue_cache.json")
    adaptive_policy = kwargs.pop("adaptive_policy", None)
    candidate_scorer = kwargs.pop("candidate_scorer", None)
    extraction_batch_size = kwargs.pop("extraction_batch_size", 8)
    config = CreatorConfig(
        extraction_batch_size=extraction_batch_size,
        solver_config=SolverConfig(max_nodes=100_000, max_seconds=5),
        **kwargs,
    )
    return Creator(
        config=config,
        llm=fake,
        adaptive_policy=adaptive_policy,
        candidate_scorer=candidate_scorer,
    )


def test_creator_builds_grounded_private_and_masked_public_outputs() -> None:
    corpus = make_corpus()
    fake = FakeLLM(
        [
            extraction_response(corpus),
            clue_response([f"article-{i}:{a}" for i, a in enumerate(ANSWERS)]),
        ]
    )

    result = make_creator(fake).create(corpus, puzzle_id="fixture-puzzle")

    assert len(result.private_puzzle.words) == 8
    assert all(word.clue == "specific event details" for word in result.private_puzzle.words)
    public_dump = result.public_puzzle.model_dump()
    assert "answer" not in str(public_dump)
    assert "source" not in str(public_dump)
    assert result.diagnostics.tokens.total_tokens == 40
    assert result.diagnostics.operation_tokens["extraction"].api_requests == 1
    assert result.diagnostics.operation_tokens["clue"].api_requests == 1
    assert len(result.provenance) == 8


def test_creator_handles_an_alternate_synthetic_pool_and_layout(sample_puzzle) -> None:
    corpus = make_corpus(ALTERNATE_ANSWERS)
    identifiers = [f"article-{i}:{answer}" for i, answer in enumerate(ALTERNATE_ANSWERS)]
    fake = FakeLLM(
        [
            extraction_response(corpus, ALTERNATE_ANSWERS),
            clue_response(identifiers),
        ]
    )

    result = make_creator(fake).create(corpus, puzzle_id="alternate-fixture")

    assert len(result.private_puzzle.words) == 8
    assert result.private_puzzle.grid != sample_puzzle.grid
    assert {word.answer for word in result.private_puzzle.words} == set(ALTERNATE_ANSWERS)


def test_extraction_rejects_unsupported_and_invalid_source_references() -> None:
    corpus = make_corpus()
    response = CandidateBatchResponse(
        [
            ExtractedCandidate(article_id="article-0", answer="UNSEEN", evidence_quote="headline"),
            ExtractedCandidate(article_id="missing", answer="TRAILER", evidence_quote="headline"),
        ]
    )
    fake = FakeLLM([response])
    creator = make_creator(fake)

    candidates, rejected = creator.extract_candidates(corpus)

    assert candidates == []
    assert rejected["unsupported_answer"] == 1
    assert rejected["invalid_source_reference"] == 1


def test_duplicate_candidates_are_rejected() -> None:
    corpus = make_corpus()
    response = CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id="article-0", answer="TRAILER", evidence_quote=corpus.articles[0].title
            ),
            ExtractedCandidate(
                article_id="article-1", answer="TRAILER", evidence_quote=corpus.articles[1].title
            ),
        ]
    )
    creator = make_creator(FakeLLM([response]))

    _, rejected = creator.extract_candidates(corpus)

    assert rejected["duplicate_candidate"] == 1


def test_generic_reporting_terms_are_rejected() -> None:
    corpus = make_corpus()
    response = CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id="article-0", answer="HEADLINE", evidence_quote=corpus.articles[0].title
            )
        ]
    )

    _, rejected = make_creator(FakeLLM([response])).extract_candidates(corpus)

    assert rejected["generic_candidate"] == 1


def test_vague_answers_are_rejected() -> None:
    corpus = make_corpus()
    response = CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id="article-0", answer="YEARS", evidence_quote=corpus.articles[0].title
            ),
            ExtractedCandidate(
                article_id="article-1", answer="FUND", evidence_quote=corpus.articles[1].title
            ),
            ExtractedCandidate(
                article_id="article-2", answer="ONLINE", evidence_quote=corpus.articles[2].title
            ),
            ExtractedCandidate(
                article_id="article-3", answer="RULES", evidence_quote=corpus.articles[3].title
            ),
        ]
    )

    _, rejected = make_creator(FakeLLM([response])).extract_candidates(corpus)

    assert rejected["vague_candidate"] == 4


def test_invalid_clue_is_retried_only_for_the_invalid_entry() -> None:
    corpus = make_corpus()
    extraction = extraction_response(corpus)
    identifiers = [f"article-{i}:{answer}" for i, answer in enumerate(ANSWERS)]
    first = ClueBatchResponse(
        [
            ClueItem(
                candidate_id=identifier, clue=("TRAILER" if i == 0 else "specific event details")
            )
            for i, identifier in enumerate(identifiers)
        ]
    )
    second = ClueBatchResponse(
        [ClueItem(candidate_id=identifiers[0], clue="specific event details")]
    )
    fake = FakeLLM([extraction, first, second])

    result = make_creator(fake).create(corpus)

    assert fake.calls == 3
    assert result.diagnostics.clue_batches == 2
    assert result.diagnostics.clue_retries == 1
    assert all(answer in fake.prompts[1] for answer in ANSWERS)


def test_clue_leakage_and_grounding_are_rejected() -> None:
    corpus = make_corpus()
    candidate = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates
    extracted, _ = candidate(corpus)

    assert clue_is_grounded("TRAILER headline", extracted[0]) is False
    assert clue_is_grounded("specific event details about trailers", extracted[0]) is False
    assert clue_is_grounded("specific event details about contrailer", extracted[0]) is True
    assert clue_is_grounded("headline report story", extracted[0]) is False
    assert clue_is_grounded("specific event details", extracted[0]) is True
    assert (
        clue_is_grounded(
            "specific event details about WICKET",
            extracted[0],
            forbidden_answers={"TRAILER", "WICKET"},
        )
        is False
    )


def test_clues_are_cached_by_answer_evidence_and_directness_across_creators(tmp_path) -> None:
    corpus = make_corpus()
    extraction = extraction_response(corpus)
    identifiers = [f"article-{i}:{answer}" for i, answer in enumerate(ANSWERS)]
    fake = FakeLLM([extraction, clue_response(identifiers)])
    cache_path = tmp_path / "clue_cache.json"
    creator = make_creator(fake, clue_cache_path=cache_path)
    selected, _ = creator.extract_candidates(corpus)

    first = creator.generate_clues(selected)
    second_creator = make_creator(FakeLLM([]), clue_cache_path=cache_path)
    second = second_creator.generate_clues(selected)

    assert first == second
    assert fake.calls == 2
    assert second_creator._usage.cache_hits == 8
    assert second_creator._usage.operation_report()["clue"].cache_hits == 8
    assert cache_path.is_file()


def test_cached_clue_is_rejected_when_another_answer_makes_it_leak(tmp_path) -> None:
    corpus = make_corpus()
    extracted, _ = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates(corpus)
    cache_path = tmp_path / "clue_cache.json"
    first_id = extracted[0].candidate_id
    leaking_response = ClueBatchResponse(
        [ClueItem(candidate_id=first_id, clue="specific event details about WICKET")]
    )
    first_creator = make_creator(
        FakeLLM([leaking_response]),
        clue_cache_path=cache_path,
    )
    first_creator.generate_clues([extracted[0]])

    second_fake = FakeLLM([clue_response([item.candidate_id for item in extracted[:2]])])
    second_creator = make_creator(second_fake, clue_cache_path=cache_path)
    clues = second_creator.generate_clues(extracted[:2])

    assert second_fake.calls == 1
    assert clues[first_id] == "specific event details"
    assert second_creator._usage.cache_hits == 0


def test_creator_does_not_fail_on_topic_coverage_and_logs_counts() -> None:
    corpus = make_corpus()
    extracted, _ = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates(corpus)
    sports_only = [
        item.model_copy(update={"features": item.features.model_copy(update={"topic": "sports"})})
        for item in extracted
    ]

    identifiers = [item.candidate_id for item in sports_only]
    creator = make_creator(FakeLLM([clue_response(identifiers)]))
    result = creator.create_from_candidates(corpus, sports_only, puzzle_id="unbalanced")

    assert result.diagnostics.topic_counts == {"sports": 8}


def test_feature_score_is_deterministic_and_headline_visible_is_preferred() -> None:
    corpus = make_corpus()
    fake = FakeLLM([extraction_response(corpus)])
    candidates, _ = make_creator(fake).extract_candidates(corpus)

    assert all(item.features.headline_visibility for item in candidates)
    assert default_candidate_score(candidates[1]) > default_candidate_score(candidates[0])


def test_headline_prior_does_not_swamp_adaptive_score() -> None:
    corpus = make_corpus()
    extracted, _ = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates(corpus)
    headline = extracted[0].model_copy(
        update={"features": extracted[0].features.model_copy(update={"headline_visibility": True})}
    )
    body = extracted[1].model_copy(
        update={"features": extracted[1].features.model_copy(update={"headline_visibility": False})}
    )
    assert default_candidate_score(headline) - default_candidate_score(body) < 0.2


def test_adaptive_policy_changes_creator_clue_configuration(tmp_path) -> None:
    corpus = make_corpus()
    fake = FakeLLM(
        [
            extraction_response(corpus),
            clue_response([f"article-{i}:{a}" for i, a in enumerate(ANSWERS)]),
        ]
    )
    creator = Creator(
        config=CreatorConfig(
            extraction_batch_size=8,
            clue_cache_path=tmp_path / "clue_cache.json",
            solver_config=SolverConfig(max_nodes=100_000, max_seconds=5),
        ),
        llm=fake,
        adaptive_policy=AdaptivePolicy.initial().model_copy(update={"clue_directness": "direct"}),
    )

    creator.create(corpus)

    assert "direct clue" in fake.prompts[-1]


def test_production_creator_policy_changes_selection_and_clue_prompt() -> None:
    corpus = make_corpus()
    extracted, _ = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates(corpus)
    alternate = [
        item.model_copy(
            deep=True,
            update={
                "candidate": item.candidate.model_copy(
                    update={
                        "candidate_id": f"alternate:{item.candidate_id}",
                        "answer": answer,
                    }
                ),
                "features": item.features.model_copy(
                    update={"topic": "current_affairs", "source_article_id": "alternate"}
                ),
            },
        )
        for item, answer in zip(extracted, ALTERNATE_ANSWERS, strict=True)
    ]
    pool = extracted + alternate
    observations = [
        FeatureObservation(
            candidate_id=item.candidate_id,
            persona=persona,
            topic=item.features.topic,
            headline_visibility=True,
            answer_length=item.features.answer_length,
            clue_directness="moderate",
            attempted=item.features.topic == "current_affairs",
            solved=item.features.topic == "current_affairs",
        )
        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
        for item in pool
    ]
    learned_policy, _ = AdaptiveLearner().update(
        AdaptivePolicy.initial(learning_rate=1.0),
        RoundFeedback(
            round_id="integration",
            news_date=corpus.news_date,
            persona_solved={"sports_fan": 5, "entertainment_fan": 5, "current_affairs_fan": 5},
            gave_up={"sports_fan": 0, "entertainment_fan": 0, "current_affairs_fan": 0},
            observations=observations,
        ),
    )
    baseline_creator = make_creator(FakeLLM([]))
    learned_llm = FakeLLM([])
    learned_creator = make_creator(learned_llm)
    baseline = baseline_creator._select_crossword(pool, corpus.news_date, "baseline")[0]
    learned_creator.adaptive_policy = learned_policy.model_copy(
        update={"clue_directness": "direct"}
    )
    selected = learned_creator._select_crossword(pool, corpus.news_date, "learned")[0]

    assert {item.candidate.answer for item in baseline} != {
        item.candidate.answer for item in selected
    }
    clue_llm = FakeLLM([clue_response([item.candidate_id for item in selected])])
    learned_creator.llm = clue_llm
    learned_creator.generate_clues(selected)
    assert "direct clue" in clue_llm.prompts[0]


def test_pool_percentile_difficulty_selects_different_words() -> None:
    corpus = make_corpus()
    extracted, _ = make_creator(FakeLLM([extraction_response(corpus)])).extract_candidates(corpus)
    alternate = [
        item.model_copy(
            deep=True,
            update={
                "candidate": item.candidate.model_copy(
                    update={
                        "candidate_id": f"alternate:{item.candidate_id}",
                        "answer": answer,
                    }
                )
            },
        )
        for item, answer in zip(extracted, ALTERNATE_ANSWERS, strict=True)
    ]
    pool = [
        item.model_copy(
            update={
                "features": item.features.model_copy(
                    update={"estimated_familiarity": (index + 1) / 16}
                )
            }
        )
        for index, item in enumerate(extracted + alternate)
    ]

    class PoolPercentilePolicy(AdaptivePolicy):
        def accessibility_score(self, features) -> float:
            return features.estimated_familiarity

    easy_policy = PoolPercentilePolicy.model_validate(
        AdaptivePolicy.initial().model_copy(update={"global_difficulty": 0.0}).model_dump()
    )
    hard_policy = PoolPercentilePolicy.model_validate(
        AdaptivePolicy.initial().model_copy(update={"global_difficulty": 1.0}).model_dump()
    )
    easy = make_creator(FakeLLM([]), adaptive_policy=easy_policy, candidate_scorer=lambda _: 0.0)
    hard = make_creator(FakeLLM([]), adaptive_policy=hard_policy, candidate_scorer=lambda _: 0.0)

    easy_selected = easy._select_crossword(pool, corpus.news_date, "easy")[0]
    hard_selected = hard._select_crossword(pool, corpus.news_date, "hard")[0]

    assert {item.candidate.answer for item in easy_selected} != {
        item.candidate.answer for item in hard_selected
    }


def test_extraction_reads_later_topics_before_shared_candidate_cap():
    base_corpus = make_corpus(ANSWERS * 2).model_copy(
        update={
            "articles": tuple(
                article.model_copy(
                    update={
                        "topic": "sports" if index < 8 else "entertainment",
                        **(
                            {"title": "LATER headline", "body": "LATER later evidence"}
                            if index == 8
                            else {}
                        ),
                    }
                )
                for index, article in enumerate(make_corpus(ANSWERS * 2).articles)
            )
        }
    )
    corpus = base_corpus
    first_batch = CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id=f"article-{index}",
                answer=answer,
                evidence_quote=corpus.articles[index].title,
            )
            for index, answer in enumerate(ANSWERS)
        ]
    )
    later_batch = CandidateBatchResponse(
        [
            ExtractedCandidate(
                article_id="article-8", answer="LATER", evidence_quote=corpus.articles[8].title
            )
        ]
    )
    fake = FakeLLM([first_batch, later_batch])
    creator = make_creator(fake, max_candidates=8, extraction_batch_size=8)

    extracted, _ = creator.extract_candidates(corpus)

    assert len(extracted) == 8
    assert fake.calls == 2
    assert "article-8" in fake.prompts[1]
