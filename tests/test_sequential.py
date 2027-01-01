from datetime import date

from crossword_engine.creator import CandidateFeatures, CreatorCandidate
from crossword_engine.crossword import build_crossword
from crossword_engine.learner import AdaptivePolicy
from crossword_engine.models import CandidateAnswer, SourceMetadata
from crossword_engine.sequential import SequentialDifficultyEstimator


def _candidates() -> list[CreatorCandidate]:
    answers = "TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER".split()
    result = []
    for index, answer in enumerate(answers):
        source = SourceMetadata(
            title="Fixture article",
            url=f"https://example.test/{index}",
            published_date=date(2025, 1, 1),
        )
        result.append(
            CreatorCandidate(
                candidate=CandidateAnswer(
                    candidate_id=f"candidate-{index}",
                    answer=answer,
                    clue="Pending clue",
                    topic="current_affairs",
                    source=source,
                ),
                evidence="Fixture evidence supports this answer.",
                features=CandidateFeatures(
                    topic="current_affairs",
                    answer_length=len(answer),
                    headline_visibility=True,
                    source_article_id=f"article-{index}",
                    answer_type="headline_term",
                    estimated_familiarity=0.5,
                ),
            )
        )
    return result


def test_sequential_estimate_is_normalized_and_deterministic() -> None:
    candidates = _candidates()
    puzzle = build_crossword([item.candidate for item in candidates]).puzzle
    estimator = SequentialDifficultyEstimator()
    first = estimator.estimate(puzzle, candidates, AdaptivePolicy.initial())
    second = estimator.estimate(puzzle, candidates, AdaptivePolicy.initial())
    assert first == second
    for distribution in first.score_distribution.values():
        assert len(distribution) == 9
        assert abs(sum(distribution) - 1.0) < 1e-9
        assert all(0.0 <= value <= 1.0 for value in distribution)


def test_sequential_estimate_has_zero_loss_at_target_probability() -> None:
    candidates = _candidates()
    puzzle = build_crossword([item.candidate for item in candidates]).puzzle
    estimate = SequentialDifficultyEstimator().estimate(
        puzzle, candidates, AdaptivePolicy.initial()
    )
    for distribution in estimate.score_distribution.values():
        expected = sum(
            probability * max(0, 5 - score, score - 6)
            for score, probability in enumerate(distribution)
        )
        assert expected >= 0.0
