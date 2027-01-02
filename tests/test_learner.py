from datetime import date

import pytest
from pydantic import ValidationError

from crossword_engine.learner import (
    AdaptiveLearner,
    AdaptivePolicy,
    FeatureObservation,
    PolicyStore,
    RoundFeedback,
    calibration_report,
)


def observations(*, attempted: bool, solved: bool, persona="sports_fan"):
    return [
        FeatureObservation(
            candidate_id="c1",
            persona=persona,
            topic="sports",
            headline_visibility=True,
            answer_length=5,
            clue_directness="moderate",
            attempted=attempted,
            solved=solved,
        )
    ]


def feedback(solved=(4, 5, 7), *, attempted=True, round_id="r1"):
    personas = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    all_observations = []
    for persona in personas:
        all_observations.extend(
            observations(attempted=attempted, solved=attempted, persona=persona)
        )
    return RoundFeedback(
        round_id=round_id,
        news_date=date(2026, 12, 1),
        persona_solved=dict(zip(personas, solved, strict=True)),
        gave_up={persona: int(value < 5) for persona, value in zip(personas, solved, strict=True)},
        observations=all_observations,
    )


def test_calibration_uses_interval_loss():
    report = calibration_report(feedback(solved=(4, 5, 7)))
    assert report.loss == {"sports_fan": 1, "entertainment_fan": 0, "current_affairs_fan": 1}
    assert report.mean_loss == pytest.approx(2 / 3)
    assert report.personas_in_target == 1


def test_ema_updates_attempt_and_conditional_solve_only_when_attempted():
    policy = AdaptivePolicy.initial()
    learner = AdaptiveLearner()
    updated, _ = learner.update(policy, feedback(solved=(5, 5, 5), attempted=True))
    stat = updated.persona_stats["sports_fan"].features["topic:sports"]
    assert stat.attempt_rate == pytest.approx(0.6)
    assert stat.solve_rate == pytest.approx(0.6)

    untouched, _ = learner.update(
        policy, feedback(solved=(5, 5, 5), attempted=False, round_id="r2")
    )
    stat = untouched.persona_stats["sports_fan"].features["topic:sports"]
    assert stat.attempt_rate == pytest.approx(0.4)
    assert stat.solve_rate == pytest.approx(0.5)


def test_majority_rule_changes_global_difficulty_once():
    policy = AdaptivePolicy.initial()
    updated, log = AdaptiveLearner().update(policy, feedback(solved=(4, 4, 6)))
    assert updated.global_difficulty == pytest.approx(0.5)
    assert not any(change.parameter == "global_difficulty" for change in log.parameters_changed)
    unchanged, _ = AdaptiveLearner().update(policy, feedback(solved=(4, 5, 7), round_id="r2"))
    assert unchanged.global_difficulty == policy.global_difficulty


def test_majority_rule_changes_difficulty_when_pool_percentile_moves():
    class CandidateAccessPolicy(AdaptivePolicy):
        def accessibility_score(self, features):
            return {"easy": 0.8, "hard": 0.2}[features.candidate_id]

    personas = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    observations = [
        FeatureObservation(
            candidate_id=candidate_id,
            persona=persona,
            topic="sports",
            headline_visibility=True,
            answer_length=5,
            clue_directness="moderate",
            attempted=True,
            solved=solved,
        )
        for persona in personas
        for candidate_id, solved in (("easy", True), ("hard", False))
    ]
    feedback_with_pool = RoundFeedback(
        round_id="percentile",
        news_date=date(2026, 12, 1),
        persona_solved={persona: 4 for persona in personas},
        gave_up={persona: 1 for persona in personas},
        observations=observations,
    )

    policy = CandidateAccessPolicy.model_validate(AdaptivePolicy.initial().model_dump())
    updated, log = AdaptiveLearner().update(policy, feedback_with_pool)

    assert updated.global_difficulty == pytest.approx(0.45)
    assert any(change.parameter == "global_difficulty" for change in log.parameters_changed)


def test_difficulty_uses_policy_accessibility_when_all_words_have_same_outcome():
    class TopicAccessPolicy(AdaptivePolicy):
        def accessibility_score(self, features):
            return {"sports": 0.2, "entertainment": 0.8}[features.topic]

    policy = TopicAccessPolicy.model_validate(AdaptivePolicy.initial().model_dump())
    personas = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    observations = [
        FeatureObservation(
            candidate_id=candidate_id,
            persona=persona,
            topic=topic,
            headline_visibility=True,
            answer_length=5,
            clue_directness="moderate",
            attempted=True,
            solved=True,
        )
        for persona in personas
        for candidate_id, topic in (("easy", "sports"), ("hard", "entertainment"))
    ]
    feedback_with_same_outcomes = RoundFeedback(
        round_id="same-outcomes",
        news_date=date(2026, 12, 1),
        persona_solved={persona: 4 for persona in personas},
        gave_up={persona: 1 for persona in personas},
        observations=observations,
    )

    updated, log = AdaptiveLearner().update(policy, feedback_with_same_outcomes)

    assert updated.global_difficulty == pytest.approx(0.45)
    assert any(change.parameter == "global_difficulty" for change in log.parameters_changed)


def test_difficulty_direction_changes_accessibility_ranking():
    class Features:
        topic = "sports"
        headline_visibility = True
        answer_length = 5
        clue_directness = "moderate"
        access = 0.2**0.5

    easy = AdaptivePolicy.initial().model_copy(update={"global_difficulty": 0.45})
    hard = AdaptivePolicy.initial().model_copy(update={"global_difficulty": 0.55})

    class AccessPolicy(AdaptivePolicy):
        def _estimate(self, features, persona, field):
            return features.access

    easy = AccessPolicy.model_validate(easy.model_dump())
    hard = AccessPolicy.model_validate(hard.model_dump())
    harder_candidate = Features()
    harder_candidate.access = 0.3**0.5
    assert easy.target_accessibility() > hard.target_accessibility()
    assert easy.score_candidate(harder_candidate) > easy.score_candidate(Features())
    assert hard.score_candidate(Features()) > hard.score_candidate(harder_candidate)


def test_policy_bounds_and_deterministic_updates():
    policy = AdaptivePolicy.initial()
    low = policy.model_copy(update={"global_difficulty": 0.0})
    updated, _ = AdaptiveLearner().update(low, feedback(solved=(4, 4, 4)))
    assert updated.global_difficulty == 0.0
    again, _ = AdaptiveLearner().update(low, feedback(solved=(4, 4, 4)))
    assert updated == again


def test_low_solve_majority_makes_clues_more_direct():
    policy = AdaptivePolicy.initial().model_copy(update={"clue_directness": "indirect"})
    updated, _ = AdaptiveLearner().update(policy, feedback(solved=(4, 4, 4)))
    assert updated.clue_directness == "moderate"

    direct, _ = AdaptiveLearner().update(updated, feedback(solved=(4, 4, 4), round_id="r2"))
    assert direct.clue_directness == "direct"


def test_high_solve_majority_makes_clues_less_direct():
    policy = AdaptivePolicy.initial().model_copy(update={"clue_directness": "direct"})
    updated, _ = AdaptiveLearner().update(policy, feedback(solved=(7, 7, 7)))
    assert updated.clue_directness == "moderate"

    indirect, _ = AdaptiveLearner().update(updated, feedback(solved=(7, 7, 7), round_id="r2"))
    assert indirect.clue_directness == "indirect"


def test_policy_store_atomic_round_trip_and_frozen_snapshot(tmp_path):
    store = PolicyStore(tmp_path / "policy.json")
    policy = AdaptivePolicy.initial()
    store.save(policy)
    assert store.load() == policy
    frozen = policy.freeze()
    with pytest.raises(ValidationError):
        frozen.global_difficulty = 0.8
    assert (tmp_path / "policy_snapshots" / "round-000.json").exists()


def test_candidate_score_changes_after_feature_learning():
    policy = AdaptivePolicy.initial()

    class Features:
        topic = "sports"
        headline_visibility = True
        answer_length = 5
        clue_directness = "moderate"

    before = policy.score_candidate(Features())
    updated, _ = AdaptiveLearner().update(policy, feedback(solved=(5, 5, 5)))
    after = updated.score_candidate(Features())
    assert after != before
