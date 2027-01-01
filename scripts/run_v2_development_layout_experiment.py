"""Run the zero-token V2 layout experiment on the preserved November 27 puzzle."""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from crossword_engine.crossword import SolverConfig, build_crossword_layouts  # noqa: E402
from crossword_engine.learner import (
    AdaptivePolicy,
    calibration_report,
    feedback_from_player_results,
)  # noqa: E402

# ruff: noqa: E402
from crossword_engine.models import CandidateAnswer, PrivatePuzzle, SubmissionPuzzle
from crossword_engine.news_cache import load_corpus_json  # noqa: E402
from crossword_engine.player import DeterministicRetrievalPlayer, PrivateEvaluator  # noqa: E402
from crossword_engine.public_view import build_public_view  # noqa: E402
from crossword_engine.sequential import SequentialDifficultyEstimator  # noqa: E402
from crossword_engine.training import PERSONAS, _official_checker_errors  # noqa: E402
from crossword_engine.validation import validate_puzzle_structure  # noqa: E402


def main() -> int:
    source_path = ROOT / "data/real/development-2026-11-27.creator.json"
    corpus_path = ROOT / "data/real/2026-11-27.json"
    output = ROOT / "runs/v2-development-layout-experiment"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    original = PrivatePuzzle.model_validate(source["private_puzzle"])
    corpus = load_corpus_json(corpus_path)
    candidates = [
        CandidateAnswer(
            candidate_id=f"development:{word.answer}",
            answer=word.answer,
            clue=word.clue,
            topic=word.topic,
            source=word.source,
        )
        for word in original.words
    ]
    policy = AdaptivePolicy.model_validate_json(
        (ROOT / "runs/official-training-2027-01-02-v2/policies/learned_frozen.json").read_text(
            encoding="utf-8"
        )
    )
    started = time.perf_counter()
    layouts = build_crossword_layouts(
        candidates,
        puzzle_id="development-2026-11-27-v2-layout",
        news_date=date(2026, 11, 27),
        config=SolverConfig(max_nodes=100_000, max_seconds=5),
        max_layouts=20,
    )
    layout_generation_ms = (time.perf_counter() - started) * 1000
    estimator = SequentialDifficultyEstimator()
    creator_candidates = _creator_candidates(candidates, corpus)
    planned = []
    all_layouts = [(0, original)] + [
        (index, layout.puzzle)
        for index, layout in enumerate(layouts.layouts, start=1)
        if tuple(layout.puzzle.grid) != tuple(original.grid)
    ]
    for index, puzzle in all_layouts:
        validate_puzzle_structure(puzzle)
        started = time.perf_counter()
        estimate = estimator.estimate(puzzle, creator_candidates, policy)
        planning_ms = (time.perf_counter() - started) * 1000
        planned.append(
            {
                "index": index,
                "puzzle": puzzle,
                "estimate": estimate,
                "planning_ms": planning_ms,
            }
        )

    results = []
    for item in planned:
        started = time.perf_counter()
        public = build_public_view(item["puzzle"])
        players = {
            persona: DeterministicRetrievalPlayer().play(
                public,
                _articles_for_persona(corpus, persona),
                persona,
                PrivateEvaluator(item["puzzle"]),
            )
            for persona in PERSONAS
        }
        player_ms = (time.perf_counter() - started) * 1000
        submission = SubmissionPuzzle(
            **item["puzzle"].model_dump(),
            plays=[players[persona].trace for persona in PERSONAS],
        )
        checker_errors = _official_checker_errors(submission)
        feedback = feedback_from_player_results(
            puzzle=item["puzzle"],
            candidates=creator_candidates,
            results=players,
            round_id=f"v2-development-layout-{item['index']:02d}",
            clue_directness=policy.clue_directness,
        )
        calibration = calibration_report(feedback)
        results.append(
            {
                "index": item["index"],
                "answers": [word.answer for word in item["puzzle"].words],
                "grid": item["puzzle"].grid,
                "predicted_joint_loss": item["estimate"].joint_expected_loss,
                "predicted_loss": item["estimate"].expected_loss,
                "score_distribution": item["estimate"].score_distribution,
                "actual_scores": calibration.solved,
                "actual_joint_loss": calibration.mean_loss,
                "target_personas": calibration.personas_in_target,
                "checker_errors": checker_errors,
                "planning_ms": item["planning_ms"],
                "player_ms": player_ms,
                "states_explored": item["estimate"].states_explored,
            }
        )
        _write_json(
            output / f"layout-{item['index']:02d}.json",
            {
                "private_puzzle": item["puzzle"].model_dump(mode="json"),
                "public_puzzle": public.model_dump(mode="json"),
                "submission": submission.model_dump(mode="json"),
                "summary": results[-1],
            },
        )
    summary = {
        "status": "development_only",
        "source_puzzle": str(source_path),
        "corpus": str(corpus_path),
        "original_answers": [word.answer for word in original.words],
        "original_clues_and_sources_preserved": True,
        "layout_count": len(results),
        "layout_generation_ms": layout_generation_ms,
        "search_nodes": layouts.stats.nodes_explored,
        "search_exhausted": layouts.search_exhausted,
        "predicted_vs_actual_rank_correlation": _spearman(
            [item["predicted_joint_loss"] for item in results],
            [item["actual_joint_loss"] for item in results],
        ),
        "all_checkers_passed": all(not item["checker_errors"] for item in results),
        "layouts": results,
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _creator_candidates(candidates: list[CandidateAnswer], corpus):
    articles = {str(article.url): article for article in corpus.articles}
    return [_candidate_with_features(item, articles[str(item.source.url)]) for item in candidates]


def _candidate_with_features(item: CandidateAnswer, article):
    from crossword_engine.creator import CandidateFeatures, CreatorCandidate

    normalized_answer = re.sub(r"[^a-z]", "", item.answer.casefold())
    normalized_title = re.sub(r"[^a-z]", "", article.title.casefold())
    headline = normalized_answer in normalized_title
    familiarity = max(
        0.0, min(1.0, (0.55 if headline else 0.35) - max(0, len(item.answer) - 6) * 0.04)
    )
    return CreatorCandidate(
        candidate=item,
        evidence=item.clue,
        features=CandidateFeatures(
            topic=item.topic,
            answer_length=len(item.answer),
            headline_visibility=headline,
            source_article_id=article.article_id,
            answer_type="headline_term" if headline else "body_term",
            estimated_familiarity=round(familiarity, 3),
        ),
    )


def _articles_for_persona(corpus, persona):
    from crossword_engine.news import filter_articles_for_persona

    return filter_articles_for_persona(corpus, persona)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_rank = _rank(left)
    right_rank = _rank(right)
    mean_left = sum(left_rank) / len(left_rank)
    mean_right = sum(right_rank) / len(right_rank)
    numerator = sum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left_rank, right_rank, strict=False)
    )
    denominator_left = sum((a - mean_left) ** 2 for a in left_rank) ** 0.5
    denominator_right = sum((b - mean_right) ** 2 for b in right_rank) ** 0.5
    return (
        numerator / (denominator_left * denominator_right)
        if denominator_left and denominator_right
        else None
    )


def _rank(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + end - 1) / 2 + 1
        for index in range(cursor, end):
            ranks[ordered[index][0]] = rank
        cursor = end
    return ranks


if __name__ == "__main__":
    raise SystemExit(main())
