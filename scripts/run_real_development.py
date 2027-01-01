"""Run one explicit real-news development demonstration; never changes providers implicitly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crossword_engine.creator import Creator, CreatorConfig, CreatorError
from crossword_engine.llm import LLMError
from crossword_engine.models import SubmissionPuzzle
from crossword_engine.news import filter_articles_for_persona
from crossword_engine.news_cache import load_corpus_json
from crossword_engine.player import (
    DeterministicRetrievalPlayer,
    FixedPersonaPlayer,
    PlayerConfig,
    PlayerInfrastructureError,
    PrivateEvaluator,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--player-provider", choices=("gemini", "groq", "retrieval"), default="gemini"
    )
    parser.add_argument("--player-model")
    args = parser.parse_args()

    corpus = load_corpus_json(args.corpus)
    creator_config = CreatorConfig.from_env()
    creator_config = CreatorConfig(
        llm_config=creator_config.llm_config,
        extraction_batch_size=2,
        max_candidates=40,
        clue_directness=creator_config.clue_directness,
        max_clue_retries=creator_config.max_clue_retries,
        solver_config=creator_config.solver_config,
    )
    creator = Creator(config=creator_config)
    try:
        result = creator.create(corpus, puzzle_id="development-1")
    except (CreatorError, LLMError) as error:
        print(f"creator infrastructure failure: {error}")
        return 2
    checkpoint = args.output.with_suffix(".creator.json")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(
        json.dumps(
            {
                "private_puzzle": result.private_puzzle.model_dump(mode="json"),
                "public_puzzle": result.public_puzzle.model_dump(mode="json"),
                "diagnostics": result.diagnostics.model_dump(mode="json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    player_model = args.player_model or (
        "gemini-3.5-flash-lite" if args.player_provider == "gemini" else "openai/gpt-oss-20b"
    )
    player_config = (
        None
        if args.player_provider == "retrieval"
        else PlayerConfig(provider=args.player_provider, model=player_model)
    )
    plays = []
    reports = []
    for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        player = (
            DeterministicRetrievalPlayer()
            if args.player_provider == "retrieval"
            else FixedPersonaPlayer(player_config)
        )
        try:
            played = player.play(
                result.public_puzzle,
                filter_articles_for_persona(corpus, persona),
                persona,
                PrivateEvaluator(result.private_puzzle),
            )
        except PlayerInfrastructureError as error:
            print(f"{persona}: infrastructure failure: {error}")
            return 2
        plays.append(played.trace)
        reports.append(
            {
                "persona": persona,
                "words_solved": played.trace.words_solved,
                "gave_up": played.trace.gave_up,
                "token_report": played.token_report.__dict__,
            }
        )
    submission = SubmissionPuzzle(**result.private_puzzle.model_dump(), plays=plays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(submission.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "date": str(corpus.news_date),
                "provider": args.player_provider,
                "creator_tokens": result.diagnostics.tokens.model_dump(),
                "clues": {word.id: word.clue for word in result.private_puzzle.words},
                "players": reports,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
