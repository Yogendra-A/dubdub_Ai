"""Synthetic benchmark for the provider-independent crossword solver."""

from __future__ import annotations

import json
from datetime import date
from time import perf_counter

from crossword_engine.crossword import SolverConfig, build_crossword
from crossword_engine.models import CandidateAnswer, SourceMetadata

CORE_ANSWERS = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
DECOYS = [
    "ORANGE",
    "PLANET",
    "GARDEN",
    "WINDOW",
    "PENCIL",
    "MARKET",
    "BRIDGE",
    "CANDLE",
    "POCKET",
    "SILVER",
    "MORNING",
    "CAPTAIN",
    "JOURNAL",
    "NETWORK",
    "PICTURE",
    "THUNDER",
    "VIOLET",
    "COMPASS",
    "LIBRARY",
    "HARVEST",
    "BOTTLE",
    "CIRCLE",
    "FOREST",
    "BUTTON",
    "MOUNTAIN",
    "RAINBOW",
    "SANDWICH",
    "NOTEBOOK",
    "SUNLIGHT",
    "BACKPACK",
    "KEYBOARD",
    "FIREPLACE",
    "TREASURE",
    "ELEPHANT",
    "HORIZON",
    "TELESCOPE",
    "WATERFALL",
    "BLUEBIRD",
    "CUPBOARD",
    "DOLPHIN",
    "FOUNTAIN",
    "GRASSLAND",
    "HOSPITAL",
    "ISLAND",
    "JELLYFISH",
    "KANGAROO",
    "LANDMARK",
    "MAGAZINE",
    "NEIGHBOR",
    "OCEAN",
    "PINEAPPLE",
    "QUARTER",
    "ROCKET",
    "SEASHELL",
    "TUNNEL",
    "UMBRELLA",
    "VILLAGE",
    "WHISTLE",
    "XYLOPHONE",
    "YELLOW",
    "ZEBRA",
    "ANCHOR",
    "BICYCLE",
    "CLOVER",
    "DIAMOND",
    "EAGLE",
    "FEATHER",
    "GUITAR",
    "HAMMER",
    "INSECT",
    "JACKET",
    "KETTLE",
    "LEMON",
    "MIRROR",
    "NUGGET",
    "ORBIT",
    "PARCEL",
    "QUILT",
    "RIVER",
    "SHADOW",
    "TRUMPET",
    "UNICORN",
    "VOLCANO",
    "WAGON",
    "YACHT",
    "ZIPPER",
    "APRICOT",
    "BLOSSOM",
    "CRYSTAL",
    "DRAGON",
    "ENGINE",
    "FLAMINGO",
    "GRAPE",
    "HELICOPTER",
    "IGLOO",
    "JOURNEY",
    "KOALA",
    "LANTERN",
    "MANGO",
    "NEEDLE",
    "OASIS",
    "PARROT",
    "QUICK",
    "ROSE",
    "STATION",
    "TIGER",
    "UPSTAIRS",
    "VIOLIN",
    "WHISTLEBLOWER",
    "YOGURT",
    "ZUCCHINI",
]


def make_candidates(size: int) -> list[CandidateAnswer]:
    answers = (CORE_ANSWERS + [word for word in DECOYS if word not in CORE_ANSWERS])[:size]
    return [
        CandidateAnswer(
            candidate_id=f"benchmark-{index}",
            answer=answer,
            clue=f"Synthetic benchmark clue for {answer}",
            topic="other",
            source=SourceMetadata(
                title="Synthetic benchmark fixture",
                url=f"https://example.test/benchmark-{index}",
                published_date=date(2000, 1, 1),
            ),
        )
        for index, answer in enumerate(answers)
    ]


def main() -> None:
    rows = []
    for size in (20, 50, 100):
        for trial in range(5):
            started = perf_counter()
            try:
                result = build_crossword(
                    make_candidates(size),
                    seed=trial,
                    config=SolverConfig(max_nodes=100_000, max_seconds=5),
                )
                rows.append(
                    {
                        "pool_size": size,
                        "trial": trial,
                        "success": True,
                        "elapsed_seconds": round(perf_counter() - started, 6),
                        "nodes": result.stats.nodes_explored,
                        "backtracks": result.stats.backtracks,
                    }
                )
            except Exception as error:  # Keep benchmark diagnostics if an unexpected error occurs.
                stats = getattr(error, "stats", None)
                rows.append(
                    {
                        "pool_size": size,
                        "trial": trial,
                        "success": False,
                        "elapsed_seconds": round(perf_counter() - started, 6),
                        "nodes": getattr(stats, "nodes_explored", None),
                        "backtracks": getattr(stats, "backtracks", None),
                        "reason": getattr(error, "reason", type(error).__name__),
                    }
                )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
