"""Remap cached candidate topics onto subject-corrected local corpora."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--corrected-corpus-dir", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--original-evaluation", type=Path)
    parser.add_argument("--evaluation-output", type=Path)
    parser.add_argument("--evaluation-dates", nargs="*", default=[])
    args = parser.parse_args()
    source_root = args.original_run / "training"
    target_root = args.output_run / "training"
    for round_dir in sorted(source_root.glob("round-*")):
        candidates_path = round_dir / "candidates.json"
        if not candidates_path.is_file():
            continue
        candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
        date_text = json.loads((round_dir / "complete.json").read_text(encoding="utf-8"))[
            "news_date"
        ]
        corpus = json.loads(
            (args.corrected_corpus_dir / f"{date_text}.json").read_text(encoding="utf-8")
        )
        topics = {item["article_id"]: item["topic"] for item in corpus["articles"]}
        for item in candidates:
            candidate = item["candidate"]
            article_id = item["features"]["source_article_id"]
            corrected_topic = topics[article_id]
            candidate["topic"] = corrected_topic
            item["features"]["topic"] = corrected_topic
        target_dir = target_root / round_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "candidates.json").write_text(
            json.dumps(candidates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        rejection_path = round_dir / "candidate_rejections.json"
        if (
            rejection_path.is_file()
            and rejection_path.resolve() != (target_dir / rejection_path.name).resolve()
        ):
            shutil.copyfile(rejection_path, target_dir / rejection_path.name)
    if args.original_evaluation and args.evaluation_output:
        for index, date_text in enumerate(args.evaluation_dates, start=1):
            source_dir = args.original_evaluation / "evaluation" / "shared" / f"date-{index:02d}"
            candidates_path = source_dir / "candidates.json"
            if not candidates_path.is_file():
                continue
            candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
            corpus = json.loads(
                (args.corrected_corpus_dir / f"{date_text}.json").read_text(encoding="utf-8")
            )
            topics = {item["article_id"]: item["topic"] for item in corpus["articles"]}
            for item in candidates:
                corrected_topic = topics[item["features"]["source_article_id"]]
                item["candidate"]["topic"] = corrected_topic
                item["features"]["topic"] = corrected_topic
            target_dir = args.evaluation_output / "evaluation" / "shared" / f"date-{index:02d}"
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "candidates.json").write_text(
                json.dumps(candidates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            rejection_path = source_dir / "candidate_rejections.json"
            if (
                rejection_path.is_file()
                and rejection_path.resolve() != (target_dir / rejection_path.name).resolve()
            ):
                shutil.copyfile(rejection_path, target_dir / rejection_path.name)
    print(f"prepared cached candidates in {target_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
