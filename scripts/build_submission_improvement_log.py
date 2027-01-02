"""Build the submission improvement log from persisted round artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rounds = []
    for round_dir in sorted((args.training_run / "training").glob("round-*")):
        if not (round_dir / "calibration.json").is_file():
            continue
        calibration = _read(round_dir / "calibration.json")
        before = _read(round_dir / "policy_before.json")
        after = _read(round_dir / "policy_after.json")
        improvement = _read(round_dir / "improvement.json")
        changed = improvement.get("parameters_changed", [])
        explanation = [item.get("explanation", "") for item in changed if item.get("explanation")]
        if not explanation:
            explanation.append(
                "Global difficulty remained unchanged because the explicit two-persona majority "
                "rule did not request an increase or decrease."
            )
        rounds.append(
            {
                "round": int(round_dir.name.split("-")[-1]),
                "news_date": improvement["news_date"],
                "persona_scores": calibration["solved"],
                "persona_calibration_loss": calibration["loss"],
                "mean_calibration_loss": calibration["mean_loss"],
                "policy_before": _policy_parameters(before),
                "policy_after": _policy_parameters(after),
                "parameters_changed": changed,
                "feature_statistic_updates": _feature_updates(before, after),
                "explanation": explanation,
            }
        )
    payload = {
        "status": "training_complete" if len(rounds) == 5 else "training_incomplete",
        "source_run": str(args.training_run),
        "rounds": rounds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rounds": len(rounds), "output": str(args.output)}))
    return 0


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _policy_parameters(policy: dict) -> dict:
    return {
        key: policy[key]
        for key in (
            "round_number",
            "global_difficulty",
            "clue_directness",
            "learning_rate",
            "step_size",
        )
        if key in policy
    }


def _feature_updates(before: dict, after: dict) -> list[dict]:
    updates = []
    before_personas = before.get("persona_stats", {})
    after_personas = after.get("persona_stats", {})
    for persona, after_stats in after_personas.items():
        before_features = before_personas.get(persona, {}).get("features", {})
        for feature, after_value in after_stats.get("features", {}).items():
            before_value = before_features.get(feature)
            if before_value != after_value:
                updates.append(
                    {
                        "persona": persona,
                        "feature": feature,
                        "before": before_value,
                        "after": after_value,
                    }
                )
    return updates


if __name__ == "__main__":
    raise SystemExit(main())
