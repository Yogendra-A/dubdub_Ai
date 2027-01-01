from datetime import date
from pathlib import Path

import pytest

from crossword_engine.demo import make_demo_runner
from crossword_engine.training import DatasetManifest, ExperimentConfig


def test_offline_demo_runs_exactly_five_rounds_and_three_held_out_dates(tmp_path):
    runner = make_demo_runner(tmp_path / "synthetic")

    learned = runner.train()
    summaries = runner.evaluate()

    assert learned.round_number == 5
    assert len(list((tmp_path / "synthetic" / "training").glob("round-*/complete.json"))) == 5
    assert len(list((tmp_path / "synthetic" / "submissions").glob("final-*.json"))) == 3
    assert all(summary.puzzle_validation_pass_rate == 1.0 for summary in summaries.values())
    assert all(len(summary.dates) == 3 for summary in summaries.values())


def test_resume_does_not_apply_completed_rounds_twice(tmp_path):
    runner = make_demo_runner(tmp_path / "synthetic")
    first = runner.train()
    second = runner.resume()

    assert first == second
    assert second.round_number == 5


def test_training_and_evaluation_dates_must_be_disjoint(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        ExperimentConfig(
            training_dates=(date(2026, 1, 1),) * 5,
            evaluation_dates=(date(2026, 1, 1), date(2026, 2, 1), date(2026, 2, 2)),
            output_dir=tmp_path,
        )


def test_persisted_manifest_has_correct_disjoint_schedule():
    manifest = DatasetManifest.load(Path("config/dataset_manifest.json"))

    assert manifest.development_date == date(2026, 12, 30)
    assert manifest.additional_development_dates == [date(2026, 11, 27)]
    assert manifest.training_dates == [date(2026, 12, day) for day in range(25, 30)]
    assert manifest.heldout_dates == [date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 2)]
    assert (
        len(
            {
                manifest.development_date,
                *manifest.additional_development_dates,
                *manifest.training_dates,
                *manifest.heldout_dates,
            }
        )
        == 10
    )
