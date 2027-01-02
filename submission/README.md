# dubdub AI crossword-engine submission package

This package contains the completed official V1 experiment outputs. The held-out run uses three frozen dates and does not update either creator policy during evaluation.

## Reproduction

Run the frozen five-round training experiment:

```powershell
python scripts/run_official_training.py `
  --config config/experiment_config.v1.json `
  --output runs/official-training-2027-01-02-v2 `
  --resume
```

Run available held-out dates incrementally:

```powershell
python scripts/run_heldout_evaluation.py `
  --config config/experiment_config.v1.json `
  --training-run runs/official-training-2027-01-02-v2 `
  --output runs/official-evaluation-2027-01-02 `
  --dates 2026-12-31 2027-01-01
```

To resume or verify January 2:

```powershell
python scripts/run_heldout_evaluation.py `
  --config config/experiment_config.v1.json `
  --training-run runs/official-training-2027-01-02-v2 `
  --output runs/official-evaluation-2027-01-02 `
  --dates 2027-01-02
```

The runner skips verified checkpoints and creates the learned-creator files under `final_submissions/` only after all three dates are complete. Baseline files are kept separately under `evaluation_artifacts/baseline_submissions/`. The January 2 corpus is a local ignored cache and is not committed.

The final learned submissions are `final_submissions/final-1.json`, `final-2.json` and `final-3.json`; the corresponding baseline artifacts are in `evaluation_artifacts/baseline_submissions/`.
