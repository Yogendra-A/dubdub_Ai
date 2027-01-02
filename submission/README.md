# dubdub AI crossword-engine submission package

This branch preserves the completed official V1 experiment and records a separate topic-classification correction. The corrected evaluation is not final-ready because January 2 generation exhausted the unchanged solver budget.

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

The historical V1 exports remain in `final_submissions/` for comparison only; corrected final exports must not be sent until the corrected three-date evaluation completes. Historical baseline artifacts are in `evaluation_artifacts/baseline_submissions/`, and the original improvement log is in `evaluation_artifacts/original_v1/`.
