# dubdub AI crossword-engine submission package

This package is prepared from the official V1 experiment. It is not final-ready until the mandatory January 2, 2027 held-out corpus has been acquired and evaluated.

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

After `data/real/2027-01-02.json` is independently acquired and date-validated, resume with:

```powershell
python scripts/run_heldout_evaluation.py `
  --config config/experiment_config.v1.json `
  --training-run runs/official-training-2027-01-02-v2 `
  --output runs/official-evaluation-2027-01-02 `
  --dates 2027-01-02
```

The runner creates final submissions only after all three frozen held-out dates are complete. No January 2 article or final submission JSON is included here because that corpus is currently unavailable.
