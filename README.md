# dubdub AI Crossword Engine

This repository is the implementation workspace for the dubdub AI Engineer Intern - Content Engine assignment.

The official assignment PDF, `sample_puzzle.json`, and `check_puzzle.py` are preserved unchanged and are the source of truth for the submission format.

## Current status

The official V1 pipeline and the submission-compliance correction branch contain:

- Python project configuration and `src` package layout.
- Pydantic models for private puzzles, public player views, attempts, and evaluation data.
- Independent crossword structure validation.
- Masked public puzzle construction.
- Unit and property-based tests for structural rules and data isolation.
- Provider-independent article and daily-corpus models.
- Deterministic topic classification, URL/date validation, and deduplication.
- Local JSON corpus loading and retention-aware caching.
- Corpus completeness diagnostics and persona-specific article filtering.
- Bounded depth-first backtracking crossword construction with adjacency and overlap pruning.
- Deterministic candidate ranking and candidate identity preservation.
- Search-budget and impossible-pool diagnostics.
- Provider-neutral structured LLM calls for Groq and Gemini with Pydantic validation, bounded retries, timeout configuration, and token accounting.
- News-grounded creator extraction, deterministic candidate features, bounded crossword selection, grounded clue generation, and private/public output separation.
- Fixed stateless persona players with authorized-news filtering, deterministic crossing-aware clue selection, private evaluation, gameplay telemetry, and quota-safe failure handling.

PIB ingestion and checkpointed training/evaluation orchestration are implemented. The original V1 artifacts remain preserved separately from the corrected compliance experiment.

## Adaptive creator policy

`AdaptivePolicy` is a small, JSON-persisted, zero-token feedback policy. Each round records one observation per persona and crossword entry. Attempt probability is updated for every entry; conditional solve probability is updated only for attempted entries, so an unattempted word is not treated as a wrong answer. Both use the conservative EMA `0.8 * old + 0.2 * outcome` by default, separately for topic, headline visibility, length bucket, and clue directness.

The policy estimates accessibility as `P(attempt) * P(correct | attempt)` and adds a bounded score to the existing creator candidate score. It also supplies the next clue directness. Global difficulty changes by 0.05 only when at least two personas are below five or above six solved words. Calibration uses `max(0, 5 - solved, solved - 6)` and never consumes API tokens. `PolicyStore` writes the current JSON atomically and retains round snapshots.

Gemini calls default to 12 requests per minute with five seconds between requests. Temporary 429 retries honor a server retry delay when present; daily quota failures stop immediately. A player infrastructure failure carries the completed partial result and never increments the miss streak.

The learner is not a full training orchestrator: it does not choose dates, run five rounds, or evaluate held-out dates. Those controls belong to the later experiment pipeline, which must freeze the learned policy before final evaluation.

## Training and held-out evaluation

The orchestration layer is checkpointed and uses exactly five training dates and three disjoint evaluation dates. It stores candidate pools, puzzles, per-persona sessions, partial sessions, round feedback, policy snapshots, improvement logs, paired summaries, token reports, and learned-policy final submissions.

With validated local corpus files named `YYYY-MM-DD.json`:

```powershell
$env:PYTHONPATH = "src"
python -m crossword_engine train --corpus-dir data/corpus --output runs/experiment `
  --training-dates 2026-01-01,2026-01-02,2026-01-03,2026-01-04,2026-01-05 `
  --evaluation-dates 2026-02-01,2026-02-02,2026-02-03
python -m crossword_engine evaluate --corpus-dir data/corpus --output runs/experiment `
  --training-dates 2026-01-01,2026-01-02,2026-01-03,2026-01-04,2026-01-05 `
  --evaluation-dates 2026-02-01,2026-02-02,2026-02-03
python -m crossword_engine resume --corpus-dir data/corpus --output runs/experiment `
  --training-dates 2026-01-01,2026-01-02,2026-01-03,2026-01-04,2026-01-05 `
  --evaluation-dates 2026-02-01,2026-02-02,2026-02-03
python -m crossword_engine validate runs/experiment/submissions
python -m crossword_engine demo --output artifacts/synthetic-demo
```

`demo` uses only synthetic corpora and mocked players; its metrics must not be presented as real assignment results. Evaluation freezes both policies, reuses one extracted candidate pool per held-out date, never updates either policy, and runs the unchanged official checker against every complete submission.

## Real PIB news ingestion

`PibImporter` fetches only official `pib.gov.in` English release pages, validates the `Posted On` date against the requested corpus date, preserves the full release body, title, URL, publisher, attribution, and PIB copyright-policy metadata, and rejects non-PIB URLs, incomplete pages, and date mismatches. It supports both current and legacy PIB HTML layouts without adding a parser dependency.

Example:

```powershell
$env:PYTHONPATH = "src"
python scripts/import_pib_corpus.py --date 2026-12-30 --output data/real/2026-12-30.json `
  "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2357180&lang=1&reg=48"
```

The PIB policy permits free reproduction of material on the site without prior approval, requires accurate reproduction and prominent source acknowledgement, and excludes third-party material. The importer records PIB attribution and does not treat linked or embedded third-party material as corpus content.

For the current deadline schedule, the PDF itself specifies relative requirements rather than calendar dates: five distinct training news days and three unseen final news days, including the day before submission. With submission due 3 January 2027, the persisted working manifest uses development on 27 November and 30 December, training on 25–29 December, and held-out evaluation on 31 December, 1 January, and 2 January. Development dates are excluded from training and evaluation, and held-out article bodies remain unavailable to the experiment until their date is evaluated. All three held-out corpora are now locally retrieved and date-validated.

The importer accepts both the legacy PIB timestamp markup and the current `Posted On:` release layout. The November 27 development cache contains seven verified PIB releases: two sports, three entertainment/IFFI, and two current-affairs articles.

Run the source-backed five-round training workflow with one command:

```powershell
$env:PYTHONPATH = "src"
python scripts/run_news_training.py --output runs/news-training
```

It discovers and fetches every dated PIB current-affairs release and Newsonair sports/entertainment article for the five training dates, using a shared rate limiter. Full article bodies are stored only under the gitignored `data/cache/` directory. The generated `config/news_url_manifest.json` contains only dates, titles, and URLs. It logs all topic/date counts, including zero, and reports the date if its candidate pool cannot produce a grid; it does not fetch or run held-out dates.

## LLM smoke test

Copy `.env.example` to `.env`, add local free-tier credentials, and run the opt-in smoke test:

```powershell
$env:PYTHONPATH = "src"
python scripts/smoke_llm.py
```

The script makes one small structured-output request per configured provider and prints only provider, model, latency, validation status, and token counts. It never prints credentials or response content. Provider and model selection are fixed by environment configuration; there is no automatic failover during an experiment.

The current tested defaults are Groq `openai/gpt-oss-20b` and Gemini `gemini-3.5-flash-lite`. Availability and free quotas are provider-controlled and can change, so live tests are deliberately excluded from normal Pytest runs.

## Creator smoke test

The creator smoke test uses eight synthetic news articles and makes a small fixed number of live Groq requests:

```powershell
$env:PYTHONPATH = "src"
python scripts/smoke_creator.py
```

Candidate answers are accepted only when their normalized text occurs in the supplied article and the model-provided evidence quote belongs to that article. Source metadata is attached from the corpus in Python. Generic reporting filler is rejected deterministically. Clues are generated only after crossword selection, checked for answer leakage and evidence overlap, and retried only for invalid selected entries.

Normal automated tests use mocked LLM responses. The creator smoke output is synthetic diagnostics, not assignment evaluation data.

## Player smoke test

The player smoke test uses a separate synthetic puzzle and corpus with the fixed Gemini player configuration:

```powershell
$env:PYTHONPATH = "src"
python scripts/smoke_player.py
```

The player receives only the masked public puzzle and persona-filtered article views. Private answer verification and letter revelation remain in `PrivateEvaluator`. A model/API failure, malformed guess, or exhausted quota is an infrastructure failure and never increments the persona's miss streak.

For a zero-token diagnostic, `scripts/run_real_development.py --player-provider retrieval` uses only public clues, crossing letters, and words independently extracted from persona-authorized article views. It does not read creator candidates or private answers. This is an optional reproducible baseline; the LLM player remains the intended configurable player.

The frozen pre-training configuration is recorded in `config/experiment_config.v1.json`. The retrieval player is stateless and fixed by that configuration; the training runner creates a fresh player with the same settings for every persona and round.

Run the official five-round training experiment with:

```powershell
$env:PYTHONPATH = "src"
python scripts/run_official_training.py --config config/experiment_config.v1.json --output runs/official-training `
  --corpus-dir data/real
```

Use `--resume` only after a recoverable provider interruption. This command does not run held-out evaluation.

Run held-out evaluation incrementally for dates whose verified corpora are available:

```powershell
python scripts/run_heldout_evaluation.py `
  --config config/experiment_config.v1.json `
  --training-run runs/official-training-2027-01-02-v2 `
  --output runs/official-evaluation-2027-01-02 `
  --dates 2026-12-31 2027-01-01
```

The command checkpoints each baseline and learned date independently, reuses verified candidate pools and player sessions, and reports `partial` until all three frozen held-out dates are complete. It resumes prior checkpoints with `--dates 2027-01-02` and creates `final-1.json` through `final-3.json` only when all three dates are verified. The command refuses dates outside the frozen manifest or mismatched corpus/configuration fingerprints.

## Submission-compliance correction

The original V1 experiment is preserved in `runs/official-training-2027-01-02-v2` and `runs/official-evaluation-2027-01-02`. The deterministic subject classifier found six topic corrections: three training articles from 26 November, two held-out articles from 1 January, and one held-out sports article from 2 January. The original article bodies, dates and URLs were not changed.

Audit and materialize corrected local corpora:

```powershell
$env:PYTHONPATH = "src"
python scripts/audit_topic_classification.py
```

The corrected five-round run uses the same dates, initial policy, player, retrieval weights and miss limits. Cached candidate extraction pools are remapped instead of re-extracted:

```powershell
python scripts/prepare_corrected_candidates.py `
  --original-run runs/official-training-2027-01-02-v2 `
  --corrected-corpus-dir runs/submission-compliance/corrected_corpora `
  --output-run runs/corrected-training-2027-01-02
python scripts/run_official_training.py `
  --config config/experiment_config.v1.json `
  --output runs/corrected-training-2027-01-02 `
  --corpus-dir runs/submission-compliance/corrected_corpora
python scripts/run_heldout_evaluation.py `
  --config config/experiment_config.v1.json `
  --training-run runs/corrected-training-2027-01-02 `
  --output runs/corrected-evaluation-2027-01-02 `
  --corpus-dir runs/submission-compliance/corrected_corpora `
  --learned-output final_submissions `
  --baseline-output evaluation_artifacts/corrected_baseline_submissions
```

The corrected evaluation is separately checkpointed under `runs/corrected-evaluation-2027-01-02`. It completed all three previously observed dates using the corrected frozen policies and unchanged player. The corrected baseline mean loss was `2.8889`; the corrected learned mean loss was `1.5556` (46.15% lower on these previously observed dates). Target achievement was 2/9 for baseline and 5/9 for learned. This is a documented data-quality rerun, not a new unseen evaluation. The original V1 results remain separately available for comparison.

For corrected crossword construction, the solver now escalates deterministically through `1x`, `2x`, `5x`, and `10x` node budgets only after budget exhaustion, preserving candidate scores and placement ordering. January 2 succeeded at `1x` once the valid remapped original candidate pool was restored; no answers were manually selected.

## Crossword solver demonstration

The solver accepts a pool of `CandidateAnswer` objects and searches for exactly eight connected entries in a 9x9 grid. It uses depth-first backtracking, matching crossing letters and rejecting collinear overlap, conflicting letters, and unintended adjacent runs. Search order is deterministic; the optional `candidate_score` callback is reserved for future creator-policy ranking.

Run the synthetic benchmark with:

```powershell
$env:PYTHONPATH = "src"
python scripts/benchmark_solver.py
```

The benchmark uses synthetic candidates only. Its results are algorithm diagnostics, not news or assignment evaluation results.

## News-provider decision

Guardian API and Guardian RSS integration are blocked pending explicit permission for AI-related use, automated extraction, content generation, and data mining under the Guardian Open Platform terms. No Guardian credentials were created or used.

The current ingestion layer is provider-independent so a legally approved source can be added later without changing the corpus contract. The feasibility investigation found that free GNews, NewsAPI, and NewsData.io tiers do not provide the historical full article bodies required by the assignment. Wikinews is openly licensed with attribution requirements, but its date coverage and project status need verification for the actual training dates. Government press releases can provide useful current-affairs material, but do not cover sports and entertainment consistently and require source-specific rights checks.

The next provider decision requires an approved source with:

- Historical date-bounded retrieval.
- Verified publication timestamps.
- Full article bodies for permitted persona access.
- Sports, entertainment, and current-affairs coverage.
- Explicitly acceptable AI/data-processing terms.

## Setup

Python 3.12 or newer is required by the project configuration. If Python 3.12 is unavailable, use the latest compatible Python 3.x and record that deviation for reproducibility.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Test and lint

```powershell
python -m pytest
ruff check .
ruff format --check .
python check_puzzle.py sample_puzzle.json
```

## Provider smoke-test requirements

Before selecting a news or LLM provider, run a small recorded capability test. The news provider must supply date-filtered results, verified publication dates, headlines, URLs, and usable article bodies for both historical and recent dates. The LLM provider must support structured output, predictable model selection, bounded retries, reasonable rate limits, and a cost suitable for five training rounds plus final evaluation. Cache all accepted news and model responses used in an experiment.

## Official checker

Do not modify `check_puzzle.py`. Every final puzzle must pass it individually.
