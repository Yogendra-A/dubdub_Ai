# dubdub AI Crossword Engine

## Scope

This repository implements the dubdub AI Engineer Intern crossword-engine assignment.
The assignment PDF, `sample_puzzle.json`, and `check_puzzle.py` are the source of truth.

## Non-negotiable constraints

- Never modify `check_puzzle.py` or `sample_puzzle.json`.
- Preserve the official JSON format and run the official checker on every generated puzzle.
- Keep private answer truth separate from the player-visible puzzle.
- Never pass completed grids, answer keys, private candidate lists, or private source metadata to the player.
- Preserve naturally occurring answers in news material that the persona is permitted to read.
- The player is fixed and stateless between puzzles.
- The creator must eventually run exactly five automated training rounds and three unseen final dates.
- Do not tune the creator using final evaluation outcomes.
- Prefer reproducibility, measurable learning, and simple explainable components over UI polish.

## Architecture direction

- Plain Python orchestration.
- Pydantic models for data contracts.
- Bounded backtracking with pruning for crossword construction.
- Cached, date-aware news ingestion.
- A fixed retrieval-assisted LLM player.
- A persistent, bounded, feature-based adaptive policy.
- Pytest, Hypothesis, and Ruff.
- Rich may be used for later terminal presentation. Streamlit is optional only after assignment requirements are complete.

## Development rules

- Use test-driven development where practical.
- Add positive and negative tests for every structural rule.
- Use deterministic seeds and cached inputs for replayable experiments.
- Do not introduce a framework or service unless it directly supports an assignment requirement.
- Do not fabricate evaluation results.
- Keep commits focused with human-written messages explaining the actual change.

## Token efficiency

- Minimize application and Codex development tokens.
- Use concise prompts and compact structured responses.
- Send only relevant article evidence.
- Avoid redundant API calls and unnecessary file reads.
- Use deterministic Python for validation and scoring.
- Configure task-specific output-token limits.
- Track actual input, output and total tokens.
- Report retries, cache hits and API request counts.
- Report Codex token usage separately if accessible.
- Never fabricate token usage.
- Preserve correctness and assignment requirements.
