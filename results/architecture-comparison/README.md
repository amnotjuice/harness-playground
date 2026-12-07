# Setup

One folder per method. Each run has `runN/trajectory.csv` (one row per round); `summary.csv` lists the run endpoints.

Methods:

- `direct/`: one API call per round, returns a full scheduler.
- `opencode/`: OpenCode 1.18.35, one sandboxed session per round, may run `./evaluate` on the training workload.

Shared by all methods:

- Model: `openai/gpt-6.1-sol`, reasoning medium.
- Search: same naive seed; each round edits the best valid scheduler in the run's own pool.
- Budget: $5 recorded API cost per run (a run stops once it reaches $5).
- Workload: `scenarios/train/hard.csv` for search; best scheduler scored once on `scenarios/test/hard.csv`.
- Score: adjusted latency (s), lower is better; scales 1/2/4/8/16, 180 s per scale.
- Code: `main` at 2042491; run with `uv run python -m src.run --mode {direct|opencode} --budget-usd 5`.
