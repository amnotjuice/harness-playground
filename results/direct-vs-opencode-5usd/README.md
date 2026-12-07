# Setup

- Methods: Direct (one API call per round, full scheduler) vs OpenCode 1.18.35 (one sandboxed session per round, may run `./evaluate` on the training workload).
- Model: `openai/gpt-6.1-sol`, reasoning medium, both methods.
- Search: same naive seed; each round edits the best valid scheduler in the run's own pool.
- Budget: $5 recorded API cost per run (a run stops once it reaches $5); 5 independent runs per method.
- Workload: `scenarios/train/hard.csv` for search; best scheduler scored once on `scenarios/test/hard.csv`.
- Score: adjusted latency (s), lower is better; scales 1/2/4/8/16, 180 s per scale.
- Code: `main` at 2042491; run with `uv run python -m src.run --mode {direct|opencode} --budget-usd 5`.
