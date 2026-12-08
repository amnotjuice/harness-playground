# Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and [OpenCode](https://opencode.ai/).

```sh
uv sync --locked
cp -n .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

# Run

One entry runs both methods from the same seed, prompt, evaluator and budget rule:

```sh
uv run python -m src.run --mode both --budget-usd 2
```

- Train on `scenarios/train/hard.csv` (default; change with `--trace`). After search,
  each arm's best training scheduler is evaluated once on `scenarios/test/hard.csv`.
- Every model request (Direct, selector and every OpenCode call) goes through a local
  proxy that bills it from the provider's token usage. Once an arm reaches
  `--budget-usd`, further requests are refused, also mid-session; the last request may
  overshoot. Unknown billing stops the run.
- Every attempt is kept. Byte-identical source is not added to the parent pool again.
- Results are saved under `runs/`.

## OpenEvolve arms

`--mode openevolve` and `--mode openevolve_agent` run [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)
0.4.1's search (MAP-Elites islands; top and diverse programs in the prompt). OpenEvolve picks each
parent and builds the prompt; the rest is shared with the other arms: same seed, task text,
evaluator, held-out test, records (`candidates/<arm>/NNN/`) and billing proxy with the same budget
rule. The proxy is told which attempt each request belongs to through
`openevolve/<arm>/request-context.json`, because OpenEvolve runs iterations in a worker process.

- `openevolve`: one request per edit (`DIRECT_MODEL`, `DIRECT_REASONING_EFFORT`), as diffs.
- `openevolve_agent`: one OpenCode session per edit (`OPENCODE_MODEL`, `OPENCODE_VARIANT`,
  `--agent-timeout`, `--self-test`), in the same sandbox as `opencode` with the parent already in
  `scheduler.py`; its final file goes back to OpenEvolve as a full rewrite.

`--openevolve-islands N` changes the number of islands (default 5). Resuming is not supported.

```sh
uv run python -m src.run --mode openevolve --budget-usd 5 --iterations 1000
uv run python -m src.run --mode openevolve_agent --budget-usd 5 --iterations 1000
```

OpenCode sessions run in macOS `sandbox-exec` or, on Linux, bubblewrap (`bwrap`), with the same
policy: only the attempt's workspace is writable; the shared source, interpreter, OpenCode and
training workload are readable; the repository, other runs and the held-out workload are absent.
On Linux, `.tools/opencode` must be the OpenCode binary itself or a symlink to it (not a snap or
a shell wrapper), because nothing else on the host exists inside the sandbox.

Check without model calls:

```sh
uv run python -m src.run --mode both --iterations 0 --prototype
```

Validate the workloads:

```sh
uv run python -m scenarios.make_workloads --validate-only
```

# Tests

```sh
uv run python -m unittest discover -s tests -v
```
