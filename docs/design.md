# Design of the shared harness

Two repositories.

- `agent-evals` (this one) holds the shared package `evalkit` (Python 3.10 or newer, `src/` layout). It has nothing copied or
  derived from Tom's other repositories, so it can be public.
- `agent-evals-private` holds the three evaluations, in `bugfix/`, `replay/` and `search/`, with everything built from
  Tom's repositories. It imports `evalkit`. It stays private until Tom decides otherwise.

## Rules
- No real model call unless the caller passes `--spend` with a dollar cap (`--max-usd`). The default is a dry run that
  prints the commands and an estimated cost. A stub agent exists for tests.
- Standard library only in `evalkit`, with numpy allowed in `stats.py` and `power.py`.
- Every run is one JSON line, written once and never edited. Reports are made from those lines alone.
- Held-back answers never sit inside a folder that an agent can read.

## Modules, and who writes each one
| module | holds | written with |
|---|---|---|
| `records.py` | `RunRecord` and JSONL reading and writing | bugfix |
| `pricing.py` | dated price table, `cost_usd(model, tokens)` | bugfix |
| `agents.py` | `ClaudeCodeAgent` (headless command), `StubAgent`, dry run, spend gate, budget ledger | bugfix |
| `harbor.py` | write a Harbor task folder, read Harbor results into `RunRecord` | bugfix |
| `stats.py` | paired bootstrap, sign-flip test, exact McNemar, Holm, Wilson, rerun spread | search |
| `power.py` | power simulations for paired designs with repeats | search |
| `metrics.py` | recall at k, reciprocal rank, nDCG with grades | search |
| `report.py` | tables per model and paired comparisons, as Markdown | search |
| `leaks.py` | phrase scan, number scan, canary strings, transcript scan | replay |
| `sandbox.py` | the container command: no network but the model API, empty home, limits | replay |

## `RunRecord` (fixed; all three use it)
`eval` (bugfix, replay or search), `task_id`, `model`, `setup` (default ""), `effort`, `repeat` (from 0), `status` (ok,
timeout, budget, error, asked), `reward` (float from 0 to 1, or None), `scores` (dict), `tokens` (dict with `input`,
`cache_write`, `cache_read`, `output`), `cost_usd` (recomputed from tokens), `cost_reported_usd`, `wall_s`,
`agent_version`, `started_at` (ISO, UTC), `transcript` (path or None), `extra` (dict).

## Fixed signatures
```python
records.write(path, rec); records.read(paths) -> list[RunRecord]
pricing.cost_usd(model, tokens, prompt_tokens_max=None) -> float
agents.run(agent, prompt, workdir, *, model, effort, max_usd, timeout_s, spend=False, **options) -> RunRecord
stats.task_means(records, value="reward") -> {model: {task_id: mean over repeats}}
stats.bootstrap_mean(records, model, value="reward", n=10000, seed=0) -> (mean, low, high)
stats.paired_diff(records, model_a, model_b, value="reward", n=10000, seed=0) -> dict(diff, low, high, p, n_tasks)
stats.holm(pvalues) -> list; stats.mcnemar_exact(b, c) -> p; stats.wilson(k, n) -> (low, high)
leaks.scan_tree(root, phrases, numbers, allow=()) -> list[Hit]
leaks.scan_transcript(path, forbidden_paths, canaries) -> list[Hit]
report.model_table(records) -> str; report.comparisons(records, pairs) -> str
```

## Added by the search work (nothing above is changed)
- `stats` and `report` functions take two more keyword arguments. `value` is `"reward"`, another field (`"cost_usd"`,
  `"wall_s"`), a dotted path (`"tokens.output"`), a key of `scores` or `extra`, or a function of the record. `by` says
  what is compared: `"model"` (the default), `"setup"`, or `("model", "setup")`. With `by`, the names passed as
  `model`, `model_a` and `model_b` are values of that field, or tuples of values.
- A run whose value is None is left out of every statistic. An eval that wants a failed run to count as 0 writes 0.
- `stats.paired_diff` also returns `mean_a`, `mean_b`, `a_higher`, `b_higher` and `ties`. Its `p` is a sign-flip test,
  exact up to 20 tasks that differ.
- More in `stats`: `task_values`, `sign_flip(diffs)`, `paired_ratio` (cost, tokens or time on a log scale),
  `mcnemar(records, a, b)`, `fisher_exact(k1, n1, k2, n2)`, `rerun_spread(records)` (run totals, tasks with mixed
  runs, the chance that two runs differ), `cohen_kappa(first, second, weights)`.
- More in `report`: `mcnemar_table`, `ratio_table`, `rerun_table`, `rate_table`, `table(headers, rows)`. Reports
  refuse records that hold the same run twice.
- `power`: `mcnemar_power` (exact), `mcnemar_items_needed`, `paired_power` (tasks, runs, two pass rates),
  `ratio_power`, `rerun_noise`. `python -m evalkit.power --help` prints tables from a shell.
- `metrics`: `hit_at_k`, `recall_at_k`, `precision_at_k`, `first_rank`, `reciprocal_rank`, `dcg`, `ndcg`, `mean`.
  A ranked list is the grade of each result, best first.
