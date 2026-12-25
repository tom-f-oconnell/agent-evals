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
- What the search work found about the `claude` program (2.1.358), by running it against a stand-in for the model on
  the same machine with marker lines planted where the program reads by itself. It matters to every eval that starts
  `claude` through `agents`:
  - `--bare` leaves only three built-in tools: Bash, Edit and Read. `--tools Grep,Glob,Read` then gives Read alone.
    It also signs in with an API key only, so it can not run on a Claude plan.
  - Without `--bare`, a plain `-p` run reads the user's `CLAUDE.md`, the folder's and its parents', the auto-memory
    folder, and runs hooks from the user's settings. Its Read, Grep and Glob open any file on the machine, by a full
    path or by `..`, so an agent that is only allowed those three can still read a held-back file.
  - `--restricted` kept all of that out by itself and refused every read outside the working folder (the refusals are
    in the last line's `permission_denials`). The search work passes `--restricted --setting-sources ""
    --disable-slash-commands --no-session-persistence --strict-mcp-config` with `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` in
    the environment. Grep, Glob and an MCP server given with `--mcp-config` work with these. `--safe-mode` drops that
    MCP server.
  - The first line of a transcript (`system`, `init`) lists the tools the session really had, the MCP servers with
    their state, and `apiKeySource`. With `--json-schema` the reply is in the last line as `structured_output`, and no
    text message holds it.
  - `--max-turns` is still accepted though `--help` no longer lists it. A request that the API refuses with 400 ends
    the run at once with `is_error` true and subtype `success`. A 401 is tried 10 more times, about 3 minutes, and then
    ends the same way with "Failed to authenticate" as its text.
  - The program's own price for made-up token counts was the same as `pricing` for Opus 5.6, Fable 5.2, Sonnet 5.6 and
    Haiku 5.5. With no `--effort` it asked for `medium` for all four.
  The private repository's `search/headless.py` builds an agent with those flags and reads the first and last line of
  a transcript. `search/stage2/rehearsal.py` is the stand-in and a rehearsal that needs no sign-in and costs nothing.

## Added by the bugfix work (nothing above is changed)
- `RunRecord.tokens` may hold one more key, `cache_write_1h`: the part of `cache_write` that was written with the
  one-hour lifetime, which costs more. It is left out when it is 0. `records.tokens_from_usage(usage)` turns the usage
  block of the API or of Claude Code into a `tokens` dict.
- `records.write` takes one record or a list, and refuses a record marked `extra["dry_run"]`. More in `records`:
  `append_new(path, recs)` adds only runs the file does not hold yet, `duplicates(recs)`, `utc_now()`.
- `pricing.cost_usd(model, tokens, prompt_tokens_max=None, *, on=None)`. `on` is a date, for a run that is priced after
  a price change. A model with a higher price for long prompts gets it when `prompt_tokens_max` is over that model's
  limit. `pricing.cost_usd_requests(model, requests)` prices request by request, which is the exact way to apply the
  long-prompt price. Also `canonical(name)`, `price(model)`, `models()`, `table()`. Prices carry the date and the page
  they were read from.
- `agents.run` options: `eval` and `task_id` (needed), `setup`, `repeat`, `transcript` (file to save the output stream
  in), `ledger`, `expect_tokens` (for the dry run's estimate), `extra`, `out`. The record it returns has no reward. The
  caller scores the work and sets it.
- More in `agents`: `Ledger(path, cap_usd)` with `reserve`, `settle`, `release`, `spent`, `left` (an append-only file,
  so a cap holds across sessions), `require_spend(spend, max_usd)`, `SpendRefused`, `read_claude_transcript(path)`
  (status, tokens per model and turns from Claude Code's `stream-json` output) and `transcript_cost_usd(transcript)`.
  `StubAgent(outcomes, actions, seed, price_as)` draws one named outcome per run from fixed odds and calls its action
  on the work folder. The draw depends only on the seed, the model, the task and the repeat.
- `harbor`: `TaskSpec` and `write_task(folder, spec)` write a task folder for Harbor 0.31 (`task.toml`, instruction,
  environment, tests, solution, Harbor's canary line) and refuse a spec whose held-back files also sit in the
  environment. `read_trial(folder, eval=...)` and `read_results(paths, eval=...)` turn Harbor's trial folders into
  records, with tokens and cost recomputed from Claude Code's own output stream. A job name that ends in `-r<N>` gives
  its runs repeat N. `run_command(...)` builds the `harbor run` command line and starts nothing.

## Added by the replay work (nothing above is changed)
- `leaks.scan_tree` takes more keyword arguments: `canaries`, `min_digits` (4), `chance` (0.05; None switches the
  rule off), `skip_dirs`, `max_bytes`, `stats` and `allowed_out`. An `allow` entry is a path pattern, or a pair of a
  pattern and the needle. `leaks.scan_transcript` also takes `allowed_roots`, `network` and `allowed_tools`.
- A phrase is a run of words, compared without case, punctuation or line breaks. A number matches by value when four
  or more significant digits are shared, so "0.2893" finds "0.28934". The chance rule leaves out a match that the
  file's other numbers would give anyway (`leaks.expected_by_chance`).
- More in `leaks`: `Scanner` (build once, scan many texts), `phrases_from`, `known_phrases`, `ngrams`, `distinctive`,
  `same_number`, `parse_number`, `new_canary`, `canary_line`, `find_canaries`, `iter_text_files`, `format_hits`.
- `sandbox`: `Sandbox(...).command(inner)` builds the `docker run` line, and `problems(cmd)` reads a command back and
  lists every way in which it is not sealed. `Sandbox.wrap` fits `agents.ClaudeCodeAgent(wrap=...)`. The command keeps
  standard input open (`-i`), because a headless agent reads its prompt from it. `setup_commands()` makes the internal
  network and the allow-list proxy, which is in the same file and logs every request with the run's id. With
  `network="none", proxy=None` a container has no network at all, which is what a grader wants.
  `python -m evalkit.sandbox setup|selftest|teardown` print their commands and run them only with `--run`.
- Not run yet: any real container. The command builder, the check and the proxy (on loopback) are tested.
- The private repository's `replay/run.py` takes its session flags from `search/headless.py` and leaves out
  `--restricted`, because a replay agent must read the sibling repositories beside its working folder.

## Runs on a Claude plan: limits, the queue and the stand-in

A Claude plan has usage limits where an API key has a bill, so runs on a plan need three things more.

- **`limits`** reads what Claude Code's output says about the plan: the share of the five hours and of the week that is
  used, and whether a limit cut the session short. `check_plan_environment` refuses to start when a variable is set that
  would bill an account instead. `scrub` takes the sign-in token out of every file a run left, and says where it was.
- **`queue`** works through a list of runs. Models and tasks are interleaved, so a set that is cut short is still
  balanced. When a limit is reached, it waits for the reset, and goes on with models that a limit of one model does not
  touch. A run that a limit cut short has the status `limited`. It gets no score and is made again. A run that failed for a
  reason outside the model is tried again a set number of times.
- **`standin`** answers like the model API with a script, so that a harness can be tried with the real `claude` program
  and without a model.

An agent can read the token if it looks for it. Claude Code keeps it out of the shell it gives the model, but the process
that holds it can be read through `/proc`. This was tried in a container with version 2.1.358. So use a token made for the
runs, block every address but the model's, and take the token out of what the runs leave behind.

### Added by the search work for runs on a plan (nothing above is changed)

- **`limits.auth_status(binary, environ)`** returns what `claude auth status --json` says. No model is called, and it
  answers in a fraction of a second. `authMethod` is "oauth_token" with the token variable, "claude.ai" for a sign-in
  with a plan that is kept on the machine, "api_key" for a key, and "none". Seen with 2.1.358.
- **`check_plan_environment(environ, status=...)`**: with `status`, a machine's own sign-in with a plan counts as much
  as the token variable, and a sign-in that is not a plan's is a problem. Without `status` it is as before, which is
  right for a container, where the token must be there.
- **`LimitState.held`** is true when the plan was refusing requests at the end of a run that did not end well and whose
  end names no limit, such as a session that a time limit stopped while a limit held it. `hit` stays false. A caller
  should not score such a run as a timeout.
- **`usage`** is the file of what runs on a plan used: `entry`, `note`, `read`, `weekly_rate`, `table`, `notes`,
  `summary` and `parse_until`. The bug-fix benchmark's `planrun` has the same logic in its own copy.
- The search sessions run on the machine itself, with `--restricted --setting-sources "" --disable-slash-commands
  --no-session-persistence --strict-mcp-config`. Tried with 2.1.358 against the stand-in, with a made-up token:
  - The flags work with a plan's sign-in. Every request was signed with it, the transcript's `apiKeySource` was "none",
    and each session had one line with the plan's usage.
  - A session with Read, Grep and Glob could not read its own environment. Read refuses `/proc/self/environ` as a
    process file, and `--restricted` keeps Grep and Glob in the session's folder. An MCP server that the session
    started did not have the token variable in its environment.
  - With the token the program asked for no address but the stand-in. With a made-up sign-in kept in the home folder it
    also tried `api.anthropic.com`, once a session. What it asks there was not seen.
  - `CLAUDE_CONFIG_DIR` set to an empty folder hides a sign-in that is kept on the machine. The search tests use that.
  - None of this holds back another process of the same user, which can read a session's environment and the files
    under `~/.claude`. So the advice above stands: a token made for the runs, revoked afterwards.

### Added by the replay work for runs on a plan (nothing above is changed)

- **`standin.StandIn`** takes three more arguments. `calls` is a list of `(tool name, input)` that a session is asked
  for, one per turn. `watch` is a list of strings, and each entry of `requests` then has `watched`, the strings that the
  request carried. A marker planted in a file shows that way whether the file reached the model. `tls=(certificate,
  key)` makes it answer over HTTPS. Each entry of `requests` also has `path`, `server_tools`, `mcp_servers` and
  `betas`, and `other` lists the requests that were not for the model.
- **A sealed container needs the stand-in over HTTPS.** With a plain `http://` address Claude Code sends the request
  to the proxy as it is, and the proxy passes `CONNECT` and nothing else, so the session ends at once with "403".
  The replay rehearsal makes a certificate for the machine's address on Docker's bridge, mounts it, names it in
  `NODE_EXTRA_CA_CERTS`, and starts a second proxy whose allow-list is that one address.
- **`sandbox.NETWORK_OPTIONS`** holds `com.docker.network.bridge.gateway_mode_ipv4=isolated`, and `setup_commands`
  makes the network with it. Without it an internal network still gives the machine an address on it, and a sealed
  container reached a listener of the machine there. Docker knows the option from version 27.1.
- **The self-test** also asks for an outside name (which must not resolve), tries the machine's own addresses, waits
  for a proxy that was just started, and reads the memory and process limits on a system with cgroup v1.
  `sandbox.run_selftest(box, allow=...)` opens a port on the machine, runs the self-test in the box and returns
  `(passed, report)`. `sandbox.machine_addresses` and `sandbox.Listener` are its parts.
- **Real containers have run now** (Docker 29.10.2, cgroup v1): the proxy, the self-test with 16 checks in the replay
  image, the grader without a network, and Claude Code 2.1.358 in the sealed container against the stand-in.
- **The replay sessions no longer take their flags from `search/headless.py`.** `replay/session.py` holds them:
  `--safe-mode --setting-sources "" --disable-slash-commands --no-session-persistence --strict-mcp-config --tools
  Bash,Edit,Read,Write`, and the variables `CLAUDE_CODE_DISABLE_AUTO_MEMORY`, `CLAUDE_CODE_DISABLE_CLAUDE_MDS`,
  `ENABLE_CLAUDEAI_MCP_SERVERS=false`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`,
  `CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL` and `DISABLE_AUTOUPDATER`. Tried with 2.1.358 and a marker
  in every place the program reads by itself (`replay/tests/test_replay_session.py` repeats it):
  - A session without these takes in memory files of the user, the task's folder and its parents, rules, hooks,
    skills, commands, agents, MCP servers, auto-memory and an installed plugin. With them it takes in none.
  - `--setting-sources ""` does not keep auto-memory out. `--safe-mode` does, and so does either of the first two
    variables.
  - `--bare` gives another agent: the first request was 4,313 bytes against 17,925, and there is no Write tool. So
    the replay runs start the same session for a plan and for an API key, and `--bare` is an option for a key only.
- **The token in a container.** The shell that the model gets has no token variable. `/proc/$PPID/environ` has it.
  `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1` would hide it, but the program then needs bubblewrap, which the image does not
  have, and that was not tried further. A token that an agent commits is in a compressed git object, where
  `limits.scrub` does not see it. The replay run script reads every object through `git cat-file` and deletes the
  git folder of such a workspace after grading.
- **A gap that is left.** Sealed containers that run at the same time share the network and can reach one another.
  One run at a time rules it out.
