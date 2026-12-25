# agent-evals

`evalkit` is a small harness for comparing language models and agents on tasks with a known answer. It uses only
the Python standard library, plus numpy for the statistics.

It holds the parts that an evaluation needs whatever its subject: run records, token prices, starting Claude Code
without a terminal and reading its output, reading and writing Harbor tasks and jobs, a queue that waits for the usage
limits of a Claude plan, paired bootstrap intervals and power by simulation, retrieval metrics, leak checks for hidden
answers, a sealed container, and a stand-in for the model API to rehearse with.

`docs/design.md` describes each module and why it works the way it does.

```
pip install -e ".[dev]"
pytest
```
