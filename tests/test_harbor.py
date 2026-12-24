import json
import os
import subprocess
import sys

import pytest

from evalkit import harbor, pricing
from evalkit.harbor import TaskSpec

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None

#: A Python that has Harbor installed. When set, two tests check this module against Harbor itself.
HARBOR_PYTHON = os.environ.get("HARBOR_PYTHON")

TEST_SH = "#!/bin/bash\npython3 /tests/check.py && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n"


def spec(**kw):
    base = dict(
        name="tom/demo-001",
        instruction="The total comes out one too high. Fix it.",
        dockerfile="FROM python:3.12-slim\nWORKDIR /app\nCOPY app.py /app/app.py\n",
        test_sh=TEST_SH,
        solve_sh="#!/bin/bash\nset -e\npatch -p1 < /solution/fix.patch\n",
        environment_files={"app.py": "def total(xs):\n    return sum(xs) + 1\n"},
        test_files={"check.py": "from app import total\nassert total([1, 2]) == 3\n"},
        solution_files={"fix.patch": b"--- a/app.py\n+++ b/app.py\n"},
        description='Off by one in "total"',
        metadata={"kind": "B", "date": "2026-11-02", "sources": ["app.py"], "limits": {"seconds": 20}},
    )
    base.update(kw)
    return TaskSpec(**base)


def test_write_task_makes_harbors_layout(tmp_path):
    folder = harbor.write_task(tmp_path / "tasks" / "demo-001", spec())
    files = sorted(os.path.relpath(os.path.join(root, f), folder) for root, _, fs in os.walk(folder) for f in fs)
    assert files == ["environment/Dockerfile", "environment/app.py", "instruction.md", "solution/fix.patch",
                     "solution/solve.sh", "task.toml", "tests/check.py", "tests/test.sh"]
    assert os.access(os.path.join(folder, "tests", "test.sh"), os.X_OK)
    assert os.access(os.path.join(folder, "solution", "solve.sh"), os.X_OK)
    test_sh = open(os.path.join(folder, "tests", "test.sh")).read().splitlines()
    assert test_sh[0] == "#!/bin/bash" and harbor.CANARY in test_sh[1]  # the canary goes after the shebang
    assert open(os.path.join(folder, "environment", "Dockerfile")).read().startswith(f"# {harbor.CANARY}\nFROM")
    assert open(os.path.join(folder, "instruction.md")).read().startswith(f"<!-- {harbor.CANARY} -->")
    assert harbor.read_instruction(folder) == "The total comes out one too high. Fix it.\n"
    assert harbor.CANARY not in open(os.path.join(folder, "environment", "app.py")).read()


@pytest.mark.skipif(tomllib is None, reason="tomllib needs Python 3.11")
def test_task_toml_says_what_the_spec_says(tmp_path):
    folder = harbor.write_task(tmp_path / "t", spec(cpus=2, memory_mb=4096, agent_timeout_s=900))
    with open(os.path.join(folder, "task.toml"), "rb") as fh:
        data = tomllib.load(fh)
    assert data["schema_version"] == "1.4"
    assert data["task"] == {"name": "tom/demo-001", "version": "1.0.0", "description": 'Off by one in "total"', "keywords": []}
    assert data["agent"] == {"timeout_sec": 900.0, "network_mode": "no-network"}
    assert data["verifier"] == {"timeout_sec": 600.0, "network_mode": "no-network"}
    assert data["environment"] == {"build_timeout_sec": 600.0, "cpus": 2, "memory_mb": 4096}
    assert data["metadata"] == {"kind": "B", "date": "2026-11-02", "sources": ["app.py"], "limits": {"seconds": 20}}


@pytest.mark.skipif(tomllib is None, reason="tomllib needs Python 3.11")
def test_allowlist_hosts_are_written_and_checked(tmp_path):
    folder = harbor.write_task(tmp_path / "t", spec(agent_network="allowlist", agent_allowed_hosts=("example.com",),
                                                    verifier_network="public", canary=False))
    data = tomllib.loads(open(os.path.join(folder, "task.toml")).read())
    assert data["agent"]["allowed_hosts"] == ["example.com"] and data["verifier"]["network_mode"] == "public"
    assert harbor.CANARY not in open(os.path.join(folder, "task.toml")).read()
    with pytest.raises(ValueError, match="allowlist"):
        harbor.task_toml(spec(agent_allowed_hosts=("example.com",)))


@pytest.mark.parametrize("change, message", [
    (dict(name="demo-001"), "org/name"),
    (dict(agent_network="offline"), "agent_network"),
    (dict(instruction="  "), "instruction is empty"),
    (dict(test_sh="#!/bin/bash\nexit 0\n"), "reward"),
    (dict(test_files={"../escape.py": "x"}), "stay inside"),
    (dict(environment_files={"Dockerfile": "FROM x"}), "own field"),
    (dict(metadata={"when": object()}), "cannot hold"),
])
def test_bad_specs_are_refused(tmp_path, change, message):
    with pytest.raises((ValueError, TypeError), match=message):
        harbor.write_task(tmp_path / "t", spec(**change))
    assert not (tmp_path / "t").exists()


def test_held_back_files_must_not_be_in_the_build_context(tmp_path):
    answer = "from app import total\nassert total([1, 2]) == 3\n"
    leaky = spec(environment_files={"app.py": "x = 1\n", "copy_of_check.py": answer})
    assert harbor.held_back_in_environment(leaky) == ["tests/check.py is the same as environment/copy_of_check.py"]
    with pytest.raises(ValueError, match="visible to the agent"):
        harbor.write_task(tmp_path / "t", leaky)
    assert harbor.held_back_in_environment(spec()) == []


def test_write_task_does_not_overwrite_unless_told(tmp_path):
    folder = tmp_path / "t"
    harbor.write_task(folder, spec())
    (folder / "stale.txt").write_text("old")
    with pytest.raises(FileExistsError):
        harbor.write_task(folder, spec())
    harbor.write_task(folder, spec(), overwrite=True)
    assert not (folder / "stale.txt").exists()


def test_files_can_be_copied_from_disk(tmp_path):
    big = tmp_path / "snapshot.tar"
    big.write_bytes(b"\x00" * 5000)
    folder = harbor.write_task(tmp_path / "t", spec(environment_files={"snapshot.tar": big}))
    assert os.path.getsize(os.path.join(folder, "environment", "snapshot.tar")) == 5000


def test_run_command_builds_the_harbor_line():
    cmd = harbor.run_command("tasks", agent="claude-code", jobs_dir="jobs", job_name="pilot-sonnet-r0",
                             model="claude-sonnet-5-6", effort="medium", n_samples=1, n_concurrent=2,
                             agent_kwargs={"version": "2.1.358", "max_turns": 60, "max_budget_usd": 3, "disable_web_search": True},
                             include=["bm-001", "bm-01*"])
    assert " ".join(cmd) == (
        "harbor run -p tasks -a claude-code -o jobs --job-name pilot-sonnet-r0 -k 1 -n 2 "
        "-m anthropic/claude-sonnet-5-6 --effort medium --ak version=2.1.358 --ak max_turns=60 "
        "--ak max_budget_usd=3 --ak disable_web_search=true -i bm-001 -i bm-01*")
    assert "-m" not in harbor.run_command("tasks", agent="oracle", jobs_dir="jobs", job_name="oracle")


# ---- reading results


def trial_result(task="tom/bm-001", trial="bm-001__AbC1234", agent="claude-code", model="claude-sonnet-5-6",
                 reward=1.0, exception=None, start="2027-01-05T12:00:50Z", end="2027-01-05T12:05:50Z", **over):
    """The parts of Harbor's trial result.json that are read, with the names Harbor 0.31.0 uses."""
    data = {
        "schema_version": 1, "task_name": task, "trial_name": trial,
        "config": {"agent": {"name": agent, "model_name": f"anthropic/{model}" if model else None,
                             "kwargs": {"version": "2.1.358", "max_turns": 60, "max_budget_usd": "3",
                                        "reasoning_effort": "medium", "disable_web_search": True} if model else {}}},
        "agent_info": {"name": agent, "version": "2.1.358" if model else "1.0.0",
                       "model_info": {"name": model, "provider": "anthropic"} if model else None},
        "agent_result": {"n_input_tokens": 660000, "n_cache_tokens": 600000, "n_output_tokens": 10000, "cost_usd": 0.33}
        if model else {"n_input_tokens": None, "n_cache_tokens": None, "n_output_tokens": None, "cost_usd": None},
        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
        "exception_info": {"exception_type": exception, "exception_message": "it went wrong " * 80} if exception else None,
        "started_at": "2027-01-05T12:00:00Z", "finished_at": "2027-01-05T12:06:40Z",
        "environment_setup": {"started_at": "2027-01-05T12:00:00Z", "finished_at": "2027-01-05T12:00:20Z"},
        "agent_execution": {"started_at": start, "finished_at": end},
        "verifier": {"started_at": "2027-01-05T12:05:50Z", "finished_at": "2027-01-05T12:06:35Z"},
        "reward_valid": reward is not None,
    }
    data.update(over)
    return data


def stream(model="claude-sonnet-5-6", subtype="success", text="Fixed it."):
    usage = {"input_tokens": 500, "output_tokens": 800, "cache_creation_input_tokens": 60000, "cache_read_input_tokens": 90000}
    return [
        {"type": "system", "subtype": "init", "model": model, "claude_code_version": "2.1.358", "session_id": "s"},
        {"type": "assistant", "message": {"id": "m1", "model": model, "usage": usage,
                                          "content": [{"type": "tool_use", "name": "Edit", "id": "t", "input": {}}]}},
        {"type": "result", "subtype": subtype, "is_error": subtype != "success", "num_turns": 9, "result": text,
         "total_cost_usd": 0.31, "modelUsage": {model: {"inputTokens": 1000, "outputTokens": 10000,
                                                        "cacheReadInputTokens": 600000, "cacheCreationInputTokens": 60000}}},
    ]


def put_trial(job_dir, result, lines=None):
    folder = job_dir / result["trial_name"]
    (folder / "agent").mkdir(parents=True)
    (folder / "verifier").mkdir()
    (folder / "result.json").write_text(json.dumps(result))
    (folder / "config.json").write_text("{}")
    if lines is not None:
        (folder / "agent" / "claude-code.txt").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return folder


def test_a_trial_with_its_output_stream_gives_exact_tokens(tmp_path):
    job = tmp_path / "jobs" / "pilot-sonnet"
    put_trial(job, trial_result(), stream())
    (job / "result.json").write_text(json.dumps({"n_total_trials": 1}))  # the job's own summary is not a trial
    [rec] = harbor.read_results(tmp_path / "jobs", eval="bugfix")
    assert rec.key() == ("bugfix", "bm-001", "claude-sonnet-5-6", "", "medium", 0)
    assert rec.status == "ok" and rec.reward == 1.0 and rec.scores == {"reward": 1.0}
    assert rec.tokens == {"input": 1000, "cache_write": 60000, "cache_read": 600000, "output": 10000}
    assert rec.cost_usd == pytest.approx(pricing.cost_usd("claude-sonnet-5-6", rec.tokens))
    assert rec.cost_reported_usd == 0.31 and rec.wall_s == 300.0 and rec.agent_version == "2.1.358"
    assert rec.started_at == "2027-01-05T12:00:50Z" and rec.transcript.endswith("agent/claude-code.txt")
    assert rec.extra["job_name"] == "pilot-sonnet" and rec.extra["trial_name"] == "bm-001__AbC1234"
    assert rec.extra["agent_kwargs"] == {"max_turns": 60, "max_budget_usd": "3", "disable_web_search": True, "version": "2.1.358"}
    assert rec.extra["environment_setup_s"] == 20.0 and rec.extra["verifier_s"] == 45.0


def test_without_the_stream_harbors_totals_are_used_and_marked(tmp_path):
    put_trial(tmp_path / "job", trial_result())
    [rec] = harbor.read_results(tmp_path / "job", eval="bugfix")
    assert rec.tokens == {"input": 60000, "cache_write": 0, "cache_read": 600000, "output": 10000}
    assert "cache writes counted as input" in rec.extra["usage_source"]
    assert rec.cost_reported_usd == 0.33 and rec.transcript is None and rec.status == "ok"


@pytest.mark.parametrize("exception, subtype, text, status, stop", [
    ("AgentTimeoutError", None, None, "timeout", "wall_clock"),
    ("NonZeroAgentExitCodeError", "error_max_budget_usd", None, "budget", "max_budget_usd"),
    ("NonZeroAgentExitCodeError", "error_max_turns", None, "timeout", "max_turns"),
    ("NonZeroAgentExitCodeError", None, None, "error", "NonZeroAgentExitCodeError"),
    (None, "success", "Fixed it.", "ok", None),
])
def test_how_a_trial_ended(tmp_path, exception, subtype, text, status, stop):
    lines = stream(subtype=subtype, text=text) if subtype else None
    put_trial(tmp_path / "job", trial_result(exception=exception, reward=0.0), lines)
    [rec] = harbor.read_results(tmp_path / "job", eval="bugfix")
    assert rec.status == status and rec.extra.get("stop") == stop
    if exception:
        assert rec.extra["exception"]["type"] == exception and len(rec.extra["exception"]["message"]) <= 500


def test_oracle_and_nop_trials_cost_nothing(tmp_path):
    put_trial(tmp_path / "oracle", trial_result(agent="oracle", model=None, trial="bm-001__ora"))
    put_trial(tmp_path / "nop", trial_result(agent="nop", model=None, trial="bm-001__nop", reward=0.0))
    by_model = {r.model: r for r in harbor.read_results([tmp_path / "oracle", tmp_path / "nop"], eval="bugfix")}
    assert by_model["oracle"].reward == 1.0 and by_model["nop"].reward == 0.0
    assert by_model["oracle"].cost_usd == 0.0 and by_model["oracle"].effort is None


def test_a_reward_harbor_calls_invalid_is_not_a_score(tmp_path):
    put_trial(tmp_path / "job", trial_result(reward=1.0, reward_valid=False, exception="ApiOverloadedError"), stream())
    put_trial(tmp_path / "job", trial_result(reward=None, trial="bm-002__x", task="tom/bm-002"), stream())
    recs = harbor.read_results(tmp_path / "job", eval="bugfix")
    assert [r.reward for r in recs] == [None, None]


def test_repeats_are_numbered_by_start_time_and_by_job_name(tmp_path):
    job = tmp_path / "jobs" / "full-sonnet"
    for i, minute in enumerate(["12:20", "12:00", "12:10"]):
        put_trial(job, trial_result(trial=f"bm-001__k{i}", start=f"2027-01-05T{minute}:00Z", end=f"2027-01-05T{minute}:30Z"), stream())
    put_trial(tmp_path / "jobs" / "full-sonnet-r2", trial_result(trial="bm-001__later"), stream())
    put_trial(job, trial_result(trial="bm-002__only", task="tom/bm-002"), stream())
    (job / "bm-003__running" / "agent").mkdir(parents=True)  # no result.json yet: left out
    recs = harbor.read_results(tmp_path / "jobs", eval="bugfix", setup="pilot")
    got = [(r.task_id, r.repeat, r.extra["trial_name"]) for r in recs]
    assert got == [("bm-001", 0, "bm-001__k1"), ("bm-001", 1, "bm-001__k2"), ("bm-001", 2, "bm-001__k0"),
                   ("bm-001", 2, "bm-001__later"), ("bm-002", 0, "bm-002__only")]
    assert {r.setup for r in recs} == {"pilot"}
    assert harbor.read_results(tmp_path / "jobs", eval="bugfix", repeat_offset=lambda name: 10)[0].repeat == 10
    with pytest.raises(FileNotFoundError):
        harbor.read_results(tmp_path / "nothing", eval="bugfix")


# ---- against Harbor itself, when a Python with Harbor is given


def _harbor(code, *args):
    out = subprocess.run([HARBOR_PYTHON, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


@pytest.mark.skipif(not HARBOR_PYTHON, reason="set HARBOR_PYTHON to a Python that has Harbor installed")
def test_harbor_loads_a_written_task(tmp_path):
    folder = harbor.write_task(tmp_path / "demo-001", spec(cpus=2, memory_mb=4096))
    code = (
        "import sys, json\n"
        "from harbor.models.task.task import Task\n"
        "t = Task(sys.argv[1])\n"
        "print(json.dumps({'name': t.name, 'instruction': t.instruction, 'agent_net': t.config.agent.network_mode.value,\n"
        "  'verifier_net': t.config.verifier.network_mode.value, 'env_net': t.config.environment.network_mode.value,\n"
        "  'agent_timeout': t.config.agent.timeout_sec, 'kind': t.config.metadata['kind'], 'cpus': t.config.environment.cpus,\n"
        "  'valid': Task.is_valid_dir(sys.argv[1])}))\n"
    )
    seen = json.loads(_harbor(code, folder))
    assert seen == {"name": "tom/demo-001", "instruction": "The total comes out one too high. Fix it.\n",
                    "agent_net": "no-network", "verifier_net": "no-network", "env_net": "public",
                    "agent_timeout": 1800.0, "kind": "B", "cpus": 2, "valid": True}


@pytest.mark.skipif(not HARBOR_PYTHON, reason="set HARBOR_PYTHON to a Python that has Harbor installed")
def test_a_result_written_by_harbors_own_models_is_read(tmp_path):
    code = (
        "import sys\n"
        "from datetime import datetime, timezone, timedelta\n"
        "from harbor.models.trial.result import TrialResult, AgentInfo, ModelInfo, TimingInfo, ExceptionInfo\n"
        "from harbor.models.trial.config import TrialConfig, TaskConfig, AgentConfig\n"
        "from harbor.models.agent.context import AgentContext\n"
        "from harbor.models.verifier.result import VerifierResult\n"
        "from harbor.models.task.id import LocalTaskId\n"
        "from harbor.trial.errors import AgentTimeoutError\n"
        "t0 = datetime(2027, 1, 5, 12, 0, 0, tzinfo=timezone.utc)\n"
        "cfg = TrialConfig(task=TaskConfig(path='tasks/bm-001'), trial_name='bm-001__AbC1234',\n"
        "    agent=AgentConfig(name='claude-code', model_name='anthropic/claude-opus-5-6', kwargs={'reasoning_effort': 'high', 'max_turns': 60}))\n"
        "try:\n    raise AgentTimeoutError('Agent execution timed out after 1800 seconds')\n"
        "except Exception as e:\n    exc = ExceptionInfo.from_exception(e)\n"
        "r = TrialResult(task_name='tom/bm-001', trial_name='bm-001__AbC1234', trial_uri='file:///x', task_id=LocalTaskId(path='tasks/bm-001'),\n"
        "    task_checksum='abc', config=cfg, agent_info=AgentInfo(name='claude-code', version='2.1.358', model_info=ModelInfo(name='claude-opus-5-6', provider='anthropic')),\n"
        "    agent_result=AgentContext(n_input_tokens=1000, n_cache_tokens=400, n_output_tokens=50, cost_usd=0.01),\n"
        "    verifier_result=VerifierResult(rewards={'reward': 0}), exception_info=exc, started_at=t0, finished_at=t0 + timedelta(seconds=1900),\n"
        "    agent_execution=TimingInfo(started_at=t0, finished_at=t0 + timedelta(seconds=1800)))\n"
        "open(sys.argv[1], 'w').write(r.model_dump_json())\n"
    )
    folder = tmp_path / "job" / "bm-001__AbC1234"
    (folder / "agent").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    _harbor(code, folder / "result.json")
    [rec] = harbor.read_results(tmp_path / "job", eval="bugfix")
    assert rec.key() == ("bugfix", "bm-001", "claude-opus-5-6", "", "high", 0)
    assert rec.status == "timeout" and rec.reward == 0.0 and rec.wall_s == 1800.0
    assert rec.tokens == {"input": 600, "cache_write": 0, "cache_read": 400, "output": 50}
