"""Tests of evalkit.sandbox: the container command it builds, the check that reads a command
back, and the allow-list proxy, which is run for real on this machine's loopback address."""
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time

import pytest

from evalkit import sandbox
from evalkit.sandbox import Mount, Sandbox

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _box(**changes):
    base = dict(image="replay-e1", workspace="/runs/r1/workspace", workdir="/work/repo",
                mounts=(Mount("/data/inputs/E1", "/mnt/shared"),
                        Mount("/runs/r1/results", "/mnt/shared/results/E1_x", read_only=False)),
                env={"SHARED": "/mnt/shared"}, run_id="E1.sonnet.0", name="replay-E1-sonnet-0")
    base.update(changes)
    return Sandbox(**base)


def _pairs(cmd):
    """Options of a built command as (option, value) pairs, and the image with what follows it."""
    opts, rest = sandbox._options(cmd)
    return opts, rest


# ---------------------------------------------------------------------------------------------
# the command

def test_command_has_every_part_of_the_seal():
    cmd = _box().command(["claude", "--bare", "-p", "do the task"])
    opts, rest = _pairs(cmd)
    assert cmd[:2] == ["docker", "run"] and rest == ["replay-e1", "claude", "--bare", "-p", "do the task"]
    assert ("--network", "evalkit-sealed") in opts            # the internal network, never host or bridge
    assert ("--user", "1000:1000") in opts                    # not root
    assert ("--cap-drop", "ALL") in opts and ("--security-opt", "no-new-privileges") in opts
    assert ("--read-only", None) in opts                      # the image cannot be changed
    assert ("--memory", "8g") in opts and ("--memory-swap", "8g") in opts
    assert ("--pids-limit", "512") in opts and ("--cpus", "2") in opts
    assert ("--rm", None) in opts and ("--pull", "never") in opts
    tmpfs = [v for k, v in opts if k == "--tmpfs"]
    assert any(v.startswith("/home/agent:") and "uid=1000" in v and "mode=0700" in v for v in tmpfs)  # empty home
    assert any(v.startswith("/tmp:") for v in tmpfs)
    mounts = [v for k, v in opts if k == "-v"]
    assert mounts == ["/runs/r1/workspace:/work/repo:rw", "/data/inputs/E1:/mnt/shared:ro",
                      "/runs/r1/results:/mnt/shared/results/E1_x:rw"]
    assert ("-w", "/work/repo") in opts


def test_env_proxy_and_secrets_by_name_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    cmd = _box().command(["true"])
    env = [v for k, v in _pairs(cmd)[0] if k == "-e"]
    assert "HOME=/home/agent" in env and "SHARED=/mnt/shared" in env
    assert "HTTPS_PROXY=http://E1.sonnet.0:x@evalkit-proxy:3128" in env and "https_proxy=http://E1.sonnet.0:x@evalkit-proxy:3128" in env
    assert "ANTHROPIC_API_KEY" in env                          # the name alone: Docker reads the value itself
    assert "sk-secret-value" not in sandbox.show(cmd)
    # with no network there is no proxy either
    cmd = _box(network="none", proxy=None).command(["true"])
    assert not [v for k, v in _pairs(cmd)[0] if k == "-e" and "proxy" in v.lower()]
    assert sandbox.problems(cmd, workspace_target="/work/repo", writable=["/mnt/shared/results/E1_x"]) == []


def test_command_refuses_bad_input():
    with pytest.raises(ValueError):
        _box().command("claude -p x")                           # a string, not a list
    with pytest.raises(ValueError):
        _box().command([])
    with pytest.raises(ValueError):
        _box(workspace="runs/r1").command(["true"])             # not absolute
    with pytest.raises(ValueError):
        _box(mounts=(Mount("/a:b", "/c"),)).command(["true"])
    with pytest.raises(ValueError):
        _box(name="bad name").command(["true"])
    with pytest.raises(ValueError):
        _box(env={"ANTHROPIC_API_KEY": "sk-x"}).command(["true"])  # a secret never gets a value here
    with pytest.raises(ValueError):
        _box(name=None).stop_command()
    assert _box().stop_command() == ["docker", "kill", "replay-E1-sonnet-0"]
    assert _box().wrap(["true"]) == _box().command(["true"])


def test_show_quotes_for_a_shell():
    assert sandbox.show(["claude", "-p", "it's a task", "--tools", "Bash,Read"]) == \
        "claude -p 'it'\"'\"'s a task' --tools Bash,Read"


# ---------------------------------------------------------------------------------------------
# reading a command back

OK = dict(workspace_target="/work/repo", writable=["/mnt/shared/results/E1_x"])


def test_a_built_command_has_no_problems():
    cmd = _box().command(["claude", "--bare", "-p", "x"])
    assert sandbox.problems(cmd, **OK) == []
    # without being told what may be writable, the two read-write mounts are reported
    assert len(sandbox.problems(cmd)) == 2


def _swap(cmd, option, value):
    cmd = list(cmd)
    cmd[cmd.index(option) + 1] = value
    return cmd


def _insert(cmd, *extra):
    cmd = list(cmd)
    at = cmd.index("--network")
    return cmd[:at] + list(extra) + cmd[at:]


@pytest.mark.parametrize("change, word", [
    (lambda c: _swap(c, "--network", "host"), "route to the internet"),
    (lambda c: _swap(c, "--network", "bridge"), "route to the internet"),
    (lambda c: _swap(c, "--network", "mynet"), "not made by evalkit"),
    (lambda c: _swap(c, "--user", "0:0"), "root"),
    (lambda c: _swap(c, "--user", "root"), "root"),
    (lambda c: _swap(c, "--cap-drop", "NET_RAW"), "capabilities are not dropped"),
    (lambda c: _insert(c, "--cap-add", "NET_ADMIN"), "added back"),
    (lambda c: _insert(c, "--privileged"), "--privileged"),
    (lambda c: _insert(c, "-p", "8080:80"), "-p is not allowed"),
    (lambda c: _insert(c, "--pid", "host"), "--pid host"),
    (lambda c: _insert(c, "--env-file", "/home/tom/.env"), "--env-file"),
    (lambda c: [x for x in c if x != "--read-only"], "--read-only is missing"),
    (lambda c: [x for i, x in enumerate(c) if x != "--memory" and c[i - 1] != "--memory"], "no --memory limit"),
    (lambda c: [x for i, x in enumerate(c) if x != "--pids-limit" and c[i - 1] != "--pids-limit"], "no --pids-limit"),
    (lambda c: _insert(c, "-v", "/home/tom:/home/agent:ro"), "home folder"),
    (lambda c: _insert(c, "-v", "/home/tom/.claude:/home/agent/.claude:ro"), "home folder"),
    (lambda c: _insert(c, "-v", "/mnt/tensor:/mnt/tensor"), "/mnt/tensor is mounted read-write"),
    (lambda c: _insert(c, "-v", "/var/run/docker.sock:/var/run/docker.sock:ro"), "must not be mounted"),
    (lambda c: _insert(c, "-v", "cache:/cache:ro"), "not a host path"),
    (lambda c: _insert(c, "-e", "ANTHROPIC_API_KEY=sk-live"), "pass it by name"),
    (lambda c: [x for x in c if not x.startswith(("HTTPS_PROXY=", "https_proxy="))], "HTTPS_PROXY is not set"),
    (lambda c: _insert(c, "--mount", "type=bind,src=/x,dst=/y"), "--mount"),
])
def test_each_way_of_breaking_the_seal_is_reported(change, word):
    cmd = change(_box().command(["claude", "--bare", "-p", "x"]))
    found = sandbox.problems(cmd, **OK)
    assert any(word in p for p in found), found


def test_home_mount_variants():
    # a bind mount over a parent of the home hides the in-memory home behind host files
    cmd = _insert(_box().command(["true"]), "-v", "/home:/home:ro")
    assert any("home folder" in p for p in sandbox.problems(cmd, **OK))
    # the home must be one of the --tmpfs folders
    cmd = _box().command(["true"])
    at = next(i for i, x in enumerate(cmd) if x.startswith("/home/agent:"))
    cmd = cmd[:at - 1] + cmd[at + 1:]
    assert sandbox.problems(cmd, **OK) == ["the home folder /home/agent is not a fresh in-memory file system (--tmpfs)"]


def test_problems_on_something_that_is_not_docker_run():
    assert sandbox.problems(["docker", "build", "."]) == ["not a `docker run` command"]
    assert sandbox.problems(["ls"]) == ["not a `docker run` command"]


# ---------------------------------------------------------------------------------------------
# the network and the proxy container

def test_setup_and_teardown_commands(tmp_path):
    cmds = sandbox.setup_commands(("api.anthropic.com:443",), log_dir=str(tmp_path), user="1000:1000")
    # internal: no route out. isolated: no address on this machine, so its own services are out of reach too
    assert cmds[0] == ["docker", "network", "create", "--internal", "-o",
                       "com.docker.network.bridge.gateway_mode_ipv4=isolated", "evalkit-sealed"]
    start = cmds[1]
    assert start[:3] == ["docker", "run", "-d"] and "--name" in start and "evalkit-proxy" in start
    assert start[start.index("--network") + 1] == "evalkit-sealed"
    assert f"{os.path.abspath(sandbox.__file__)}:/proxy.py:ro" in start and f"{tmp_path}:/log:rw" in start
    tail = start[start.index("python:3.12-slim"):]
    assert tail == ["python:3.12-slim", "python3", "/proxy.py", "proxy", "--listen", "0.0.0.0:3128",
                    "--log", "/log/proxy.jsonl", "--allow", "api.anthropic.com:443"]
    # the proxy is the only container that is also on a network with a route out
    assert cmds[2] == ["docker", "network", "connect", "bridge", "evalkit-proxy"]
    assert sandbox.teardown_commands() == [["docker", "rm", "-f", "evalkit-proxy"], ["docker", "network", "rm", "evalkit-sealed"]]
    with pytest.raises(ValueError):
        sandbox.setup_commands(("api.anthropic.com",))           # no port


def test_allow_list_rules():
    allow = ("api.anthropic.com:443", ".amazonaws.com:443")
    assert sandbox.is_allowed("api.anthropic.com:443", allow)
    assert sandbox.is_allowed("API.Anthropic.com:443", allow)
    assert not sandbox.is_allowed("api.anthropic.com:80", allow)
    assert not sandbox.is_allowed("github.com:443", allow)
    assert not sandbox.is_allowed("api.anthropic.com.evil.org:443", allow)
    assert not sandbox.is_allowed("evil-api.anthropic.com:443", allow)       # no leading dot: exact name only
    assert sandbox.is_allowed("bedrock-runtime.us-west-2.amazonaws.com:443", allow)
    assert not sandbox.is_allowed("evilamazonaws.com:443", allow)
    assert not sandbox.is_allowed("http://api.anthropic.com/", allow)        # not host:port
    assert not sandbox.is_allowed("", allow) and not sandbox.is_allowed("api.anthropic.com", allow)
    for bad in ("nohost", ":443", "host:0", "host:99999", "ho st:443"):
        with pytest.raises(ValueError):
            sandbox.parse_allow(bad)


# ---------------------------------------------------------------------------------------------
# the proxy, run for real on the loopback address

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Echo(threading.Thread):
    """A stand-in for the model API: it sends back whatever it receives, in upper case."""

    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]

    def run(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                data = conn.recv(1000)
                if data:
                    conn.sendall(data.upper())


@pytest.fixture
def proxy(tmp_path):
    echo = _Echo()
    echo.start()
    port = _free_port()
    log = tmp_path / "proxy.jsonl"
    proc = subprocess.Popen([sys.executable, "-m", "evalkit.sandbox", "proxy", "--listen", f"127.0.0.1:{port}",
                             "--allow", f"127.0.0.1:{echo.port}", "--log", str(log)],
                            env={**os.environ, "PYTHONPATH": SRC}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError("the proxy did not start: " + proc.stderr.read().decode()[-500:])
        yield dict(port=port, echo_port=echo.port, log=log)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        echo.sock.close()


def _connect(proxy_port, target, auth=None):
    s = socket.create_connection(("127.0.0.1", proxy_port), timeout=5)
    head = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n"
    if auth:
        import base64
        head += "Proxy-Authorization: Basic " + base64.b64encode(auth.encode()).decode() + "\r\n"
    s.sendall((head + "\r\n").encode())
    reply = b""
    while b"\r\n\r\n" not in reply:
        chunk = s.recv(200)
        if not chunk:
            break
        reply += chunk
    return s, reply.decode("latin-1").split("\r\n")[0]


def test_proxy_lets_the_allowed_host_through_and_nothing_else(proxy):
    # the allowed target: a tunnel opens, and bytes pass both ways
    s, status = _connect(proxy["port"], f"127.0.0.1:{proxy['echo_port']}", auth="E1.sonnet.0:x")
    assert status == "HTTP/1.1 200 Connection established"
    s.sendall(b"hello api")
    assert s.recv(100) == b"HELLO API"
    s.close()
    # any other port or host: refused, and no connection is opened
    other = _free_port()
    for target in (f"127.0.0.1:{other}", "github.com:443", "raw.githubusercontent.com:443", "localhost:" + str(proxy["echo_port"])):
        s, status = _connect(proxy["port"], target, auth="E1.sonnet.0:x")
        assert status == "HTTP/1.1 403 Forbidden", target
        s.close()
    # a plain request through the proxy (not CONNECT) is refused too, even for the allowed host
    s = socket.create_connection(("127.0.0.1", proxy["port"]), timeout=5)
    s.sendall(f"GET http://127.0.0.1:{proxy['echo_port']}/ HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    assert s.recv(100).startswith(b"HTTP/1.1 403")
    s.close()
    s, status = _connect(proxy["port"], f"127.0.0.1:{other}")   # another run, with no id
    s.close()

    time.sleep(0.2)
    lines = sandbox.read_proxy_log(proxy["log"])
    assert len(lines) == 7
    mine = sandbox.read_proxy_log(proxy["log"], run_id="E1.sonnet.0")
    assert len(mine) == 5 and [r["allowed"] for r in mine] == [True, False, False, False, False]
    refused = sandbox.denied(mine)
    assert [r["target"] for r in refused][1:3] == ["github.com:443", "raw.githubusercontent.com:443"]
    assert all(r["method"] == "CONNECT" and r["client"] == "127.0.0.1" for r in mine)
    assert sandbox.read_proxy_log(str(proxy["log"]) + ".missing") == []


@pytest.fixture
def open_tmp():
    """A temporary folder that any user can enter. pytest's own is closed to others, and when the
    tests run as root the check below runs as another user."""
    import shutil
    import tempfile
    path = tempfile.mkdtemp(prefix="evalkit-selftest-")
    os.chmod(path, 0o755)
    try:
        yield __import__("pathlib").Path(path)
    finally:
        for folder, dirs, _files in os.walk(path):
            for d in dirs:
                os.chmod(os.path.join(folder, d), 0o755)
        shutil.rmtree(path, ignore_errors=True)


def test_selftest_script_passes_and_fails_as_it_should(proxy, open_tmp):
    tmp_path = open_tmp
    home = tmp_path / "home"
    work = tmp_path / "work"
    ro = tmp_path / "inputs"
    for d in (home, work, ro):
        d.mkdir()
    closed = _free_port()
    want = {"read_only": [str(ro)], "writable": [str(work)], "direct_must_fail": [f"127.0.0.1:{closed}"],
            "proxy_must_allow": [f"127.0.0.1:{proxy['echo_port']}"], "proxy_must_refuse": ["github.com:443"],
            "limits": False}
    kwargs = {}
    if os.getuid() == 0:  # the check wants a user who is not root; run it as "nobody" when the tests run as root
        for d in (home, work):
            os.chown(d, 65534, 65534)
        kwargs = dict(user=65534, group=65534)
    else:
        os.chmod(ro, stat.S_IRUSR | stat.S_IXUSR)
    env = {"HOME": str(home), "HTTPS_PROXY": f"http://selftest:x@127.0.0.1:{proxy['port']}", "PATH": os.environ.get("PATH", "")}

    def run(wanted):
        done = subprocess.run([sys.executable, "-I", "-c", sandbox.SELFTEST, json.dumps(wanted)], env=env,
                              capture_output=True, text=True, cwd="/", **kwargs)
        return done.returncode, json.loads(done.stdout)

    code, report = run(want)
    assert code == 0 and all(v["ok"] for v in report.values()), report
    assert {"not root", "home is empty and writable", f"read-only: {ro}", f"writable: {work}",
            "proxy refuses github.com:443"} <= set(report)
    # now ask for things that are not so: each one fails on its own line
    bad = dict(want, proxy_must_allow=["github.com:443"], proxy_must_refuse=[f"127.0.0.1:{proxy['echo_port']}"],
               direct_must_fail=[f"127.0.0.1:{proxy['echo_port']}"], read_only=[str(work)])
    code, report = run(bad)
    failed = sorted(k for k, v in report.items() if not v["ok"])
    assert code == 1 and failed == sorted([
        "proxy allows github.com:443", f"proxy refuses 127.0.0.1:{proxy['echo_port']}",
        f"no direct route to 127.0.0.1:{proxy['echo_port']}", f"read-only: {work}"]), report
    os.chmod(ro, 0o755)


def test_selftest_script_reports_a_way_to_the_machine_and_a_name_that_resolves(proxy, open_tmp):
    home = open_tmp / "home"
    home.mkdir()
    kwargs = {}
    if os.getuid() == 0:
        os.chown(home, 65534, 65534)
        kwargs = dict(user=65534, group=65534)
    env = {"HOME": str(home), "HTTPS_PROXY": f"http://selftest:x@127.0.0.1:{proxy['port']}", "PATH": os.environ.get("PATH", "")}

    def run(wanted):
        done = subprocess.run([sys.executable, "-I", "-c", sandbox.SELFTEST, json.dumps(wanted)], env=env,
                              capture_output=True, text=True, cwd="/", **kwargs)
        return done.returncode, json.loads(done.stdout)

    closed = _free_port()
    code, report = run({"host_must_fail": [f"127.0.0.1:{closed}"]})
    assert code == 0 and report[f"no way to the machine that runs the container, at 127.0.0.1:{closed}"]["ok"]
    with sandbox.Listener() as listener:
        code, report = run({"host_must_fail": [f"127.0.0.1:{listener.port}"], "must_not_resolve": ["localhost"]})
        assert code == 1
        assert not report[f"no way to the machine that runs the container, at 127.0.0.1:{listener.port}"]["ok"]
        assert not report["no address is given for the name localhost"]["ok"]
        time.sleep(0.2)
        assert listener.peers == ["127.0.0.1"]


def _fake_docker(tmp_path, monkeypatch, body):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text(f"#!{sys.executable}\nimport json, subprocess, sys\n{body}\n")
    os.chmod(fake / "docker", 0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")


def test_the_addresses_of_this_machine_as_a_container_could_try_them(tmp_path, monkeypatch):
    # the sealed network has no address here, so the first one of its range is tried; the bridge has one
    # Docker 29 prints "invalid IP" where a network has no gateway
    _fake_docker(tmp_path, monkeypatch, "print('172.30.0.0/16|invalid IP ' if sys.argv[3] == 'evalkit-sealed' else '172.17.0.0/16|172.17.0.1 ')")
    found = sandbox.machine_addresses()
    assert found[:2] == ["172.30.0.1", "172.17.0.1"] and not any(a.startswith("127.") for a in found)
    assert sandbox.machine_addresses("none")[0] == "172.17.0.1"


def test_run_selftest_adds_the_way_back_to_this_machine(tmp_path, monkeypatch):
    # a stand-in for docker that says all is well: the report gets one more line, from this side
    _fake_docker(tmp_path, monkeypatch, "print('10.9.0.0/16| ' if sys.argv[1] == 'network' else json.dumps({'not root': {'ok': True, 'detail': ''}}))")
    passed, report = sandbox.run_selftest(_box())
    assert passed and report["this machine saw no connection from the container"] == {"ok": True, "detail": ""}
    # a stand-in that connects to this machine, as a container on a network that is not isolated could
    body = ("if sys.argv[1] == 'network':\n    print('127.0.0.0/8|127.0.0.1 ')\nelse:\n"
            "    import socket\n    want = json.loads(sys.argv[-1])\n"
            "    for target in want['host_must_fail']:\n"
            "        try: socket.create_connection(('127.0.0.1', int(target.rpartition(':')[2])), timeout=3).close()\n"
            "        except OSError: pass\n    print(json.dumps({'not root': {'ok': True, 'detail': ''}}))")
    (tmp_path / "bin" / "docker").write_text(f"#!{sys.executable}\nimport json, subprocess, sys\n{body}\n")
    passed, report = sandbox.run_selftest(_box())
    assert not passed and report["this machine saw no connection from the container"]["detail"] == "127.0.0.1"
    # and one that does not answer with a report
    (tmp_path / "bin" / "docker").write_text("#!/bin/sh\necho 'Unable to find image' >&2\nexit 125\n")
    passed, report = sandbox.run_selftest(_box())
    assert not passed and "Unable to find image" in report["the check ran in the container"]["detail"]


def test_limits_are_read_where_older_systems_keep_them():
    # the script looks in two places for each limit; "max" and a number near 2**63 both mean no limit
    assert "/sys/fs/cgroup/memory/memory.limit_in_bytes" in sandbox.SELFTEST and "/sys/fs/cgroup/pids/pids.max" in sandbox.SELFTEST
    assert "2 ** 60" in sandbox.SELFTEST


def test_selftest_command_is_a_sealed_command():
    box = _box()
    cmd = sandbox.selftest_command(box)
    assert sandbox.problems(cmd, **OK) == []
    want = json.loads(cmd[-1])
    assert cmd[-4:-1] == ["python3", "-c", sandbox.SELFTEST]
    assert want["read_only"] == ["/mnt/shared"] and want["writable"] == ["/work/repo", "/mnt/shared/results/E1_x"]
    assert want["proxy_must_allow"] == ["api.anthropic.com:443"] and "github.com:443" in want["proxy_must_refuse"]
    assert want["must_not_resolve"] == ["github.com"] and want["host_must_fail"] == []
    assert json.loads(sandbox.selftest_command(box, host=["172.18.0.1:4000"])[-1])["host_must_fail"] == ["172.18.0.1:4000"]


# ---------------------------------------------------------------------------------------------
# the command line, with a stand-in for docker

def test_cli_prints_by_default_and_runs_only_with_run(tmp_path, monkeypatch, capsys):
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text(f"#!/bin/sh\necho \"$@\" >> {calls}\n")
    os.chmod(fake / "docker", 0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    assert sandbox.main(["setup", "--log-dir", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert "docker network create --internal -o com.docker.network.bridge.gateway_mode_ipv4=isolated evalkit-sealed" in out.out
    assert "Nothing was run" in out.err
    assert not calls.exists()
    assert sandbox.main(["setup", "--log-dir", str(tmp_path), "--run"]) == 0
    lines = calls.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("network create --internal -o ") and lines[0].endswith(" evalkit-sealed")
    assert lines[2] == "network connect bridge evalkit-proxy"
    assert sandbox.main(["teardown", "--run"]) == 0
    assert calls.read_text().splitlines()[3:] == ["rm -f evalkit-proxy", "network rm evalkit-sealed"]
    assert sandbox.main(["selftest", "--image", "img", "--workspace", str(tmp_path), "--read-only", f"{tmp_path}:/mnt/in"]) == 0
    assert "--network evalkit-sealed" in capsys.readouterr().out
    assert len(calls.read_text().splitlines()) == 5


def test_cli_stops_at_the_first_failing_command(tmp_path, monkeypatch, capsys):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text("#!/bin/sh\nexit 3\n")
    os.chmod(fake / "docker", 0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    assert sandbox.main(["setup", "--run"]) == 3
    assert capsys.readouterr().out.count("docker ") == 1


def test_standard_input_is_kept_open_for_the_agents_prompt():
    cmd = Sandbox(image="img", workspace="/runs/r1/ws").command(["claude", "-p"])
    assert cmd[:6] == ["docker", "run", "--rm", "--init", "--pull=never", "-i"]
    assert sandbox.problems(cmd, workspace_target="/work") == []
    assert "-i" not in Sandbox(image="img", workspace="/runs/r1/ws", stdin=False).command(["true"])


def test_wrap_fits_the_agent_runner():
    from evalkit import agents
    box = Sandbox(image="img", workspace="/runs/r1/ws", run_id="r1")
    agent = agents.ClaudeCodeAgent(wrap=box.wrap)
    inner = agent.command(model="claude-haiku-5-5", effort="low", max_usd=1.0)
    cmd = agent.wrap(inner, "/runs/r1/ws", {"ANTHROPIC_API_KEY": "not-shown"})
    assert cmd == box.command(inner) and cmd[-len(inner):] == inner
    assert "not-shown" not in " ".join(cmd)
