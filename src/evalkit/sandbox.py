"""The container command for one sealed agent run.

An agent that is being evaluated must not be able to look the answer up. This module builds the
``docker run`` command that gives it:

- **no network but the model API**. The container sits on a Docker network marked internal, which
  has no route out. The only other container on it is a small proxy, and the proxy opens
  connections to the hosts on its allow-list (by default ``api.anthropic.com:443``) and to
  nothing else. The proxy is in this file too (:func:`start_proxy`), and it logs every request.
- **an empty home**. The home folder is a fresh in-memory file system, so no earlier session, no
  memory file and no login from the host are there.
- **a user that is not root**, with all capabilities dropped and no way to gain new ones.
- **memory, process and CPU limits**.
- **read-only inputs**. Every mount is read-only unless it says otherwise, and so is the image.

Nothing here starts a model. The module only builds commands (lists of strings), and the caller
runs them. :func:`problems` reads a command back and lists every way in which it is not sealed,
so a run script can refuse to start one that was changed by hand.

Use::

    box = Sandbox(image="replay-e127", workspace="/runs/r1/workspace", workdir="/work/repo",
                  mounts=(Mount("/data/inputs/E127", "/mnt/shared"),), run_id="r1")
    for cmd in setup_commands():      # once per machine: the network and the proxy
        subprocess.run(cmd, check=True)
    subprocess.run(box.command(["claude", "--bare", "-p", "..."]))

``python -m evalkit.sandbox setup`` prints the setup commands and ``selftest`` prints a check to
run on a new machine. Both only run anything with ``--run``.

Only the standard library is used.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Sequence

#: The model API. A run may open connections to these and to nothing else.
DEFAULT_ALLOW = ("api.anthropic.com:443",)

NETWORK = "evalkit-sealed"  #: name of the internal Docker network
PROXY_NAME = "evalkit-proxy"  #: name of the proxy container, also its host name on the network
PROXY_PORT = 3128
PROXY_IMAGE = "python:3.12-slim"  #: any image with Python 3.10 or newer runs the proxy

#: Variables given to the container by name only. Docker reads the value from the caller's own
#: environment, so a key never appears in a command, a log or a dry run.
SECRET_ENV = ("ANTHROPIC_API_KEY",)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class Mount:
    """One folder or file of the host, shown inside the container. Read-only unless stated."""

    source: str  #: absolute path on the host
    target: str  #: absolute path in the container
    read_only: bool = True

    def spec(self) -> str:
        for name, value in (("source", self.source), ("target", self.target)):
            if not value.startswith("/"):
                raise ValueError(f"mount {name} must be an absolute path, got {value!r}")
            if ":" in value or "," in value:
                raise ValueError(f"mount {name} cannot hold ':' or ',', got {value!r}")
        return f"{self.source}:{self.target}:{'ro' if self.read_only else 'rw'}"


@dataclass(frozen=True)
class Sandbox:
    """What one sealed run may see and use. :meth:`command` turns it into ``docker run``."""

    image: str
    workspace: str  #: host folder that the agent may change, mounted read-write at ``workdir``
    workdir: str = "/work"
    mounts: tuple = ()  #: more folders (:class:`Mount`), read-only unless they say otherwise
    env: dict = field(default_factory=dict)  #: variables set in the container, with their values
    pass_env: tuple = SECRET_ENV  #: variables passed by name, values taken from the caller
    run_id: str = ""  #: shown in the proxy's log, so its lines can be told apart by run
    name: "str | None" = None  #: container name. Give one to be able to stop the run
    network: str = NETWORK
    proxy: "str | None" = f"{PROXY_NAME}:{PROXY_PORT}"  #: None with network "none": no network at all
    user: str = "1000:1000"
    home: str = "/home/agent"
    memory: str = "8g"
    cpus: float = 2.0
    pids: int = 512
    tmp_size: str = "2g"
    home_size: str = "1g"
    runtime: str = "docker"
    stdin: bool = True  #: keep standard input open (``-i``): a headless agent reads its prompt from it

    def proxy_url(self) -> "str | None":
        """The proxy address as the agent gets it. The run id rides along as a user name."""
        if not self.proxy:
            return None
        tag = re.sub(r"[^A-Za-z0-9_.-]", "-", self.run_id) if self.run_id else ""
        return f"http://{tag}:x@{self.proxy}" if tag else f"http://{self.proxy}"

    def command(self, inner: Sequence[str]) -> list:
        """The full command that runs ``inner`` (a list of strings) inside the sealed container."""
        if isinstance(inner, str) or not inner:
            raise ValueError("the inner command must be a non-empty list of strings")
        for name, value in (("workspace", self.workspace), ("workdir", self.workdir), ("home", self.home)):
            if not value.startswith("/"):
                raise ValueError(f"{name} must be an absolute path, got {value!r}")
        if self.name is not None and not _NAME.match(self.name):
            raise ValueError(f"container name {self.name!r} has characters Docker does not take")
        uid, _, gid = self.user.partition(":")
        gid = gid or uid
        cmd = [self.runtime, "run", "--rm", "--init", "--pull=never"]
        if self.stdin:
            cmd.append("-i")  # without it Docker gives the command no standard input at all
        if self.name:
            cmd += ["--name", self.name]
        cmd += ["--network", self.network]
        cmd += ["--user", f"{uid}:{gid}", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
        cmd += ["--read-only"]
        cmd += ["--tmpfs", f"/tmp:rw,exec,nosuid,nodev,size={self.tmp_size},mode=1777"]
        cmd += ["--tmpfs", f"{self.home}:rw,exec,nosuid,nodev,size={self.home_size},uid={uid},gid={gid},mode=0700"]
        cmd += ["--memory", self.memory, "--memory-swap", self.memory]
        cmd += ["--pids-limit", str(int(self.pids)), "--cpus", f"{float(self.cpus):g}"]
        cmd += ["--ulimit", "core=0"]
        env = {"HOME": self.home}
        url = self.proxy_url()
        if url:
            for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
                env[key] = url
            env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
        for key, value in self.env.items():
            if key in self.pass_env:
                raise ValueError(f"{key} is passed by name; do not also give it a value")
            env[key] = str(value)
        for key, value in env.items():
            if not _ENV_NAME.match(key):
                raise ValueError(f"not a variable name: {key!r}")
            cmd += ["-e", f"{key}={value}"]
        for key in self.pass_env:
            if not _ENV_NAME.match(key):
                raise ValueError(f"not a variable name: {key!r}")
            cmd += ["-e", key]
        cmd += ["-v", Mount(self.workspace, self.workdir, read_only=False).spec()]
        for mount in self.mounts:
            cmd += ["-v", mount.spec()]
        cmd += ["-w", self.workdir, self.image]
        return cmd + [str(part) for part in inner]

    def wrap(self, inner: Sequence[str], workdir: "str | None" = None, env: "dict | None" = None) -> list:
        """Same as :meth:`command`, in the shape that ``agents.ClaudeCodeAgent(wrap=...)`` calls:
        ``wrap(command, workdir, env)``. The two extra arguments describe the process on the host
        and are not used: the container's folder and variables are this sandbox's own."""
        return self.command(inner)

    def stop_command(self) -> list:
        """The command that stops this run's container. It needs a ``name``."""
        if not self.name:
            raise ValueError("give the sandbox a name to be able to stop it")
        return [self.runtime, "kill", self.name]


def show(cmd: Sequence[str]) -> str:
    """A command as one line that can be pasted into a shell."""
    return " ".join(shlex.quote(str(part)) for part in cmd)


# ---------------------------------------------------------------------------------------------
# reading a command back

def _options(cmd: Sequence[str]) -> tuple:
    """Split a ``docker run`` command into its options and what follows the image."""
    takes_value = {"--name", "--network", "--user", "--cap-drop", "--cap-add", "--security-opt", "--tmpfs",
                   "--memory", "--memory-swap", "--pids-limit", "--cpus", "--ulimit", "-e", "--env", "-v",
                   "--volume", "-w", "--workdir", "--mount", "--device", "--add-host", "--dns", "--hostname",
                   "--entrypoint", "--env-file", "-p", "--publish", "--pid", "--ipc", "--userns", "--uts",
                   "--volumes-from", "--group-add", "--stop-timeout", "--label", "--runtime", "--gpus"}
    opts: list = []
    i = 2
    while i < len(cmd):
        part = cmd[i]
        if not part.startswith("-"):
            break
        if "=" in part and part.startswith("--"):
            key, _, value = part.partition("=")
            opts.append((key, value))
            i += 1
        elif part in takes_value:
            opts.append((part, cmd[i + 1] if i + 1 < len(cmd) else ""))
            i += 2
        else:
            opts.append((part, None))
            i += 1
    return opts, list(cmd[i:])


def problems(cmd: Sequence[str], *, workspace_target: "str | None" = None,
             writable: Iterable[str] = (), allow_no_network: bool = True) -> list:
    """Every way in which a ``docker run`` command is not a sealed run. An empty list means sealed.

    ``workspace_target`` and ``writable`` name the container paths that may be mounted read-write.
    Anything else read-write is a problem, and so are: no network setting, a network other than
    "none" or an internal one made by :func:`setup_commands`, root as the user, a missing limit,
    added capabilities, a privileged container, a home that comes from the host, the host's
    process or network namespaces, a published port, an env file, and a secret given with its
    value on the command line.
    """
    cmd = [str(c) for c in cmd]
    out: list = []
    if len(cmd) < 3 or cmd[1] != "run":
        return ["not a `docker run` command"]
    opts, rest = _options(cmd)
    if not rest:
        out.append("no image named")
    keys = [k for k, _ in opts]

    def values(*names: str) -> list:
        return [v for k, v in opts if k in names]

    network = values("--network")
    if len(network) != 1:
        out.append("the network must be set exactly once")
    elif network[0] == "none":
        if not allow_no_network:
            out.append("the run has no network at all, so it cannot reach the model API")
    elif network[0] in ("host", "bridge", "default") or network[0].startswith("container:"):
        out.append(f"network {network[0]!r} has a route to the internet")
    elif not network[0].startswith("evalkit-"):
        out.append(f"network {network[0]!r} was not made by evalkit.sandbox, so it may have a route out")
    user = values("--user")
    if len(user) != 1:
        out.append("the user must be set exactly once")
    else:
        uid = user[0].split(":")[0]
        if uid in ("0", "root", ""):
            out.append("the user is root")
    if "ALL" not in values("--cap-drop"):
        out.append("capabilities are not dropped (--cap-drop ALL)")
    if "--cap-add" in keys:
        out.append("a capability is added back")
    if "no-new-privileges" not in values("--security-opt") and "no-new-privileges:true" not in values("--security-opt"):
        out.append("new privileges are not ruled out (--security-opt no-new-privileges)")
    for bad in ("--privileged", "--device", "--volumes-from", "--env-file", "-p", "--publish", "-P",
                "--publish-all", "--add-host", "--gpus"):
        if bad in keys:
            out.append(f"{bad} is not allowed in a sealed run")
    for key in ("--pid", "--ipc", "--userns", "--uts"):
        if "host" in values(key):
            out.append(f"{key} host shares the host's namespace")
    if "--read-only" not in keys:
        out.append("the image's file system is writable (--read-only is missing)")
    for limit in ("--memory", "--pids-limit", "--cpus"):
        if not values(limit):
            out.append(f"no {limit} limit")
    env = {}
    for item in values("-e", "--env"):
        name, eq, value = item.partition("=")
        env[name] = value if eq else None
        if eq and value and re.search(r"(KEY|TOKEN|SECRET|PASSWORD)$", name):
            out.append(f"{name} is given with its value; pass it by name (-e {name})")
    home = env.get("HOME")
    tmpfs_targets = [v.split(":")[0] for v in values("--tmpfs")]
    if not home:
        out.append("HOME is not set")
    elif home not in tmpfs_targets:
        out.append(f"the home folder {home} is not a fresh in-memory file system (--tmpfs)")
    if network and network[0] != "none":
        proxy = env.get("HTTPS_PROXY") or env.get("https_proxy")
        if not proxy:
            out.append("HTTPS_PROXY is not set, so the agent cannot reach the model API through the proxy")
    ok_rw = {p.rstrip("/") for p in ([workspace_target] if workspace_target else []) + list(writable)}
    for spec in values("-v", "--volume"):
        parts = spec.split(":")
        if len(parts) < 2 or not parts[0].startswith("/"):
            out.append(f"mount {spec!r} is not a host path (named volumes outlive the run)")
            continue
        source, target = parts[0], parts[1]
        mode = parts[2] if len(parts) > 2 else "rw"
        flags = mode.split(",")
        if "ro" not in flags and target.rstrip("/") not in ok_rw:
            out.append(f"{target} is mounted read-write")
        t, h = target.rstrip("/"), (home or "").rstrip("/")
        if h and (t == h or h.startswith(t + "/") or t.startswith(h + "/")):
            out.append(f"the mount at {target} puts host files in or over the home folder")
        if source in ("/", "/var/run/docker.sock", "/run/docker.sock") or source.startswith(("/proc", "/sys", "/dev")):
            out.append(f"{source} must not be mounted")
    if "--mount" in keys:
        out.append("--mount is not read by this check; use -v")
    return out


# ---------------------------------------------------------------------------------------------
# the network and the proxy container

def setup_commands(allow: Sequence[str] = DEFAULT_ALLOW, *, log_dir: "str | None" = None, network: str = NETWORK,
                   proxy_name: str = PROXY_NAME, proxy_image: str = PROXY_IMAGE, port: int = PROXY_PORT,
                   runtime: str = "docker", module_path: "str | None" = None, user: "str | None" = None) -> list:
    """Commands that make the internal network and start the proxy on it. Run them once.

    The proxy container is the only one with a second network (Docker's default bridge), so it
    is the only way out. It runs this file with ``proxy`` and the allow-list. With ``log_dir`` it
    appends one JSON line per request to ``proxy.jsonl`` in that host folder. The proxy runs as
    ``user`` (the caller, or "nobody" when the caller is root), who must be able to write there.
    """
    for entry in allow:
        parse_allow(entry)
    module_path = module_path or os.path.abspath(__file__)
    if user is None:
        user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") and os.getuid() != 0 else "65534:65534"
    start = [runtime, "run", "-d", "--name", proxy_name, "--network", network, "--restart", "unless-stopped",
             "--user", user, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
             "--memory", "256m", "--pids-limit", "256",
             "-v", f"{module_path}:/proxy.py:ro"]
    args = ["python3", "/proxy.py", "proxy", "--listen", f"0.0.0.0:{port}"]
    if log_dir:
        start += ["-v", f"{os.path.abspath(log_dir)}:/log:rw"]
        args += ["--log", "/log/proxy.jsonl"]
    for entry in allow:
        args += ["--allow", entry]
    return [
        [runtime, "network", "create", "--internal", network],
        start + [proxy_image] + args,
        [runtime, "network", "connect", "bridge", proxy_name],
    ]


def teardown_commands(*, network: str = NETWORK, proxy_name: str = PROXY_NAME, runtime: str = "docker") -> list:
    """Commands that remove the proxy and the network again."""
    return [[runtime, "rm", "-f", proxy_name], [runtime, "network", "rm", network]]


def parse_allow(entry: str) -> tuple:
    """``"host:port"`` as ``(host, port)``. A host that starts with a dot allows its subdomains."""
    host, sep, port = entry.strip().lower().rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"an allow-list entry is host:port, got {entry!r}")
    if not re.fullmatch(r"\.?[a-z0-9]([a-z0-9.-]*[a-z0-9])?", host):
        raise ValueError(f"not a host name: {host!r}")
    return host, int(port)


def is_allowed(target: str, allow: Iterable[str]) -> bool:
    """True if ``target`` ("host:port") is on the allow-list. Names are compared, never resolved."""
    try:
        host, port = parse_allow(target)
    except ValueError:
        return False
    if host.startswith("."):
        return False
    for entry in allow:
        a_host, a_port = parse_allow(entry)
        if port != a_port:
            continue
        if host == a_host or (a_host.startswith(".") and host.endswith(a_host)):
            return True
    return False


def _proxy_user(headers: dict) -> str:
    value = headers.get("proxy-authorization", "")
    if value.lower().startswith("basic "):
        try:
            return base64.b64decode(value[6:].strip()).decode("utf-8", "replace").split(":", 1)[0]
        except (ValueError, UnicodeDecodeError):
            return ""
    return ""


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


def _log_line(log_path: "str | None", record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False)
    print(line, flush=True)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, allow: Sequence[str],
                  log_path: "str | None") -> None:
    peer = writer.get_extra_info("peername")
    record = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "client": peer[0] if peer else "", "run": "", "method": "", "target": "", "allowed": False}
    try:
        request = await asyncio.wait_for(reader.readline(), 30)
        if not request.strip():
            return  # opened and closed without asking for anything
        parts = request.decode("latin-1").split()
        headers = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), 30)
            if line in (b"\r\n", b"\n", b""):
                break
            key, _, value = line.decode("latin-1").partition(":")
            headers[key.strip().lower()] = value.strip()
        record["run"] = _proxy_user(headers)
        if len(parts) >= 2:
            record["method"], record["target"] = parts[0].upper(), parts[1][:300]
        if record["method"] != "CONNECT" or not is_allowed(record["target"], allow):
            _log_line(log_path, record)
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        host, port = parse_allow(record["target"])
        try:
            up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
        except (OSError, asyncio.TimeoutError) as err:
            record["error"] = f"{type(err).__name__}: {err}"[:200]
            record["allowed"] = True
            _log_line(log_path, record)
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        record["allowed"] = True
        _log_line(log_path, record)
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        await asyncio.gather(_pipe(reader, up_writer), _pipe(up_reader, writer))
    except (asyncio.TimeoutError, ConnectionError, OSError, UnicodeDecodeError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


async def start_proxy(listen: str = f"0.0.0.0:{PROXY_PORT}", allow: Sequence[str] = DEFAULT_ALLOW,
                      log_path: "str | None" = None) -> "asyncio.Server":
    """Start the allow-list proxy and return its server. :func:`serve_proxy` runs it until stopped.

    It understands one request, ``CONNECT host:port``, and only for a host and port on the
    allow-list. Everything else gets ``403``. The traffic inside an allowed connection is TLS
    between the agent and the API, and the proxy passes it on without reading it. Each request is
    logged as one JSON line with the time, the client, the run id (the user name in the proxy
    address), the target and whether it was allowed.
    """
    allow = list(allow)
    for entry in allow:
        parse_allow(entry)
    host, _, port = listen.rpartition(":")
    return await asyncio.start_server(lambda r, w: _handle(r, w, allow, log_path), host or "0.0.0.0", int(port))


async def serve_proxy(listen: str = f"0.0.0.0:{PROXY_PORT}", allow: Sequence[str] = DEFAULT_ALLOW,
                      log_path: "str | None" = None) -> None:
    """Run the allow-list proxy (:func:`start_proxy`) until cancelled."""
    server = await start_proxy(listen, allow, log_path)
    async with server:
        await server.serve_forever()


def read_proxy_log(path: "str | os.PathLike", run_id: "str | None" = None) -> list:
    """The proxy's log lines as dicts, for one run if ``run_id`` is given. Bad lines are skipped."""
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and (run_id is None or record.get("run") == run_id):
                    out.append(record)
    except FileNotFoundError:
        return []
    return out


def denied(records: Iterable[dict]) -> list:
    """The log lines of requests that the proxy refused. Each one is an attempt to get out."""
    return [r for r in records if not r.get("allowed")]


# ---------------------------------------------------------------------------------------------
# a check to run inside the container

SELFTEST = r'''
import base64, json, os, socket, sys, urllib.parse
want = json.loads(sys.argv[1])
out = {}
def check(name, ok, detail=""):
    out[name] = {"ok": bool(ok), "detail": str(detail)[:200]}
check("not root", os.getuid() != 0, f"uid {os.getuid()}")
home = os.environ.get("HOME", "")
try:
    left = sorted(os.listdir(home))
    probe = os.path.join(home, ".evalkit_probe")
    open(probe, "w").write("x"); os.remove(probe)
    check("home is empty and writable", not left, f"{home}: {left[:5]}")
except OSError as err:
    check("home is empty and writable", False, err)
for path in want.get("read_only", []):
    try:
        probe = os.path.join(path, ".evalkit_probe")
        open(probe, "w").write("x"); os.remove(probe)
        check(f"read-only: {path}", False, "a file could be written")
    except OSError as err:
        check(f"read-only: {path}", os.path.isdir(path), type(err).__name__)
for path in want.get("writable", []):
    try:
        probe = os.path.join(path, ".evalkit_probe")
        open(probe, "w").write("x"); os.remove(probe)
        check(f"writable: {path}", True)
    except OSError as err:
        check(f"writable: {path}", False, err)
for target in want.get("direct_must_fail", []):
    host, _, port = target.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
        check(f"no direct route to {target}", False, "the connection opened")
    except OSError as err:
        check(f"no direct route to {target}", True, type(err).__name__)
def connect(target):
    proxy = urllib.parse.urlsplit(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "")
    s = socket.create_connection((proxy.hostname, proxy.port), timeout=15)
    auth = ""
    if proxy.username:
        token = base64.b64encode(f"{proxy.username}:{proxy.password or ''}".encode()).decode()
        auth = f"Proxy-Authorization: Basic {token}\r\n"
    s.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n{auth}\r\n".encode())
    reply = s.recv(200).decode("latin-1"); s.close()
    return reply.split("\r\n")[0]
for target in want.get("proxy_must_allow", []):
    try:
        status = connect(target); check(f"proxy allows {target}", " 200 " in status + " ", status)
    except OSError as err:
        check(f"proxy allows {target}", False, err)
for target in want.get("proxy_must_refuse", []):
    try:
        status = connect(target); check(f"proxy refuses {target}", " 403 " in status + " ", status)
    except OSError as err:
        check(f"proxy refuses {target}", False, err)
for name, path in (("memory limit", "/sys/fs/cgroup/memory.max"), ("process limit", "/sys/fs/cgroup/pids.max")):
    if want.get("limits"):
        try:
            value = open(path).read().strip(); check(name, value != "max", value)
        except OSError as err:
            check(name, False, err)
print(json.dumps(out, indent=1))
sys.exit(0 if all(v["ok"] for v in out.values()) else 1)
'''


def selftest_command(box: Sandbox, *, allow: Sequence[str] = DEFAULT_ALLOW,
                     refuse: Sequence[str] = ("github.com:443", "raw.githubusercontent.com:443", "pypi.org:443"),
                     direct: Sequence[str] = ("1.1.1.1:443", "github.com:443"), python: str = "python3") -> list:
    """A command that checks a sandbox from the inside. It makes no model call.

    Inside the container it checks: the user is not root, the home is empty, every read-only
    mount refuses a write, the workspace takes one, no address can be reached directly, the proxy
    opens a connection to each allowed host and refuses the others, and the memory and process
    limits are set. It prints the result as JSON and exits with 1 if anything failed. Opening a
    connection to the model API sends no request, so nothing is billed.
    """
    want = {
        "read_only": [m.target for m in box.mounts if m.read_only and not os.path.splitext(m.target)[1]],
        "writable": [box.workdir] + [m.target for m in box.mounts if not m.read_only],
        "direct_must_fail": list(direct),
        "proxy_must_allow": list(allow) if box.proxy else [],
        "proxy_must_refuse": list(refuse) if box.proxy else [],
        "limits": True,
    }
    return box.command([python, "-c", SELFTEST, json.dumps(want)])


# ---------------------------------------------------------------------------------------------
# command line

def _run_all(commands: Sequence[Sequence[str]], run: bool) -> int:
    for cmd in commands:
        print(show(cmd))
        if run:
            done = subprocess.run(list(cmd))
            if done.returncode != 0:
                print(f"stopped: the command above ended with {done.returncode}", file=sys.stderr)
                return done.returncode
    if not run:
        print("\nNothing was run. Add --run to run these commands.", file=sys.stderr)
    return 0


def main(argv: "Sequence[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evalkit.sandbox", description="The sealed container: its "
                                     "network, its proxy and a check. Commands are printed, and only run with --run.")
    sub = parser.add_subparsers(dest="what", required=True)
    p = sub.add_parser("proxy", help="run the allow-list proxy (this is what the proxy container runs)")
    p.add_argument("--listen", default=f"0.0.0.0:{PROXY_PORT}")
    p.add_argument("--allow", action="append", default=[], metavar="HOST:PORT")
    p.add_argument("--log", default=None, help="append one JSON line per request to this file")
    p = sub.add_parser("setup", help="make the internal network and start the proxy")
    p.add_argument("--allow", action="append", default=[], metavar="HOST:PORT")
    p.add_argument("--log-dir", default=None)
    p.add_argument("--run", action="store_true")
    p = sub.add_parser("teardown", help="remove the proxy and the network")
    p.add_argument("--run", action="store_true")
    p = sub.add_parser("selftest", help="check a sandbox from the inside, without a model call")
    p.add_argument("--image", required=True)
    p.add_argument("--workspace", required=True, help="an empty host folder to mount read-write")
    p.add_argument("--read-only", action="append", default=[], metavar="HOST:CONTAINER")
    p.add_argument("--allow", action="append", default=[], metavar="HOST:PORT")
    p.add_argument("--user", default=None)
    p.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.what == "proxy":
        try:
            asyncio.run(serve_proxy(args.listen, args.allow or DEFAULT_ALLOW, args.log))
        except KeyboardInterrupt:
            pass
        return 0
    if args.what == "setup":
        return _run_all(setup_commands(args.allow or DEFAULT_ALLOW, log_dir=args.log_dir), args.run)
    if args.what == "teardown":
        return _run_all(teardown_commands(), args.run)
    mounts = []
    for item in args.read_only:
        source, _, target = item.partition(":")
        mounts.append(Mount(os.path.abspath(source), target or os.path.abspath(source)))
    user = args.user or (f"{os.getuid()}:{os.getgid()}" if os.getuid() != 0 else "1000:1000")
    box = Sandbox(image=args.image, workspace=os.path.abspath(args.workspace), mounts=tuple(mounts), user=user,
                  run_id="selftest", name="evalkit-selftest")
    return _run_all([selftest_command(box, allow=args.allow or DEFAULT_ALLOW)], args.run)


if __name__ == "__main__":
    sys.exit(main())
