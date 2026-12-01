# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Runs agent-influenced processes as an unprivileged user, and checks the confinement.

Only the agent job uses this, as root inside the job container: the agent (claude)
runs as rdcagent, every gate step as rdcgate. The launcher is this single-threaded
process; it is the child subreaper of everything it starts, so orphans come back to
it and are reaped after each step.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import pwd
import resource
import selectors
import shutil
import signal
import socket
import stat
import subprocess
import time
from pathlib import Path

from . import common as c

AGENT_UID = 61420
GATE_UID = 61421
USERS = {"rdcagent": AGENT_UID, "rdcgate": GATE_UID}
PR_SET_NO_NEW_PRIVS = 38
PR_SET_CHILD_SUBREAPER = 36
PR_SET_DUMPABLE = 4
DOCKER_DEFAULT_CAPS = 0x00000000A80425FB
_libc = ctypes.CDLL(None, use_errno=True)


def prctl(option: int, arg: int) -> None:
    if _libc.prctl(option, arg, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), f"prctl({option})")


def become_subreaper() -> None:
    prctl(PR_SET_CHILD_SUBREAPER, 1)


def ensure_users() -> None:
    for name, uid in USERS.items():
        try:
            pwd.getpwnam(name)
            continue
        except KeyError:
            pass
        subprocess.run(["groupadd", "-g", str(uid), name], check=True, capture_output=True)
        subprocess.run(
            [
                "useradd",
                "-u",
                str(uid),
                "-g",
                str(uid),
                "-M",
                "-N",
                "-s",
                "/usr/sbin/nologin",
                "-d",
                "/nonexistent",
                name,
            ],
            check=True,
            capture_output=True,
        )


def chown_tree(root: Path, uid: int) -> None:
    os.chown(root, uid, uid, follow_symlinks=False)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            os.chown(os.path.join(dirpath, name), uid, uid, follow_symlinks=False)


def _preexec(cpu_seconds: int, address_space: int | None):
    def fn() -> None:
        prctl(PR_SET_NO_NEW_PRIVS, 1)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
        if address_space:
            resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))

    return fn


def run_as(
    uid: int,
    argv: list[str],
    env: dict,
    cwd: Path,
    timeout: int,
    cap: int = 256 * 1024,
    address_space: int | None = None,
    stop=None,
) -> tuple[int, str, bool]:
    """Runs argv as uid with exactly env; returns (exit code, capped output, timed out).

    stop: optional callable polled every second; when it returns True the process is killed
    (used to end a round on a proxy cap hit)."""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        user=uid,
        group=uid,
        extra_groups=[],
        start_new_session=True,
        close_fds=True,
        preexec_fn=_preexec(timeout + 30, address_space),
    )
    out = bytearray()
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            if stop is not None and stop():
                timed_out = True
                break
            if not sel.select(timeout=min(left, 1.0)):
                if proc.poll() is not None:
                    break
                continue
            chunk = proc.stdout.read1(65536)
            if not chunk:
                break
            if len(out) < cap:
                out += chunk[: cap - len(out)]
    finally:
        sel.close()
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.stdout.close()
        rc = proc.wait()
        kill_user(uid)
    return rc, out.decode("utf-8", "replace"), timed_out


def _procs_of(uid: int) -> list[tuple[int, str]]:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status", encoding="utf-8") as f:
                status = f.read()
        except OSError:
            continue
        uids = next((ln.split()[1:] for ln in status.splitlines() if ln.startswith("Uid:")), [])
        state = next((ln.split()[1] for ln in status.splitlines() if ln.startswith("State:")), "?")
        if str(uid) in uids:
            found.append((int(entry), state))
    return found


def reap() -> None:
    """Reaps orphans that came back to this subreaper (none of them is a tracked child: every
    Popen was waited on before)."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def kill_user(uid: int, wait: float = 5.0) -> None:
    """Kills every process of uid and fails closed if any is left after wait seconds."""
    deadline = time.monotonic() + wait
    while True:
        alive = [pid for pid, state in _procs_of(uid) if state != "Z"]
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        reap()
        if not [pid for pid, state in _procs_of(uid) if state != "Z"]:
            return
        if time.monotonic() > deadline:
            raise c.StepError(f"processes of uid {uid} survive SIGKILL")
        time.sleep(0.1)


# ---------------------------------------------------------------------------
# Copies between the canonical tree and the agent's tree
# ---------------------------------------------------------------------------
def _open_nofollow_dir(root: Path, parts: list[str]) -> int:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts:
            nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nfd
        return fd
    except OSError:
        os.close(fd)
        raise


def read_back(root: Path, rel: str, limit: int = c.MAX_FILE_BYTES) -> bytes:
    """Reads root/rel without following any symlink on the way; a regular file with one link."""
    parts = rel.split("/")
    dfd = _open_nofollow_dir(root, parts[:-1])
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    finally:
        os.close(dfd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > limit:
            raise c.StepError(f"{rel}: not a regular single-link file within {limit} bytes")
        data = b""
        while len(data) <= limit:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            data += chunk
        if len(data) > limit:
            raise c.StepError(f"{rel}: too large")
        return data
    finally:
        os.close(fd)


def make_agent_tree(canonical: Path, tree: Path, uid: int) -> None:
    """Recreates the agent's working tree (same path every round) from the canonical tree."""
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(mode=0o700)
    for rel in ("projects/rdc", "projects/amdsmi/include", "projects/amdsmi/src"):
        if (canonical / rel).exists():
            shutil.copytree(
                canonical / rel,
                tree / rel,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", ".claude", "build", "__pycache__"),
            )
    for p in list(tree.rglob("*")):
        if p.is_symlink():  # the agent's path rules are lexical: a link could lead out
            p.unlink()
        elif p.name in (".env", "bunfig.toml"):
            raise c.StepError(f"refusing to run the agent with {p.name} in its tree")
    chown_tree(tree, uid)
    os.chmod(tree, 0o700)


def copy_back(tree: Path, canonical: Path) -> list[str]:
    """Copies the allowlisted files the agent may have edited into the canonical tree."""
    changed = []
    for rel in c.ALLOWED:
        data = read_back(tree, rel)
        dst = canonical / rel
        if dst.read_bytes() != data:
            dst.write_bytes(data)
            changed.append(rel)
    return changed


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
PROBE = r"""
import json, os, socket, sys
pid, token_file, state_dir = sys.argv[1], sys.argv[2], sys.argv[3]
out = {}
def tryread(name, path):
    try:
        with open(path, 'rb') as f:
            f.read(1)
        out[name] = 'readable'
    except OSError as e:
        out[name] = 'denied'
tryread('proxy_environ', f'/proc/{pid}/environ')
tryread('token', token_file)
try:
    os.listdir(state_dir); out['state_dir'] = 'readable'
except OSError:
    out['state_dir'] = 'denied'
tryread('own_environ', '/proc/self/environ')
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    s.connect('/var/run/docker.sock'); out['docker'] = 'connected'
except OSError:
    out['docker'] = 'denied'
print(json.dumps(out))
"""


def self_test(
    proxy_pid: int, token_file: Path, state_dir: Path, run_dir: Path, token: str
) -> list[str]:
    """Problems found (empty = the confinement holds)."""
    problems = []
    # Positive control: the pid is the proxy daemon and its environ exists (the daemon is not
    # dumpable, so not even root can read that file without CAP_SYS_PTRACE).
    try:
        argv = Path(f"/proc/{proxy_pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        argv = []
    if not any(a.endswith(b"dme_rdc_llm_proxy.py") for a in argv) or b"serve" not in argv:
        problems.append("the proxy pid is not the proxy daemon (positive control failed)")
    if not os.path.exists(f"/proc/{proxy_pid}/environ"):
        problems.append("the proxy has no environ file (positive control failed)")
    for name, uid in USERS.items():
        rc, out, _ = run_as(
            uid,
            [
                "/usr/bin/python3",
                "-I",
                "-c",
                PROBE,
                str(proxy_pid),
                str(token_file),
                str(state_dir),
            ],
            env={"PATH": "/usr/bin:/bin"},
            cwd=Path("/"),
            timeout=30,
        )
        try:
            res = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            problems.append(f"{name}: probe failed ({rc})")
            continue
        for key in ("proxy_environ", "token", "state_dir"):
            if res.get(key) != "denied":
                problems.append(f"{name} can read {key}")
        if res.get("docker") != "denied":
            problems.append(f"{name} can reach the docker socket")
        if res.get("own_environ") != "readable":
            problems.append(f"{name} cannot read its own environ (positive control failed)")
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    if token and token.encode() in f.read():
                        problems.append("a process command line holds the round token")
            except OSError:
                pass
    with open("/proc/self/status", encoding="utf-8") as f:
        status = f.read()
    if "\nSeccomp:\t2" not in status:
        problems.append("seccomp filtering is off")
    with open("/proc/1/status", encoding="utf-8") as f:
        init = f.read()
    for key in ("CapEff", "CapBnd"):
        value = next(
            (int(ln.split()[1], 16) for ln in init.splitlines() if ln.startswith(key + ":")), None
        )
        if value is None or value & ~DOCKER_DEFAULT_CAPS:
            problems.append(f"PID 1 {key} exceeds Docker's default set (privileged container?)")
    modes = {run_dir: 0o711, state_dir: 0o700}
    for path, mode in modes.items():
        st = os.lstat(path)
        if stat.S_IMODE(st.st_mode) != mode or st.st_uid != 0:
            problems.append(
                f"{path.name}: mode {oct(stat.S_IMODE(st.st_mode))}, expected {oct(mode)} root"
            )
    return problems


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError as e:
            return e.errno not in (errno.ECONNREFUSED,)
