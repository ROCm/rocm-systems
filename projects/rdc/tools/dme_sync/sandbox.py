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
import json
import os
import pwd
import resource
import selectors
import shutil
import signal
import stat
import subprocess
import sys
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


def _procs_of(uid: int) -> list[tuple[int, str, int]]:
    """(pid, state, threads) of every process of uid."""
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
        threads = next(
            (int(ln.split()[1]) for ln in status.splitlines() if ln.startswith("Threads:")), 1
        )
        if str(uid) in uids:
            found.append((int(entry), state, threads))
    return found


def _alive(procs: list[tuple[int, str, int]]) -> list[int]:
    # A thread group whose leader exited shows state Z while its other threads run.
    return [pid for pid, state, threads in procs if state != "Z" or threads > 1]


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


TMP_ROOTS = ("/tmp", "/var/tmp", "/dev/shm")
# The actions the agent job runs (a test checks the workflow against it); the self-test walks
# their directories in the actions cache.
ACTIONS = ("checkout", "setup-node", "upload-artifact")


def remove_owned(uid: int, roots: tuple[str, ...] = TMP_ROOTS) -> None:
    """Deletes what uid left in the shared temporary directories, so no step sees the files of
    the one before (the caller made sure no process of uid is left)."""

    def owned(root: str) -> list[os.DirEntry]:
        try:
            entries = list(os.scandir(root))
        except FileNotFoundError:
            return []
        out = []
        for e in entries:
            try:
                if e.stat(follow_symlinks=False).st_uid == uid:
                    out.append(e)
            except FileNotFoundError:
                continue  # gone already; any other error propagates (fails closed)
        return out

    for root in roots:
        for e in owned(root):
            try:
                if e.is_dir(follow_symlinks=False):
                    shutil.rmtree(e.path)
                else:
                    os.unlink(e.path)
            except Exception:  # noqa: BLE001 - checked below
                pass
        left = owned(root)
        if left:
            raise c.SandboxError(f"{len(left)} entries of uid {uid} survive the cleanup of {root}")


def loose_entries(roots: list[str], uids: set[int], limit: int = 3_000_000) -> list[str]:
    """Entries under roots that a confined user could change: owned by one of uids, or writable
    by everyone (a sticky directory excepted). Symlinks are not followed; a root that is not a
    directory is checked itself."""
    problems: list[str] = []

    def unreadable(e: OSError) -> None:
        if not isinstance(e, FileNotFoundError):
            problems.append(f"{e.filename}: cannot be checked ({e.strerror})")

    def entries(root: str):
        yield root
        if os.path.isdir(root):
            for dirpath, dirnames, filenames in os.walk(root, onerror=unreadable):
                for name in dirnames + filenames:
                    yield os.path.join(dirpath, name)

    for root in roots:
        for count, path in enumerate(entries(root), 1):
            if count > limit:
                return problems + [f"more than {limit} entries under {root}; not all checked"]
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if st.st_uid in uids:
                problems.append(f"{path} belongs to a confined user")
            elif stat.S_ISLNK(st.st_mode):
                continue
            elif st.st_mode & stat.S_IWOTH and not (
                stat.S_ISDIR(st.st_mode) and st.st_mode & stat.S_ISVTX
            ):
                problems.append(f"{path} is writable by everyone")
            if len(problems) >= 5:
                return problems
    return problems


def sticky_problems(roots: tuple[str, ...]) -> list[str]:
    """A shared directory everyone may write must be sticky, or users could delete each other's
    files (remove_owned relies on it)."""
    out = []
    for root in roots:
        try:
            st = os.lstat(root)
        except OSError:
            continue
        if st.st_mode & stat.S_IWOTH and not st.st_mode & stat.S_ISVTX:
            out.append(f"{root} is writable by everyone but not sticky")
    return out


def kill_user(uid: int, wait: float = 5.0) -> None:
    """Kills every process of uid and fails closed if any is left after wait seconds."""
    deadline = time.monotonic() + wait
    while True:
        for pid, _, _ in _procs_of(uid):  # zombies too: one may lead live threads
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        reap()
        if not _alive(_procs_of(uid)):
            remove_owned(uid)
            return
        if time.monotonic() > deadline:
            raise c.SandboxError(f"processes of uid {uid} survive SIGKILL")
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
    try:
        dfd = _open_nofollow_dir(root, parts[:-1])
        try:
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
        finally:
            os.close(dfd)
    except OSError as e:
        raise c.StepError(f"{rel}: cannot be read back ({e.strerror or type(e).__name__})") from e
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


def changed_from(base: Path, canonical: Path) -> list[str]:
    """The allowlisted files whose canonical copy differs from the base tree."""
    return [rel for rel in c.ALLOWED if (canonical / rel).read_bytes() != (base / rel).read_bytes()]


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
out['docker'] = 'denied'
for sock in ('/var/run/docker.sock', '/run/docker.sock', '/run/containerd/containerd.sock'):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(sock); out['docker'] = 'connected'
    except OSError:
        pass
    finally:
        s.close()
out['writable'] = []
for path in sys.argv[4:]:
    if os.path.isdir(path):
        ok = os.access(path, os.W_OK)
    else:
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_APPEND)); ok = True
        except OSError:
            ok = False
    if ok:
        out['writable'].append(path)
print(json.dumps(out))
"""


# The runner's command files for the current step (later root steps act on what they hold).
COMMAND_FILES = (
    "GITHUB_ENV",
    "GITHUB_OUTPUT",
    "GITHUB_PATH",
    "GITHUB_STATE",
    "GITHUB_STEP_SUMMARY",
)


def swap_parents(paths: list[str], uids: set[int]) -> set[str]:
    """The parents of paths whose writer could swap the child: every parent, except a sticky
    one where neither the parent nor the child belongs to a uid (the run directory in /tmp)."""
    found: set[str] = set()
    for path in paths:
        chain = [Path(path), *Path(path).parents]
        for child, parent in zip(chain, chain[1:]):
            try:
                pst, cst = os.lstat(parent), os.lstat(child)
            except OSError:
                found.add(str(parent))
                continue
            if not (pst.st_mode & stat.S_ISVTX and uids.isdisjoint({pst.st_uid, cst.st_uid})):
                found.add(str(parent))
    return found


def owned_by(paths: list[str], uids: set[int]) -> list[str]:
    """Paths (links not followed) that belong to one of uids: the owner can chmod and write."""
    found = []
    for path in paths:
        try:
            if os.lstat(path).st_uid in uids:
                found.append(f"{path} belongs to a confined user")
        except OSError:
            continue
    return found


def self_test(proxy_pid: int, token_file: Path, state_dir: Path, run_dir: Path) -> list[str]:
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
    # What later root steps trust: the runner's command files and the job's work dirs.
    commands = [os.environ[k] for k in COMMAND_FILES if os.environ.get(k)]
    trusted = commands + [
        os.environ[k] for k in ("RUNNER_TEMP", "GITHUB_WORKSPACE") if os.environ.get(k)
    ]
    trusted += [str(run_dir), str(run_dir / "base"), str(run_dir / "tools"), str(run_dir / "dme")]
    # Where later root steps read code or commands from: this step's command files (their
    # directory keeps every earlier step's files, so it gets the write probe as their parent),
    # the actions, the tool cache and the externals, and git's config in the job's home.
    roots = list(commands)
    # The home keeps other jobs' caches (ccache, pip, uv), which no later step of this job
    # reads; the checkout post steps' git reads its config there. The home itself gets the
    # write probe and the owner check.
    home = "/github/home"
    if os.path.isdir(home):
        trusted.append(home)
        if os.path.isdir(f"{home}/.config"):
            trusted.append(f"{home}/.config")  # where git's config could be created
        roots += [
            p
            for p in (f"{home}/.gitconfig", f"{home}/.git-credentials", f"{home}/.config/git")
            if os.path.lexists(p)
        ]
    # Not the workspace: it holds what other jobs left, and this job's checkouts are deleted once
    # copied into the run directory (the probe still checks that its top is not writable).
    # Of the actions cache (every action any job on this runner used), only the ones this job
    # runs; its top directory gets the write probe.
    actions = "/__w/_actions"
    roots += [
        p
        for p in (
            *(f"{actions}/actions/{a}" for a in ACTIONS),
            "/__e",
            "/github/workflow",
            os.environ.get("GITHUB_ACTION_PATH", ""),
        )
        if p and os.path.isdir(p)
    ]
    # The tool cache outlives the job and holds every tool the runner ever cached: walk only the
    # Node.js this job uses, and probe the cache's top directory.
    cache = [p for p in ("/__t", os.environ.get("RUNNER_TOOL_CACHE", "")) if p and os.path.isdir(p)]
    node = shutil.which("node")
    if node:
        install = os.path.dirname(os.path.dirname(os.path.realpath(node)))
        if any(install.startswith(p.rstrip("/") + "/") for p in cache):
            roots.append(install)
        else:
            problems.append(f"node is not from the tool cache: {install}")
    roots = sorted(set(roots))
    # What later root steps run programs and modules from: PATH and Python's path.
    run_from = [
        p for p in os.environ.get("PATH", "").split(":") + sys.path if p and os.path.isdir(p)
    ]
    trusted += roots + sorted(set(cache)) + sorted(set(run_from))
    if os.path.isdir(actions):
        trusted.append(actions)
    # The job's layout: a missing one means the walk below checks nothing.
    for need in (f"{actions}/actions/checkout", "/__e"):
        if not os.path.isdir(need):
            problems.append(f"{need} is missing: the runner's layout changed")
    uids = set(USERS.values())
    trusted += sorted(swap_parents(trusted, uids) - set(trusted))
    problems += owned_by(trusted, uids)
    problems += loose_entries(roots, uids)
    problems += sticky_problems(TMP_ROOTS)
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
                *trusted,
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
        writable = res.get("writable")
        if not isinstance(writable, list):
            writable = ["(no list from the probe)"]
        for path in writable:
            problems.append(f"{name} can write {Path(str(path)).name}")
        if res.get("own_environ") != "readable":
            problems.append(f"{name} cannot read its own environ (positive control failed)")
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
    modes.update({run_dir / d: 0o755 for d in ("base", "tools", "dme") if (run_dir / d).exists()})
    for path, mode in modes.items():
        st = os.lstat(path)
        if stat.S_IMODE(st.st_mode) != mode or st.st_uid != 0:
            problems.append(
                f"{path.name}: mode {oct(stat.S_IMODE(st.st_mode))}, expected {oct(mode)} root"
            )
    return problems
