# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configuration ownership and native launcher options shared by the public APIs."""

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from . import config as presets

INVOCATION_DIR_ENV = "ROCJITSU_INVOCATION_DIR"
DAEMON_PID_ENV = "ROCJITSU_DAEMON_PID"
KILL_DRAIN_TIMEOUT = 5


def launcher():
    if sys.platform != "linux":
        raise RuntimeError("The Rocjitsu execution API requires Linux")
    # TheRock records the private native package name, including any suffix.
    try:
        from ._dist_info import THIS_PACKAGE_ENTRY
    except ModuleNotFoundError as error:
        if error.name != "rocjitsu._dist_info":
            raise
    else:
        native = THIS_PACKAGE_ENTRY.get_py_package()
        if native is not None:
            bundled = Path(native.origin).parent / "bin/rocjitsu"
            if bundled.is_file() and os.access(bundled, os.X_OK):
                return str(bundled.absolute())
        raise FileNotFoundError(
            "The installed Rocjitsu wheel is missing its native launcher"
        )
    installed = Path(sys.prefix) / "bin/rocjitsu"
    if installed.is_file() and os.access(installed, os.X_OK):
        return str(installed.absolute())
    path = shutil.which("rocjitsu")
    if path is None:
        raise FileNotFoundError(
            "Cannot find Rocjitsu; install its native runtime into this Python "
            "environment or put it on PATH"
        )
    return str(Path(path).absolute())


def positive_timeout(value, name, *, optional=False):
    if optional and value is None:
        return
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def budget_option(value):
    if value is None:
        return []
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError("cpu_thread_budget must be an integer from 0 to 4294967295")
    return ["--cpu-thread-budget", str(value)]


def launch_options(mode, cpu_thread_budget):
    if mode not in ("local", "daemon", "attach"):
        raise ValueError("mode must be 'local', 'daemon', or 'attach'")
    budget = budget_option(cpu_thread_budget)
    if mode == "attach" and budget:
        raise ValueError("cpu_thread_budget cannot be combined with mode='attach'")
    if mode == "local":
        return budget
    if mode == "attach":
        return ["--attach", "default"]
    return ["--daemon"] + budget


class Config:
    def __init__(self, config):
        self._owner = os.getpid()
        self.directory = None
        config = presets._resolve(config)
        if isinstance(config, Mapping):
            text = json.dumps(dict(config), allow_nan=False)
            self.directory = tempfile.mkdtemp(prefix="rocjitsu-python-")
            self.path = str(Path(self.directory) / "config.json")
            try:
                Path(self.path).write_text(text, encoding="utf-8")
            except BaseException:
                self.close()
                raise
        else:
            # Keep path configs in place: native DBT resolves sibling configs
            # relative to this path. The caller owns the source file's lifetime.
            self.path = str(Path(config).resolve(strict=True))
            if not Path(self.path).is_file():
                raise ValueError("config must name a file")

    def close(self):
        if self.directory is not None and self._owner == os.getpid():
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None


def environment(env=None):
    result = os.environ.copy()
    # A separately selected interpreter must keep its own import environment.
    # Explicit overrides remain available for intentional shared module paths.
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        result.pop(name, None)
    for name, value in (env or {}).items():
        if value is None:
            result.pop(name, None)
        else:
            result[name] = value
    # Each invocation gets its own handoff. Never reuse a parent's VM/daemon.
    result.pop(INVOCATION_DIR_ENV, None)
    result.pop(DAEMON_PID_ENV, None)
    # The chosen interpreter must have this package installed. Adding the
    # caller's package parent here would inject its entire site-packages into
    # a different ROCm environment, replacing that worker's framework stack.
    return result


def _session_of(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            # The fields after the command name are state, ppid, pgrp, session.
            return int(stat.read().rpartition(")")[2].split()[3])
    except (OSError, ValueError, IndexError):
        return None


def open_session_pidfd(pid, session_id):
    """Returns a pidfd for `pid` if that process is in the session, else None.

    A numeric pid may be reused after it is read. The pidfd names a process whose pid cannot be
    recycled while it lives, so the session read after opening it is that process's own once
    fdinfo still reports the pid afterwards.
    """
    if _session_of(pid) != session_id:
        return None
    try:
        pidfd = os.pidfd_open(pid)
    except OSError:
        return None
    try:
        with open(f"/proc/self/fdinfo/{pidfd}") as info:
            if _session_of(pid) == session_id and f"Pid:\t{pid}\n" in info.read():
                return pidfd
    except OSError:
        pass
    os.close(pidfd)
    return None


def kill_session(session_id):
    """SIGKILL everything still in a session.

    A daemon launched by the CLI leaves the launcher's process group but not its session.
    Processes are signalled through pidfds, never through a numeric pid.
    """
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        pidfd = open_session_pidfd(int(entry.name), session_id)
        if pidfd is None:
            continue
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGKILL)
        except OSError:
            pass
        finally:
            os.close(pidfd)


def stop_session(process):
    """Kill a launcher's process group and session, then reap it; every wait is bounded."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    kill_session(process.pid)
    try:
        process.communicate(timeout=KILL_DRAIN_TIMEOUT)
    except subprocess.TimeoutExpired:
        # Something outside the session still holds the output pipes. Abandon them.
        process.stdout.close()
        process.stderr.close()
        try:
            process.wait(timeout=KILL_DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass


def cli(args, *, config=None, env=None, cwd=None, timeout=30, check=True):
    """Run a short-lived native command and return subprocess.CompletedProcess[str].

    Arguments are separate tokens, never shell text. Output is captured;
    timeout follows subprocess.run semantics. Launch servers with subprocess and
    diagnostics()["executable"].
    Prefer Session for Python callable execution.
    """
    if isinstance(args, (str, bytes)):
        raise TypeError("args must be a sequence of argument tokens, not shell text")
    positive_timeout(timeout, "timeout", optional=True)
    executable = launcher()
    owned = Config(config) if config is not None else None
    try:
        command = [executable]
        if owned is not None:
            command += ["--config", owned.path]
        command += [os.fspath(arg) for arg in args]
        process = subprocess.Popen(
            command,
            env=environment(env),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException:
            stop_session(process)
            raise
        result = subprocess.CompletedProcess(
            command, process.returncode, stdout, stderr
        )
        if check:
            result.check_returncode()
        return result
    finally:
        if owned is not None:
            owned.close()


def diagnostics(config=None, *, cpu_thread_budget=None, env=None, timeout=30):
    """Query the native version, VFIO capability and optional thread allocation.

    No GPU runtime is initialized. CLI failures other than an unavailable VFIO
    capability raise CalledProcessError, including the native stdout/stderr.
    """
    budget = budget_option(cpu_thread_budget)
    if config is None and budget:
        raise ValueError("cpu_thread_budget requires config")
    path = launcher()
    options = dict(env=env, timeout=timeout)
    result = {
        "executable": path,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "native_version": cli(["--version"], **options).stdout.strip(),
    }
    vfio = cli(["--check-vfio-user"], check=False, **options)
    result["vfio_user"] = vfio.returncode == 0
    result["vfio_diagnostic"] = (vfio.stdout + vfio.stderr).strip()
    if config is not None:
        result["thread_budget_table"] = cli(
            ["--thread-budget-table", *budget], config=config, **options
        ).stdout
    return result
