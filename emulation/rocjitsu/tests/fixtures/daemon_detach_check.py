# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checks that `rocjitsu --daemon -- <app>` keeps the daemon independent of the application.

Run as `daemon_detach_check.py <scenario> <rocjitsu>`. The script launches itself under rocjitsu
as the application, so each scenario has a driver half (this process) and an app half (`app-*`).
The app reports the daemon over a pipe pair, because the daemon inherits the app's stdout and
stderr and keeps them open until it exits. The driver takes a pidfd for the daemon and
acknowledges the report before the app asserts anything, so a failing app cannot leave its daemon
unreachable.
"""

import contextlib
import ctypes
import os
from pathlib import Path
import platform
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time

SKIP_EXIT_CODE = 77
# The waits of one launch share this budget. CTest allows 150 s, so the teardown that follows
# (bounded by TEARDOWN_S) always runs.
LAUNCH_BUDGET_S = 90
TEARDOWN_S = 10
DAEMON_EXIT_TIMEOUT_S = 30
KEEPER_WARNING = "Memory keeper child-wait isolation"
PID1_WARNING = "PID 1 adopts the daemon"
REPORT_FD_ENV = "RJ_DETACH_REPORT_FD"
ACK_FD_ENV = "RJ_DETACH_ACK_FD"

PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
CLONE_NEWUSER = 0x10000000
CLONE_NEWPID = 0x20000000
# Syscall numbers by machine, for the seccomp fault injection below.
SYSCALLS = {
    "x86_64": {"pidfd_open": 434, "bind": 49},
    "aarch64": {"pidfd_open": 434, "bind": 200},
}

libc = ctypes.CDLL(None, use_errno=True)


class SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(SockFilter))]


def process_stat(pid):
    """Returns the fields after the command name (state, ppid, ...), or None once gone."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            # The command name may contain spaces and parentheses; the fields follow the last ')'.
            return stat.read().rpartition(")")[2].split()
    except FileNotFoundError:
        return None


def wait_for_exit(pidfd, timeout):
    """Blocks until the process behind a pidfd exits; a zombie counts as exited."""
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)
    return bool(poller.poll(timeout * 1000))


def app_report():
    """Reports the daemon to the driver and waits for its go-ahead."""
    daemon = int(os.environ["ROCJITSU_DAEMON_PID"])
    report = f"{daemon} {os.environ['ROCJITSU_INVOCATION_DIR']}\n"
    os.write(int(os.environ[REPORT_FD_ENV]), report.encode())
    if os.read(int(os.environ[ACK_FD_ENV]), 1) != b"1":
        sys.exit("driver did not acknowledge the report")
    return daemon


def app_noop(daemon):
    pass


def app_wait_children(daemon):
    subprocess.Popen(["true"])
    while True:
        try:
            os.wait()
        except ChildProcessError:
            break
    print("all children reaped")


def app_expect_subreaper(daemon):
    value = ctypes.c_int()
    if (
        libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(value), 0, 0, 0) != 0
        or not value.value
    ):
        sys.exit("the launcher did not restore the child subreaper role")


def app_expect_sigchld_ignored(daemon):
    # Only the intermediate resets SIGCHLD: the application keeps the disposition it was
    # launched with, and the daemon inherits the intermediate's reset.
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_IGN:
        sys.exit("the launcher changed the application's SIGCHLD disposition")
    with open(f"/proc/{daemon}/status") as status:
        ignored = int(
            next(line for line in status if line.startswith("SigIgn:")).split()[1], 16
        )
    if ignored & (1 << (signal.SIGCHLD - 1)):
        sys.exit("the daemon inherited an ignored SIGCHLD")


def app_group_sigint(daemon):
    pidfd = os.pidfd_open(daemon)
    delivered = threading.Event()
    signal.signal(signal.SIGINT, lambda *args: delivered.set())
    # kill_pgrp queues the signal for every group member before it returns, so a daemon in this
    # group has already been told to stop when the wait below begins.
    os.killpg(os.getpgid(0), signal.SIGINT)
    if not delivered.wait(DAEMON_EXIT_TIMEOUT_S):
        sys.exit("the application never received its own group signal")
    if wait_for_exit(pidfd, 1):
        sys.exit("a group SIGINT for the application stopped the daemon")


def app_signal_daemon(signal_number):
    def run(daemon):
        pidfd = os.pidfd_open(daemon)
        os.kill(daemon, signal_number)
        if not wait_for_exit(pidfd, DAEMON_EXIT_TIMEOUT_S):
            sys.exit(f"daemon ignored signal {signal_number}")

    return run


def deny_syscall(name, error):
    """Returns a preexec hook that makes a syscall fail with `error` in the child and its exec."""
    number = SYSCALLS.get(platform.machine(), {}).get(name)
    if number is None:
        print(f"no {name} syscall number for {platform.machine()}")
        sys.exit(SKIP_EXIT_CODE)
    # Same program as tests/syscall_error_filter.h.
    program = (SockFilter * 4)(
        SockFilter(0x20, 0, 0, 0),  # load the syscall number
        SockFilter(0x15, 0, 1, number),  # equal: fall through, otherwise skip
        SockFilter(0x06, 0, 0, 0x00050000 | error),  # SECCOMP_RET_ERRNO
        SockFilter(0x06, 0, 0, 0x7FFF0000),  # SECCOMP_RET_ALLOW
    )
    fprog = SockFprog(len(program), program)

    def install():
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 or libc.prctl(
            PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog)
        ):
            raise OSError(ctypes.get_errno(), "cannot install seccomp filter")

    return install


def become_subreaper():
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot become a child subreaper")


def ignore_sigchld():
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)


def together(*hooks):
    def run():
        for hook in hooks:
            hook()

    return run


class Launch:
    """What a driver learned from one `rocjitsu --daemon` launch of this script as the app."""

    def __init__(self):
        self.started = False
        self.own_group = False
        self.returncode = None
        self.stdout = ""
        self.stderr = ""
        self.daemon_exited = False
        self.socket = None


def teardown(process, daemon_pidfd, daemon_exited):
    """Kills what is left of the daemon and the app; each part is ESRCH-safe and bounded."""
    try:
        if daemon_pidfd is not None:
            with contextlib.suppress(ProcessLookupError):
                if not daemon_exited:
                    signal.pidfd_send_signal(daemon_pidfd, signal.SIGKILL)
            os.close(daemon_pidfd)
    finally:
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=TEARDOWN_S)


def launch(rocjitsu, app_mode, preexec_fn=None):
    """Runs the app, waits for it and its daemon independently, and cleans up both."""
    command = [rocjitsu, "--profile", "mi350x", "--daemon", "--"]
    command += [sys.executable, os.path.abspath(__file__), app_mode]
    report_read, report_write = os.pipe()
    ack_read, ack_write = os.pipe()
    env = dict(
        os.environ, **{REPORT_FD_ENV: str(report_write), ACK_FD_ENV: str(ack_read)}
    )
    deadline = time.monotonic() + LAUNCH_BUDGET_S

    def remaining(limit=LAUNCH_BUDGET_S):
        return max(0.0, min(limit, deadline - time.monotonic()))

    result = Launch()
    daemon_pidfd = None
    process = None
    with tempfile.TemporaryFile("w+") as stdout, tempfile.TemporaryFile("w+") as stderr:
        try:
            process = subprocess.Popen(
                command,
                env=env,
                stdout=stdout,
                stderr=stderr,
                pass_fds=(report_write, ack_read),
                start_new_session=True,
                preexec_fn=preexec_fn,
            )
            os.close(report_write)
            os.close(ack_read)
            report_write = ack_read = -1
            # The daemon holds the pipe until it exits, so read one report, not to end of file.
            if select.select([report_read], [], [], remaining())[0]:
                report = os.read(report_read, 4096).decode().split()
                if report:
                    result.started = True
                    daemon = int(report[0])
                    daemon_pidfd = os.pidfd_open(daemon)
                    result.socket = Path(report[1], "daemon.sock")
                    # The app is the launcher process and waits for the acknowledgement below.
                    result.own_group = os.getpgid(daemon) != os.getpgid(process.pid)
                    os.write(ack_write, b"1")
            result.returncode = process.wait(timeout=remaining())
            if daemon_pidfd is not None:
                result.daemon_exited = wait_for_exit(
                    daemon_pidfd, remaining(DAEMON_EXIT_TIMEOUT_S)
                )
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                teardown(process, daemon_pidfd, result.daemon_exited)
            finally:
                for fd in (report_read, report_write, ack_read, ack_write):
                    if fd >= 0:
                        os.close(fd)
        stdout.seek(0)
        stderr.seek(0)
        result.stdout = stdout.read()
        result.stderr = stderr.read()
    return result


class Scenario:
    """One launch of an app mode. `preexec` builds the hook that prepares the launcher."""

    def __init__(
        self,
        app,
        preexec=None,
        output=None,
        starts=True,
        keeper_warning_allowed=False,
    ):
        self.app = app
        self.preexec = preexec
        self.output = output
        self.starts = starts
        self.keeper_warning_allowed = keeper_warning_allowed


SCENARIOS = {
    "waits-for-all-children": Scenario(
        "app-wait-children", output="all children reaped"
    ),
    "plain-launch": Scenario("app-noop"),
    # The app's own memory keeper is its child, so a subreaper app cannot wait for all children.
    "subreaper-launcher": Scenario(
        "app-expect-subreaper", lambda: become_subreaper, keeper_warning_allowed=True
    ),
    "pidfd-fallback": Scenario(
        "app-wait-children",
        lambda: deny_syscall("pidfd_open", 38),  # ENOSYS
        output="all children reaped",
    ),
    "sigchld-ignored": Scenario("app-expect-sigchld-ignored", lambda: ignore_sigchld),
    "group-sigint": Scenario("app-group-sigint"),
    "daemon-sigterm": Scenario("app-daemon-sigterm"),
    "daemon-sigint": Scenario("app-daemon-sigint"),
    # The daemon cannot bind its socket, so it closes the readiness pipe without reporting.
    "startup-failure": Scenario(
        "app-noop", lambda: deny_syscall("bind", 13), starts=False  # EACCES
    ),
}


def run_scenario(rocjitsu, name):
    scenario = SCENARIOS[name]
    hook = scenario.preexec() if scenario.preexec else None
    result = launch(rocjitsu, scenario.app, hook)
    if not scenario.starts:
        if result.started or result.returncode in (0, None):
            sys.exit(
                f"a daemon that cannot start did not fail the launch: {result.returncode}"
            )
        if "daemon did not become ready" not in result.stderr:
            sys.exit(f"missing readiness diagnostic:\n{result.stderr}")
        return
    if not result.started or result.returncode != 0:
        sys.exit(
            f"the application did not run to completion\n"
            f"started={result.started} rc={result.returncode}\n{result.stderr}"
        )
    if not result.own_group:
        sys.exit("the daemon shares the application's process group")
    if KEEPER_WARNING in result.stderr and not scenario.keeper_warning_allowed:
        # The orphaned daemon's parent is PID 1 on an ordinary host, which is no reason to warn.
        sys.exit("an ordinary launch printed the memory keeper adoption warning")
    if not result.daemon_exited:
        sys.exit("the daemon did not exit")
    if result.socket.exists():
        sys.exit("the daemon exited without removing its socket")
    if scenario.output and scenario.output not in result.stdout:
        sys.exit(f"missing application output {scenario.output!r}")


def enter_pid_namespace():
    """Unshares a user and PID namespace for this process's next child; False if not allowed."""
    uid, gid = os.getuid(), os.getgid()
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWPID) != 0:
        return False
    try:
        for name, text in (
            ("setgroups", "deny"),
            ("uid_map", f"0 {uid} 1"),
            ("gid_map", f"0 {gid} 1"),
        ):
            Path(f"/proc/self/{name}").write_text(text + "\n")
    except OSError:
        return False
    return True


def check_pid1_launcher_warns(rocjitsu):
    with tempfile.TemporaryFile("w+") as stderr:
        child = os.fork()
        if child == 0:
            exit_code = 1
            try:
                if not enter_pid_namespace():
                    exit_code = SKIP_EXIT_CODE
                else:
                    # The next child is PID 1 of the new namespace and is the launcher.
                    init = os.fork()
                    if init == 0:
                        try:
                            os.dup2(stderr.fileno(), 2)
                            command = [
                                rocjitsu,
                                "--profile",
                                "mi350x",
                                "--daemon",
                                "--",
                                "/bin/true",
                            ]
                            os.execv(rocjitsu, command)
                        finally:
                            os._exit(127)
                    _, status = os.waitpid(init, 0)
                    exit_code = os.waitstatus_to_exitcode(status) & 0xFF
            finally:
                os._exit(exit_code)
        _, status = os.waitpid(child, 0)
        exit_code = os.waitstatus_to_exitcode(status)
        if exit_code == SKIP_EXIT_CODE:
            print("PID namespaces are unavailable")
            sys.exit(SKIP_EXIT_CODE)
        stderr.seek(0)
        output = stderr.read()
    if exit_code != 0:
        sys.exit(f"rocjitsu exited with {exit_code}\n{output}")
    if PID1_WARNING not in output or KEEPER_WARNING not in output:
        sys.exit(f"a PID 1 launcher did not warn:\n{output}")


APPS = {
    "app-noop": app_noop,
    "app-wait-children": app_wait_children,
    "app-expect-subreaper": app_expect_subreaper,
    "app-expect-sigchld-ignored": app_expect_sigchld_ignored,
    "app-group-sigint": app_group_sigint,
    "app-daemon-sigterm": app_signal_daemon(signal.SIGTERM),
    "app-daemon-sigint": app_signal_daemon(signal.SIGINT),
}


def run_app(mode):
    daemon = app_report()
    if int(process_stat(daemon)[1]) == os.getpid():
        sys.exit("daemon is a child of the application")
    APPS[mode](daemon)


if __name__ == "__main__":
    if sys.argv[1] in APPS:
        run_app(sys.argv[1])
    elif sys.argv[1] == "pid1-launcher":
        check_pid1_launcher_warns(sys.argv[2])
    else:
        run_scenario(sys.argv[2], sys.argv[1])
