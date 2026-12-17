#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for scripts/run-vfio-guest.py."""

from __future__ import annotations

import contextlib
import errno
import importlib.util
import io
import json
import os
import selectors
from pathlib import Path
import shlex
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

SCRIPT = Path(sys.argv.pop(1)).resolve()
SPEC = importlib.util.spec_from_file_location("run_vfio_guest", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def write_file(path: Path, payload: bytes, mode: int = 0o644) -> None:
    path.write_bytes(payload)
    path.chmod(mode)


def fake_qemu(
    path: Path,
    wait_for_signal: bool = False,
    returncode: int = 0,
    output: str = "workload: PASS",
    supports_vfio: bool = True,
    supports_atomic_ports: bool = False,
    notify_server: bool = True,
) -> None:
    write_file(
        path,
        (
            "#!/usr/bin/env python3\n"
            "import json\n"
            "import os\n"
            "from pathlib import Path\n"
            "import signal\n"
            "import sys\n"
            "if sys.argv[1:3] == ['-accel', 'help']:\n"
            "    print('Accelerators supported in QEMU binary:')\n"
            "    print('tcg')\n"
            "elif sys.argv[1:3] == ['-device', 'help']:\n"
            f"    print('name \\\"vfio-user-pci\\\"') if {supports_vfio!r} else None\n"
            "elif len(sys.argv) > 2 and sys.argv[1] == '-device' and "
            "sys.argv[2] in {'pcie-root-port,help', 'x3130-upstream,help', "
            "'xio3130-downstream,help'}:\n"
            f"    print('x-atomic-comp32= x-atomic-comp64= x-atomic-route=') if {supports_atomic_ports!r} else None\n"
            "else:\n"
            # The SIGTERM test treats qemu.pid appearing as a readiness notification.
            "    pending_pid = Path(__file__).with_suffix('.pid.tmp')\n"
            "    pending_pid.write_text(str(os.getpid()))\n"
            "    pending_pid.replace(Path(__file__).with_suffix('.pid'))\n"
            "    Path(__file__).with_suffix('.argv.json').write_text("
            "json.dumps(sys.argv[1:]))\n"
            f"    print({output!r}, flush=True)\n"
            f"    if {wait_for_signal!r}:\n"
            f"        if {notify_server!r}:\n"
            "            server_pid = int(Path(__file__).with_name('rocjitsu.pid').read_text())\n"
            "            os.kill(server_pid, signal.SIGUSR1)\n"
            "        signal.pause()\n"
            f"    raise SystemExit({returncode})\n"
        ).encode(),
        0o755,
    )


def fake_server(path: Path, behavior: str, supports_vfio: bool = True) -> None:
    actions = {
        "clean": (
            "signal.sigwait({signal.SIGTERM})\n"
            "Path(__file__).with_suffix('.stop').write_text('stopped')\n"
        ),
        "fail": "signal.sigwait({signal.SIGUSR1})\nraise SystemExit(23)\n",
        "exit_clean": "signal.sigwait({signal.SIGUSR1})\n",
        "fail_on_stop": ("signal.sigwait({signal.SIGTERM})\n" "raise SystemExit(23)\n"),
        "slow_stop": "signal.sigwait({signal.SIGTERM})\nimport time\ntime.sleep(0.2)\n",
        "hang_on_stop": "signal.sigwait({signal.SIGTERM})\nsignal.pause()\n",
    }
    socket_startup = (
        "socket_paths = [sys.argv[index + 1] for index, value in "
        "enumerate(sys.argv) if value == '--vfio-socket']\n"
        "ready_fd = int(sys.argv[sys.argv.index('--vfio-ready-fd') + 1])\n"
        "listeners = []\n"
        + (
            "socket_paths = socket_paths[:1]\n"
            if behavior in {"partial_ready", "partial_exit"}
            else ""
        )
        + "for socket_path in socket_paths:\n"
        "    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "    listener.bind(socket_path)\n"
        "    listener.listen()\n"
        "    listeners.append(listener)\n"
    )
    if behavior == "startup_fail":
        startup = "raise SystemExit(23)\n"
        action = ""
    elif behavior == "partial_exit":
        startup = socket_startup
        action = "raise SystemExit(23)\n"
    elif behavior in {"ignore_sigterm", "stall"}:
        startup = (
            (
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                if behavior == "ignore_sigterm"
                else "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})\n"
            )
            + socket_startup
            + "Path(__file__).with_suffix('.bound').write_text('bound')\n"
        )
        action = (
            "while True:\n    signal.pause()\n"
            if behavior == "ignore_sigterm"
            else "signal.sigwait({signal.SIGTERM})\nos.close(ready_fd)\n"
        )
    else:
        startup = (
            "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})\n"
            if behavior in {"fail", "exit_clean"}
            else "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})\n"
        ) + socket_startup + "os.write(ready_fd, b'\\x01')\n" "os.close(ready_fd)\n"
        action = actions["clean" if behavior == "partial_ready" else behavior]
    write_file(
        path,
        (
            "#!/usr/bin/env python3\n"
            "import json\n"
            "import os\n"
            "from pathlib import Path\n"
            "import signal\n"
            "import socket\n"
            "import sys\n"
            "if sys.argv[1:] == ['--check-vfio-user']:\n"
            f"    if {supports_vfio!r}:\n"
            "        print('vfio-user support enabled')\n"
            "        raise SystemExit(0)\n"
            "    print('this build has no vfio-user support', file=sys.stderr)\n"
            "    raise SystemExit(1)\n"
            "Path(__file__).with_suffix('.pid').write_text(str(os.getpid()))\n"
            "Path(__file__).with_suffix('.argv.json').write_text("
            "json.dumps(sys.argv[1:]))\n" + startup + action
        ).encode(),
        0o755,
    )


requires_libc_pidfd = unittest.skipUnless(
    sys.platform.startswith("linux")
    and hasattr(RUNNER.ctypes.CDLL(None), "pidfd_open"),
    "host libc does not provide pidfd_open",
)


def without_python_pidfd_open() -> contextlib.AbstractContextManager:
    old_os = types.SimpleNamespace(**vars(os))
    vars(old_os).pop("pidfd_open", None)
    return mock.patch.object(RUNNER, "os", old_os)


class PidfdTest(unittest.TestCase):
    def test_missing_process_handle_bindings_are_optional(self) -> None:
        with without_python_pidfd_open(), mock.patch.object(
            RUNNER.ctypes, "CDLL", return_value=object()
        ):
            self.assertIsNone(RUNNER.open_pidfd(123))

    def test_kernel_without_pidfd_uses_polling_with_either_binding(self) -> None:
        with mock.patch.object(
            RUNNER.os, "pidfd_open", create=True, side_effect=OSError(errno.ENOSYS, "")
        ):
            self.assertIsNone(RUNNER.open_pidfd(123))
        libc = mock.Mock()
        libc.pidfd_open.return_value = -1
        with without_python_pidfd_open(), mock.patch.object(
            RUNNER.ctypes, "CDLL", return_value=libc
        ), mock.patch.object(RUNNER.ctypes, "get_errno", return_value=errno.ENOSYS):
            self.assertIsNone(RUNNER.open_pidfd(123))

    @requires_libc_pidfd
    def test_missing_python_wrapper_still_observes_child_exit(self) -> None:
        # Force the manylinux Python path but use a real kernel process handle.
        with without_python_pidfd_open():
            child = subprocess.Popen([sys.executable, "-c", "pass"])
            try:
                fd = RUNNER.open_pidfd(child.pid)
                if fd is None:
                    self.skipTest("kernel does not support pidfd_open")
                try:
                    self.assertFalse(os.get_inheritable(fd))
                    with selectors.DefaultSelector() as selector:
                        selector.register(fd, selectors.EVENT_READ)
                        self.assertTrue(selector.select(timeout=5))
                    self.assertEqual(child.wait(timeout=5), 0)
                finally:
                    os.close(fd)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()

    def test_both_bindings_preserve_permission_errors(self) -> None:
        with mock.patch.object(
            RUNNER.os, "pidfd_open", create=True, side_effect=OSError(errno.EPERM, "")
        ), self.assertRaises(OSError) as caught:
            RUNNER.open_pidfd(123)
        self.assertEqual(caught.exception.errno, errno.EPERM)
        libc = mock.Mock()
        libc.pidfd_open.return_value = -1
        with without_python_pidfd_open(), mock.patch.object(
            RUNNER.ctypes, "CDLL", return_value=libc
        ), mock.patch.object(RUNNER.ctypes, "get_errno", return_value=errno.EPERM):
            with self.assertRaises(OSError) as caught:
                RUNNER.open_pidfd(123)
        self.assertEqual(caught.exception.errno, errno.EPERM)


@unittest.skipUnless(sys.platform.startswith("linux"), "VFIO launcher is Linux-only")
class RunVfioGuestTest(unittest.TestCase):
    def run_fake_guest(
        self,
        root: Path,
        server_behavior: str,
        qemu_wait_for_signal: bool = False,
        qemu_returncode: int = 0,
        qemu_output: str = "workload: PASS",
        startup_timeout: float | None = None,
        socket_names: list[str] | None = None,
        node: str | None = None,
        extra_options: list[str] | None = None,
        smp: int | None = None,
    ) -> tuple[int, str]:
        kernel = root / "vmlinuz"
        initramfs = root / "initramfs.gz"
        config = root / "config.json"
        qemu = root / "qemu"
        rocjitsu = root / "rocjitsu"
        write_file(kernel, b"kernel")
        write_file(initramfs, b"initramfs")
        write_file(config, b"{}\n")
        fake_qemu(qemu, qemu_wait_for_signal, qemu_returncode, qemu_output)
        fake_server(rocjitsu, server_behavior)

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics):
            arguments = [
                "--kernel",
                str(kernel),
                "--initramfs",
                str(initramfs),
                "--qemu",
                str(qemu),
                "--rocjitsu",
                str(rocjitsu),
                "--config",
                str(config),
                "--output",
                str(root / "run"),
                "--accel",
                "tcg",
                "--expect-log",
                "workload: PASS",
            ]
            if startup_timeout is not None:
                arguments.extend(["--startup-timeout", str(startup_timeout)])
            if socket_names is not None:
                for name in socket_names:
                    arguments.extend(["--socket", str(root / "run" / name)])
            if node is not None:
                arguments.extend(["--node", node])
            if extra_options is not None:
                arguments.extend(extra_options)
            if smp is not None:
                arguments.extend(["--smp", str(smp)])
            status = RUNNER.main(arguments)
        return status, diagnostics.getvalue()

    def assert_fake_processes_reaped(self, root: Path) -> None:
        for name in ("qemu", "rocjitsu"):
            self.assert_fake_process_reaped(root, name)

    def assert_fake_process_reaped(self, root: Path, name: str) -> None:
        pid_file = (root / name).with_suffix(".pid")
        self.assertTrue(pid_file.is_file(), f"{name} never recorded its pid")
        pid = int(pid_file.read_text(encoding="utf-8"))
        with self.assertRaises(ChildProcessError, msg=f"{name} was not reaped"):
            os.waitpid(pid, os.WNOHANG)

    def assert_process_gone(self, pid: int) -> None:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.01)
        self.fail(f"process {pid} is still alive")

    def run_spawn_window_interrupt(
        self, root: Path, target: str
    ) -> tuple[int, str, bool]:
        kernel = root / "vmlinuz"
        initramfs = root / "initramfs.gz"
        config = root / "config.json"
        qemu = root / "qemu"
        rocjitsu = root / "rocjitsu"
        write_file(kernel, b"kernel")
        write_file(initramfs, b"initramfs")
        write_file(config, b"{}\n")
        fake_qemu(qemu, wait_for_signal=True, notify_server=False)
        fake_server(rocjitsu, "clean")

        arguments = [
            "--kernel",
            str(kernel),
            "--initramfs",
            str(initramfs),
            "--qemu",
            str(qemu),
            "--rocjitsu",
            str(rocjitsu),
            "--config",
            str(config),
            "--output",
            str(root / "run"),
            "--accel",
            "tcg",
            "--expect-log",
            "workload: PASS",
        ]
        real_popen = subprocess.Popen
        spawned: subprocess.Popen[str] | None = None
        interrupted = False

        def popen_with_interrupt(
            command: list[str], *popen_args: object, **popen_kwargs: object
        ) -> subprocess.Popen[str]:
            nonlocal interrupted, spawned
            process = real_popen(command, *popen_args, **popen_kwargs)
            is_target = (target == "server" and "--vfio-ready-fd" in command) or (
                target == "qemu" and "-kernel" in command
            )
            if is_target and not interrupted:
                interrupted = True
                spawned = process
                os.kill(os.getpid(), signal.SIGTERM)
            return process

        diagnostics = io.StringIO()
        try:
            with contextlib.redirect_stderr(diagnostics), mock.patch.object(
                RUNNER.subprocess, "Popen", side_effect=popen_with_interrupt
            ):
                status = RUNNER.main(arguments)
            self.assertTrue(interrupted, f"did not intercept the {target} spawn")
            self.assertIsNotNone(spawned)
            reaped = spawned.returncode is not None
        finally:
            if spawned is not None and spawned.returncode is None:
                spawned.kill()
                spawned.wait()
        return status, diagnostics.getvalue(), reaped

    def run_cleanup_window_interrupt(
        self, root: Path, target: str
    ) -> tuple[int, str, bool]:
        kernel = root / "vmlinuz"
        initramfs = root / "initramfs.gz"
        config = root / "config.json"
        qemu = root / "qemu"
        rocjitsu = root / "rocjitsu"
        write_file(kernel, b"kernel")
        write_file(initramfs, b"initramfs")
        write_file(config, b"{}\n")
        # A nonzero guest exit defers the server stop to finish_server.
        fake_qemu(
            qemu,
            wait_for_signal=target == "qemu",
            returncode=17 if target == "server" else 0,
        )
        fake_server(rocjitsu, "fail" if target == "qemu" else "clean")

        arguments = [
            "--kernel",
            str(kernel),
            "--initramfs",
            str(initramfs),
            "--qemu",
            str(qemu),
            "--rocjitsu",
            str(rocjitsu),
            "--config",
            str(config),
            "--output",
            str(root / "run"),
            "--accel",
            "tcg",
            "--expect-log",
            "workload: PASS",
        ]
        interrupted = False
        real_kill = subprocess.Popen.kill
        real_send_signal = subprocess.Popen.send_signal

        def kill_with_interrupt(process: subprocess.Popen[str]) -> None:
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                os.kill(os.getpid(), signal.SIGTERM)
            real_kill(process)

        def send_signal_with_interrupt(
            process: subprocess.Popen[str], signum: int
        ) -> None:
            nonlocal interrupted
            if signum == signal.SIGTERM and not interrupted:
                interrupted = True
                os.kill(os.getpid(), signal.SIGTERM)
            real_send_signal(process, signum)

        patcher = mock.patch.object(
            RUNNER.subprocess.Popen,
            "kill" if target == "qemu" else "send_signal",
            new=kill_with_interrupt if target == "qemu" else send_signal_with_interrupt,
        )
        diagnostics = io.StringIO()
        try:
            with contextlib.redirect_stderr(diagnostics), patcher:
                status = RUNNER.main(arguments)
            self.assertTrue(interrupted, f"did not intercept {target} cleanup")
            self.assert_fake_processes_reaped(root)
            socket_removed = not (root / "run/vfio-user.sock").exists()
        finally:
            for executable in (qemu, rocjitsu):
                pid_file = executable.with_suffix(".pid")
                if not pid_file.is_file():
                    continue
                pid = int(pid_file.read_text(encoding="utf-8"))
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
        return status, diagnostics.getvalue(), socket_removed

    def run_readiness_close_interrupt(self, root: Path) -> tuple[int, str, bool]:
        kernel = root / "vmlinuz"
        initramfs = root / "initramfs.gz"
        config = root / "config.json"
        qemu = root / "qemu"
        rocjitsu = root / "rocjitsu"
        write_file(kernel, b"kernel")
        write_file(initramfs, b"initramfs")
        write_file(config, b"{}\n")
        fake_qemu(qemu)
        fake_server(rocjitsu, "clean")

        arguments = [
            "--kernel",
            str(kernel),
            "--initramfs",
            str(initramfs),
            "--qemu",
            str(qemu),
            "--rocjitsu",
            str(rocjitsu),
            "--config",
            str(config),
            "--output",
            str(root / "run"),
            "--accel",
            "tcg",
            "--expect-log",
            "workload: PASS",
        ]
        real_wait_for_server_ready = RUNNER.wait_for_server_ready
        real_close = os.close
        ready_fd: int | None = None
        interrupted = False

        def wait_for_server_ready_with_capture(
            path: Path,
            process: subprocess.Popen[str],
            fd: int,
            timeout: float,
        ) -> tuple[int, int]:
            nonlocal ready_fd
            ready_fd = fd
            return real_wait_for_server_ready(path, process, fd, timeout)

        def close_with_interrupt(fd: int) -> None:
            nonlocal interrupted
            real_close(fd)
            if fd == ready_fd and not interrupted:
                interrupted = True
                os.kill(os.getpid(), signal.SIGTERM)

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics), mock.patch.object(
            RUNNER,
            "wait_for_server_ready",
            side_effect=wait_for_server_ready_with_capture,
        ), mock.patch.object(RUNNER.os, "close", side_effect=close_with_interrupt):
            status = RUNNER.main(arguments)

        self.assertTrue(interrupted, "did not interrupt readiness descriptor close")
        self.assert_fake_process_reaped(root, "rocjitsu")
        self.assertFalse((root / "qemu.pid").exists())
        return (
            status,
            diagnostics.getvalue(),
            not (root / "run/vfio-user.sock").exists(),
        )

    def test_auto_acceleration_falls_back_to_tcg(self) -> None:
        self.assertEqual(
            RUNNER.select_accelerator(
                "auto", {"kvm", "tcg"}, Path("/definitely/missing/kvm")
            ),
            "tcg",
        )

    def test_guest_cpu_count_reaches_qemu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "clean", smp=4)
            self.assertEqual(status, 0, diagnostics)
            qemu_arguments = json.loads((root / "qemu.argv.json").read_text())
            self.assertEqual(qemu_arguments[qemu_arguments.index("-smp") + 1], "4")
            self.assert_fake_processes_reaped(root)

    def test_timeout_options_are_not_supported(self) -> None:
        required = [
            "--kernel",
            "kernel",
            "--initramfs",
            "initramfs",
            "--qemu",
            "qemu",
            "--rocjitsu",
            "rocjitsu",
            "--config",
            "config",
            "--output",
            "output",
        ]
        for option in ("--timeout", "--socket-timeout"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    RUNNER.parse_arguments([*required, option, "12.5"])

    def test_timeouts_must_be_positive_and_finite(self) -> None:
        required = [
            "--kernel",
            "kernel",
            "--initramfs",
            "initramfs",
            "--qemu",
            "qemu",
            "--rocjitsu",
            "rocjitsu",
            "--config",
            "config",
            "--output",
            "output",
        ]
        for option in ("--probe-timeout", "--startup-timeout", "--shutdown-timeout"):
            for value in ("0", "-1", "nan", "inf"):
                with self.subTest(option=option, value=value):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            RUNNER.parse_arguments([*required, option, value])

    def test_network_options_require_a_pair_and_one_socket_mode(self) -> None:
        required = [
            "--kernel",
            "kernel",
            "--initramfs",
            "initramfs",
            "--qemu",
            "qemu",
            "--rocjitsu",
            "rocjitsu",
            "--config",
            "config",
            "--output",
            "output",
        ]
        invalid = (
            ["--net-mac", "02:00:00:00:00:01"],
            ["--net-socket-listen", "127.0.0.1:17000"],
            ["--net-socket-connect", "127.0.0.1:17000"],
            ["--net-socket-mcast", "239.192.0.1:17000"],
            [
                "--net-socket-listen",
                "127.0.0.1:17000",
                "--net-socket-connect",
                "127.0.0.1:17001",
                "--net-mac",
                "02:00:00:00:00:01",
            ],
        )
        for options in invalid:
            with self.subTest(options=options), contextlib.redirect_stderr(
                io.StringIO()
            ):
                with self.assertRaises(SystemExit) as caught:
                    RUNNER.parse_arguments([*required, *options])
                self.assertEqual(caught.exception.code, 2)

    def test_network_endpoint_and_mac_validation(self) -> None:
        network = RUNNER.SocketNetwork("listen", "127.0.0.1:00080", "02:AB:00:00:00:01")
        self.assertEqual(network.endpoint, "127.0.0.1:80")
        self.assertEqual(network.mac, "02:ab:00:00:00:01")
        multicast = RUNNER.SocketNetwork(
            "mcast", "239.192.0.1:00080", "02:00:00:00:00:02"
        )
        self.assertEqual(multicast.endpoint, "239.192.0.1:80")
        with self.assertRaisesRegex(RUNNER.GuestRunError, "must be multicast"):
            RUNNER.SocketNetwork("mcast", "127.0.0.1:80", "02:00:00:00:00:02")
        self.assertEqual(RUNNER.validate_network_endpoint("127.0.0.1:1"), "127.0.0.1:1")
        self.assertEqual(
            RUNNER.validate_network_endpoint("127.0.0.1:65535"),
            "127.0.0.1:65535",
        )

        bad_endpoints = (
            "localhost:80",
            "127.0.0.256:80",
            "[::1]:80",
            "127.0.0.1",
            "127.0.0.1:0",
            "127.0.0.1:65536",
            "127.0.0.1:１２",
            "127.0.0.1:80,server=on",
            "127.0.0.1,foo=bar:80",
            "127.0.0.1:80\n",
            "127.0.0.1:" + "9" * 5000,
        )
        for endpoint in bad_endpoints:
            with self.subTest(endpoint=endpoint[:40]), self.assertRaises(
                RUNNER.GuestRunError
            ):
                RUNNER.SocketNetwork("listen", endpoint, "02:00:00:00:00:01")

        bad_macs = (
            "01:00:00:00:00:01",
            "ff:ff:ff:ff:ff:ff",
            "02:00:00:00:00",
            "02-00-00-00-00-01",
            "02:00:00:00:00:gg",
            "02:00:00:00:00:01,netdev=other",
            "02:00:00:00:00:01\n",
        )
        for mac in bad_macs:
            with self.subTest(mac=mac), self.assertRaises(RUNNER.GuestRunError):
                RUNNER.SocketNetwork("connect", "127.0.0.1:17000", mac)

        with self.assertRaisesRegex(
            RUNNER.GuestRunError, "unknown network socket mode"
        ):
            RUNNER.SocketNetwork("bridge", "127.0.0.1:17000", "02:00:00:00:00:01")

    def test_invalid_network_value_fails_before_file_checks_or_spawning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            required = [
                "--kernel",
                "missing-kernel",
                "--initramfs",
                "missing-initramfs",
                "--qemu",
                "missing-qemu",
                "--rocjitsu",
                "missing-rocjitsu",
                "--config",
                "missing-config",
                "--output",
                str(output),
            ]
            for options in (
                [
                    "--net-socket-listen",
                    "127.0.0.1:80,foo=bar",
                    "--net-mac",
                    "02:00:00:00:00:01",
                ],
                [
                    "--net-socket-connect",
                    "127.0.0.1:17000",
                    "--net-mac",
                    "01:00:00:00:00:01",
                ],
            ):
                with self.subTest(options=options), mock.patch.object(
                    RUNNER, "require_file", side_effect=AssertionError("file checked")
                ), mock.patch.object(
                    RUNNER.subprocess, "Popen", side_effect=AssertionError("spawned")
                ):
                    diagnostics = io.StringIO()
                    with contextlib.redirect_stderr(diagnostics):
                        status = RUNNER.main([*required, *options])
                    self.assertEqual(status, 1)
                    self.assertIn("network", diagnostics.getvalue())
                    self.assertFalse(output.exists())

    def run_blocked_probe(self, timeout: float, *, interrupt: bool = False) -> str:
        real_popen = subprocess.Popen
        spawned: subprocess.Popen[str] | None = None

        def capture_probe(
            command: list[str], *popen_args: object, **popen_kwargs: object
        ) -> subprocess.Popen[str]:
            nonlocal spawned
            spawned = real_popen(command, *popen_args, **popen_kwargs)
            if interrupt:
                os.kill(os.getpid(), signal.SIGTERM)
            return spawned

        try:
            with mock.patch.object(
                RUNNER.subprocess, "Popen", side_effect=capture_probe
            ), self.assertRaises(RUNNER.GuestRunError) as caught:
                RUNNER.run_capability_probe(
                    [sys.executable, "-c", "import signal; signal.pause()"],
                    "test probe",
                    timeout,
                )
            self.assertIsNotNone(spawned)
            self.assertEqual(spawned.returncode, -signal.SIGKILL)
            with self.assertRaises(ChildProcessError, msg="probe was not reaped"):
                os.waitpid(spawned.pid, os.WNOHANG)
            return str(caught.exception)
        finally:
            if spawned is not None and spawned.returncode is None:
                spawned.kill()
                spawned.wait()

    def test_capability_probe_timeout_kills_and_reaps_child(self) -> None:
        diagnostics = self.run_blocked_probe(0.05)
        self.assertIn("test probe did not complete within 0.05 seconds", diagnostics)

    def test_sigterm_in_capability_probe_spawn_window_reaps_probe(self) -> None:
        diagnostics = self.run_blocked_probe(5, interrupt=True)
        self.assertIn("launcher received SIGTERM", diagnostics)

    def test_qemu_arguments_preserve_caller_policy(self) -> None:
        arguments = RUNNER.build_qemu_arguments(
            Path("/qemu"),
            Path("/guest/vmlinuz"),
            Path("/guest/initramfs.gz"),
            [Path("/tmp/device.sock")],
            "tcg",
            "3G",
            "console=ttyS0 rdinit=/init workload=gemm",
        )

        self.assertEqual(arguments[arguments.index("-cpu") + 1], "qemu64,+hypervisor")
        self.assertEqual(arguments[arguments.index("-m") + 1], "3G")
        self.assertIn("memory-backend-memfd,id=mem,size=3G,share=on", arguments)
        self.assertEqual(
            arguments[arguments.index("-append") + 1],
            "console=ttyS0 rdinit=/init workload=gemm",
        )
        device = json.loads(arguments[arguments.index("-device") + 1])
        self.assertEqual(device["driver"], "vfio-user-pci")
        self.assertEqual(device["rombar"], 0)
        self.assertEqual(device["socket"], {"type": "unix", "path": "/tmp/device.sock"})
        self.assertNotIn("bus", device)
        self.assertNotIn("addr", device)
        self.assertNotIn("id", device)
        self.assertEqual(
            arguments,
            [
                "/qemu",
                "-accel",
                "tcg",
                "-cpu",
                "qemu64,+hypervisor",
                "-m",
                "3G",
                "-object",
                "memory-backend-memfd,id=mem,size=3G,share=on",
                "-machine",
                "q35,memory-backend=mem",
                "-kernel",
                "/guest/vmlinuz",
                "-initrd",
                "/guest/initramfs.gz",
                "-append",
                "console=ttyS0 rdinit=/init workload=gemm",
                "-device",
                (
                    '{"driver":"vfio-user-pci","rombar":0,'
                    '"socket":{"path":"/tmp/device.sock","type":"unix"}}'
                ),
                "-nodefaults",
                "-no-user-config",
                "-display",
                "none",
                "-monitor",
                "none",
                "-serial",
                "stdio",
                "-no-reboot",
            ],
        )

    def test_socket_network_assigns_single_gpu_to_slot_four(self) -> None:
        arguments = RUNNER.build_qemu_arguments(
            Path("/qemu"),
            Path("/vmlinuz"),
            Path("/initramfs"),
            [Path("/tmp/gpu0.sock")],
            "tcg",
            "4G",
            "console=ttyS0",
            RUNNER.SocketNetwork("listen", "127.0.0.1:17000", "02:00:00:00:00:01"),
        )
        gpu = json.loads(arguments[arguments.index("-device") + 1])
        self.assertEqual(gpu["bus"], "pcie.0")
        self.assertEqual(gpu["addr"], "0x4")
        self.assertEqual(gpu["id"], "rocjitsu-gpu-0")

    def test_qemu_arguments_add_socket_network_nic_after_four_gpu_slots(self) -> None:
        paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(4)]
        baseline = RUNNER.build_qemu_arguments(
            Path("/qemu"),
            Path("/vmlinuz"),
            Path("/initramfs"),
            paths,
            "tcg",
            "4G",
            "console=ttyS0",
        )
        insertion = baseline.index("-nodefaults")
        self.assertNotIn("-netdev", baseline)

        for mode in ("listen", "connect", "mcast"):
            with self.subTest(mode=mode):
                endpoint = "239.192.0.1:17000" if mode == "mcast" else "127.0.0.1:17000"
                arguments = RUNNER.build_qemu_arguments(
                    Path("/qemu"),
                    Path("/vmlinuz"),
                    Path("/initramfs"),
                    paths,
                    "tcg",
                    "4G",
                    "console=ttyS0",
                    RUNNER.SocketNetwork(mode, endpoint, "02:AA:00:00:00:01"),
                )
                self.assertEqual(arguments[:insertion], baseline[:insertion])
                self.assertEqual(arguments[insertion], "-netdev")
                self.assertEqual(
                    arguments[insertion + 1],
                    f"socket,id=rocjitsu-net0,{mode}={endpoint}"
                    + (",localaddr=127.0.0.1" if mode == "mcast" else ""),
                )
                self.assertEqual(arguments[insertion + 2], "-device")
                self.assertEqual(arguments[insertion + 4 :], baseline[insertion:])
                nic = json.loads(arguments[insertion + 3])
                self.assertEqual(
                    nic,
                    {
                        "driver": "virtio-net-pci",
                        "netdev": "rocjitsu-net0",
                        "mac": "02:aa:00:00:00:01",
                        "bus": "pcie.0",
                        "addr": "0x8",
                        "id": "rocjitsu-nic0",
                    },
                )

    def test_socket_network_rejects_fifth_gpu_slot(self) -> None:
        paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(5)]
        with self.assertRaisesRegex(
            RUNNER.GuestRunError, "at most four VFIO-user devices"
        ):
            RUNNER.build_qemu_arguments(
                Path("/qemu"),
                Path("/vmlinuz"),
                Path("/initramfs"),
                paths,
                "tcg",
                "4G",
                "console=ttyS0",
                RUNNER.SocketNetwork("listen", "127.0.0.1:17000", "02:00:00:00:00:01"),
            )

    def test_multi_gpu_qemu_arguments_assign_stable_root_bus_slots(self) -> None:
        for count in (2, 4):
            with self.subTest(count=count):
                paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(count)]
                arguments = RUNNER.build_qemu_arguments(
                    Path("/qemu"),
                    Path("/guest/vmlinuz"),
                    Path("/guest/initramfs.gz"),
                    paths,
                    "tcg",
                    "4G",
                    "console=ttyS0",
                )
                devices = [
                    json.loads(arguments[index + 1])
                    for index, value in enumerate(arguments)
                    if value == "-device"
                ]
                self.assertEqual(len(devices), count)
                for ordinal, device in enumerate(devices):
                    self.assertEqual(
                        device["socket"], {"type": "unix", "path": str(paths[ordinal])}
                    )
                    self.assertEqual(device["bus"], "pcie.0")
                    self.assertEqual(device["addr"], f"0x{ordinal + 4:x}")
                    self.assertEqual(device["id"], f"rocjitsu-gpu-{ordinal}")

    def test_atomic_port_probe_requires_explicit_properties(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            qemu = Path(temporary) / "qemu"
            fake_qemu(qemu)
            with self.assertRaisesRegex(
                RUNNER.GuestRunError, "lacks opt-in AtomicOp properties"
            ):
                RUNNER.require_qemu_atomic_ports(qemu, 5)
            fake_qemu(qemu, supports_atomic_ports=True)
            RUNNER.require_qemu_atomic_ports(qemu, 5)

    def test_peer_probe_switch_preserves_socket_identity(self) -> None:
        bridges = [
            "pcie-root-port,id=p2v-rp,bus=pcie.0,addr=0x4,chassis=1,slot=4,x-speed=2_5,x-width=1",
            "x3130-upstream,id=p2v-up,bus=p2v-rp,addr=0x0",
            "xio3130-downstream,id=p2v-down-0,bus=p2v-up,addr=0x0,chassis=2,slot=0",
            "xio3130-downstream,id=p2v-down-1,bus=p2v-up,addr=0x1,chassis=3,slot=1",
            "xio3130-downstream,id=p2v-down-2,bus=p2v-up,addr=0x2,chassis=4,slot=2",
            "xio3130-downstream,id=p2v-down-3,bus=p2v-up,addr=0x3,chassis=5,slot=3",
            "xio3130-downstream,id=p2v-down-4,bus=p2v-up,addr=0x4,chassis=6,slot=4",
            "xio3130-downstream,id=p2v-down-5,bus=p2v-up,addr=0x5,chassis=7,slot=5",
            "xio3130-downstream,id=p2v-down-6,bus=p2v-up,addr=0x6,chassis=8,slot=6",
            "xio3130-downstream,id=p2v-down-7,bus=p2v-up,addr=0x7,chassis=9,slot=7",
        ]
        for count in (2, 4, 8):
            with self.subTest(count=count):
                paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(count)]
                arguments = RUNNER.build_qemu_arguments(
                    Path("/qemu"),
                    Path("/vmlinuz"),
                    Path("/initramfs"),
                    paths,
                    "tcg",
                    "4G",
                    "console=ttyS0",
                    p2v_switch_topology=True,
                )
                devices = [
                    arguments[index + 1]
                    for index, value in enumerate(arguments)
                    if value == "-device"
                ]
                self.assertEqual(devices[: count + 2], bridges[: count + 2])
                gpus = [json.loads(device) for device in devices[count + 2 :]]
                self.assertEqual(len(gpus), count)
                for ordinal, gpu in enumerate(gpus):
                    self.assertEqual(gpu["bus"], f"p2v-down-{ordinal}")
                    self.assertEqual(gpu["addr"], "0x0")
                    self.assertEqual(gpu["id"], f"rocjitsu-gpu-{ordinal}")
                    self.assertEqual(gpu["socket"]["path"], str(paths[ordinal]))

        for count in (1, 3, 5, 9):
            with self.subTest(unsupported_count=count):
                paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(count)]
                with self.assertRaisesRegex(RUNNER.GuestRunError, "two, four or eight"):
                    RUNNER.build_qemu_arguments(
                        Path("/qemu"),
                        Path("/vmlinuz"),
                        Path("/initramfs"),
                        paths,
                        "tcg",
                        "4G",
                        "console=ttyS0",
                        p2v_switch_topology=True,
                    )

    def test_atomic_root_sets_only_selected_bridge_capabilities(self) -> None:
        paths = [Path("/tmp/gpu0.sock"), Path("/tmp/gpu1.sock")]
        arguments = RUNNER.build_qemu_arguments(
            Path("/qemu"),
            Path("/vmlinuz"),
            Path("/initramfs"),
            paths,
            "tcg",
            "4G",
            "console=ttyS0",
            p2v_switch_topology=True,
            p2v_atomic_root=True,
        )
        bridges = [
            arguments[index + 1]
            for index, value in enumerate(arguments)
            if value == "-device"
        ][:4]
        self.assertIn("x-atomic-comp32=on,x-atomic-comp64=on", bridges[0])
        self.assertIn("x-atomic-route=on", bridges[1])
        self.assertIn("x-atomic-route=on", bridges[2])
        self.assertIn("x-atomic-route=on", bridges[3])
        with self.assertRaisesRegex(
            RUNNER.GuestRunError, "requires the switch topology"
        ):
            RUNNER.build_qemu_arguments(
                Path("/qemu"),
                Path("/vmlinuz"),
                Path("/initramfs"),
                paths,
                "tcg",
                "4G",
                "console=ttyS0",
                p2v_atomic_root=True,
            )

    def test_multi_gpu_qemu_arguments_stop_before_q35_chipset_slots(self) -> None:
        paths = [Path(f"/tmp/gpu{ordinal}.sock") for ordinal in range(25)]
        with self.assertRaisesRegex(
            RUNNER.GuestRunError, "too many VFIO-user devices for Q35 PCI slots"
        ):
            RUNNER.build_qemu_arguments(
                Path("/qemu"),
                Path("/guest/vmlinuz"),
                Path("/guest/initramfs.gz"),
                paths,
                "tcg",
                "4G",
                "console=ttyS0",
            )

    def test_log_checks_are_generic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "guest.log"
            log.write_text("kernel booted\nworkload: PASS\n", encoding="utf-8")
            RUNNER.check_guest_log(log, ["workload: PASS"], ["workload: FAIL"])
            with self.assertRaisesRegex(RUNNER.GuestRunError, "rejected text"):
                RUNNER.check_guest_log(log, [], ["kernel booted"])

    def test_dry_run_prints_commands_without_persisting_input_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu)
            fake_server(rocjitsu, "clean")
            output = root / "run"

            diagnostics = io.StringIO()
            commands = io.StringIO()
            with contextlib.redirect_stderr(diagnostics), contextlib.redirect_stdout(
                commands
            ):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(output),
                        "--append",
                        "console=ttyS0 test=1",
                        "--fabric-effect-trace",
                        "--dry-run",
                    ]
                )

            self.assertEqual(status, 0, diagnostics.getvalue())
            self.assertIn("--vfio-socket", commands.getvalue())
            self.assertIn("--fabric-effect-trace", commands.getvalue())
            self.assertNotIn("--vfio-ready-fd", commands.getvalue())
            self.assertIn("console=ttyS0 test=1", commands.getvalue())
            self.assertFalse((output / "run-manifest.json").exists())
            self.assertFalse(output.exists())

    def test_dry_run_prints_socket_network_argv_without_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            output = root / "run"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu)
            fake_server(rocjitsu, "clean")

            commands = io.StringIO()
            diagnostics = io.StringIO()
            with contextlib.redirect_stdout(commands), contextlib.redirect_stderr(
                diagnostics
            ):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(output),
                        "--accel",
                        "tcg",
                        "--net-socket-connect",
                        "127.0.0.1:17001",
                        "--net-mac",
                        "02:00:00:00:00:02",
                        "--dry-run",
                    ]
                )

            self.assertEqual(status, 0, diagnostics.getvalue())
            server_command, qemu_command = map(
                shlex.split, commands.getvalue().splitlines()
            )
            self.assertEqual(
                server_command,
                [
                    str(rocjitsu),
                    "--config",
                    str(config),
                    "--vfio-socket",
                    str(output / "vfio-user.sock"),
                ],
            )
            self.assertEqual(
                qemu_command[qemu_command.index("-netdev") + 1],
                "socket,id=rocjitsu-net0,connect=127.0.0.1:17001",
            )
            nic = json.loads(qemu_command[qemu_command.index("-netdev") + 3])
            self.assertEqual(nic["driver"], "virtio-net-pci")
            self.assertEqual(nic["addr"], "0x8")
            self.assertFalse(output.exists())
            self.assertFalse((root / "qemu.argv.json").exists())

    def test_dry_run_rejects_a_non_executable_server(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu)
            write_file(rocjitsu, b"#!/bin/sh\nexit 0\n", 0o644)

            diagnostics = io.StringIO()
            with contextlib.redirect_stderr(diagnostics):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(root / "run"),
                        "--dry-run",
                    ]
                )

            self.assertEqual(status, 1)
            self.assertIn("rocjitsu is not executable", diagnostics.getvalue())

    def test_dry_run_rejects_qemu_without_vfio_user_pci(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu, supports_vfio=False)
            fake_server(rocjitsu, "clean")

            diagnostics = io.StringIO()
            with contextlib.redirect_stderr(diagnostics):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(root / "run"),
                        "--dry-run",
                    ]
                )

            self.assertEqual(status, 1)
            self.assertIn(
                "does not provide the vfio-user-pci device", diagnostics.getvalue()
            )

    def test_dry_run_rejects_rocjitsu_without_vfio_user_support(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu)
            fake_server(rocjitsu, "clean", supports_vfio=False)

            diagnostics = io.StringIO()
            with contextlib.redirect_stderr(diagnostics):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(root / "run"),
                        "--dry-run",
                    ]
                )

            self.assertEqual(status, 1)
            self.assertIn("no usable vfio-user support", diagnostics.getvalue())

    def test_preexisting_output_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            write_file(qemu, b"#!/bin/sh\nexit 0\n", 0o755)
            write_file(rocjitsu, b"#!/bin/sh\nexit 0\n", 0o755)
            output = root / "run"
            output.mkdir()
            diagnostics = io.StringIO()
            with contextlib.redirect_stderr(diagnostics):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(output),
                        "--dry-run",
                    ]
                )
            self.assertEqual(status, 1)
            self.assertIn("run output directory already exists", diagnostics.getvalue())

    def test_socket_must_be_owned_by_the_run_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            write_file(qemu, b"#!/bin/sh\nexit 0\n", 0o755)
            write_file(rocjitsu, b"#!/bin/sh\nexit 0\n", 0o755)
            external_socket = root / "unrelated.sock"
            external_socket.write_text("owned by another service", encoding="utf-8")
            diagnostics = io.StringIO()
            with contextlib.redirect_stderr(diagnostics):
                status = RUNNER.main(
                    [
                        "--kernel",
                        str(kernel),
                        "--initramfs",
                        str(initramfs),
                        "--qemu",
                        str(qemu),
                        "--rocjitsu",
                        str(rocjitsu),
                        "--config",
                        str(config),
                        "--output",
                        str(root / "run"),
                        "--socket",
                        str(external_socket),
                        "--dry-run",
                    ]
                )
            self.assertEqual(status, 1)
            self.assertIn("socket must be directly inside", diagnostics.getvalue())
            self.assertEqual(
                external_socket.read_text(encoding="utf-8"),
                "owned by another service",
            )

    def test_socket_paths_reject_aliases_existing_files_and_long_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            alias = root / "alias"
            alias.symlink_to(root, target_is_directory=True)
            first = output / "gpu0.sock"
            with self.assertRaisesRegex(RUNNER.GuestRunError, "duplicate"):
                RUNNER.validate_socket_paths(
                    output, [first, alias / "run" / "gpu0.sock"]
                )
            with self.assertRaisesRegex(RUNNER.GuestRunError, "directly inside"):
                RUNNER.validate_socket_paths(output, [output / ".." / "other.sock"])
            with self.assertRaisesRegex(RUNNER.GuestRunError, "too long"):
                RUNNER.validate_socket_paths(output, [output / ("s" * 100)])

            output.mkdir()
            first.write_text("occupied", encoding="utf-8")
            with self.assertRaisesRegex(RUNNER.GuestRunError, "already exists"):
                RUNNER.validate_socket_paths(output, [first])

    def test_duplicate_socket_is_rejected_before_spawning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "clean", socket_names=["gpu0.sock", "gpu0.sock"]
            )
            self.assertEqual(status, 1)
            self.assertIn("duplicate vfio-user socket path", diagnostics)
            self.assertFalse((root / "rocjitsu.pid").exists())
            self.assertFalse((root / "qemu.pid").exists())
            self.assertFalse((root / "run").exists())

    def test_readiness_signal_observes_a_real_unix_socket(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            socket_path = Path(temporary) / "vfio-user.sock"
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(socket_path))
                listener.listen()
                ready_read, ready_write = os.pipe()
                try:
                    os.write(ready_write, b"\x01")
                    identity = RUNNER.wait_for_server_ready(
                        [socket_path],
                        mock.Mock(poll=mock.Mock(return_value=None)),
                        ready_read,
                    )
                finally:
                    os.close(ready_write)
                    os.close(ready_read)

            socket_stat = socket_path.lstat()
            self.assertEqual(
                identity[socket_path], (socket_stat.st_dev, socket_stat.st_ino)
            )

    def test_readiness_pipe_eof_reports_startup_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            socket_path = Path(temporary) / "vfio-user.sock"
            ready_read, ready_write = os.pipe()
            os.close(ready_write)
            try:
                with self.assertRaisesRegex(
                    RUNNER.GuestRunError, "closed its readiness channel"
                ):
                    RUNNER.wait_for_server_ready(
                        [socket_path],
                        mock.Mock(poll=mock.Mock(return_value=23)),
                        ready_read,
                    )
            finally:
                os.close(ready_read)

    def test_readiness_rejects_a_non_socket_in_the_multi_gpu_list(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "gpu0.sock"
            second = root / "gpu1.sock"
            second.write_text("not a socket", encoding="utf-8")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(first))
                listener.listen()
                ready_read, ready_write = os.pipe()
                try:
                    os.write(ready_write, b"\x01")
                    with self.assertRaisesRegex(
                        RUNNER.GuestRunError, "socket path is not a socket"
                    ):
                        RUNNER.wait_for_server_ready(
                            [first, second],
                            mock.Mock(poll=mock.Mock(return_value=None)),
                            ready_read,
                        )
                finally:
                    os.close(ready_write)
                    os.close(ready_read)

    def test_cleanup_removes_only_the_observed_real_socket(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            socket_path = Path(temporary) / "vfio-user.sock"
            with socket.socket(
                socket.AF_UNIX, socket.SOCK_STREAM
            ) as original, socket.socket(
                socket.AF_UNIX, socket.SOCK_STREAM
            ) as replacement:
                original.bind(str(socket_path))
                original_identity = (
                    socket_path.lstat().st_dev,
                    socket_path.lstat().st_ino,
                )
                socket_path.unlink()
                replacement.bind(str(socket_path))
                replacement_identity = (
                    socket_path.lstat().st_dev,
                    socket_path.lstat().st_ino,
                )
                RUNNER.remove_owned_socket(socket_path, original_identity)
                self.assertTrue(socket_path.exists())
                RUNNER.remove_owned_socket(socket_path, replacement_identity)
                self.assertFalse(socket_path.exists())

    def test_server_failure_is_not_masked_by_successful_qemu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "fail", qemu_wait_for_signal=True
            )
            self.assertIn(
                "workload: PASS",
                (root / "run/guest.log").read_text(encoding="utf-8"),
            )
            self.assert_fake_processes_reaped(root)
            self.assertFalse((root / "run/vfio-user.sock").exists())

        self.assertEqual(status, 1)
        self.assertIn("rocjitsu exited with status 23", diagnostics)

    def test_server_startup_failure_does_not_start_qemu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "startup_fail")
            self.assert_fake_process_reaped(root, "rocjitsu")
            self.assertFalse((root / "qemu.pid").exists())
            self.assertFalse((root / "run/vfio-user.sock").exists())

        self.assertEqual(status, 1)
        self.assertIn("closed its readiness channel", diagnostics)

    def test_partial_multi_gpu_readiness_cleans_socket_before_qemu(self) -> None:
        for behavior, message in (
            ("partial_ready", "reported readiness without creating"),
            ("partial_exit", "closed its readiness channel"),
        ):
            with self.subTest(
                behavior=behavior
            ), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                status, diagnostics = self.run_fake_guest(
                    root, behavior, socket_names=["gpu0.sock", "gpu1.sock"]
                )
                self.assertEqual(status, 1)
                self.assertIn(message, diagnostics)
                self.assert_fake_process_reaped(root, "rocjitsu")
                self.assertFalse((root / "qemu.pid").exists())
                self.assertFalse((root / "run/gpu0.sock").exists())
                self.assertFalse((root / "run/gpu1.sock").exists())

    def run_server_startup_timeout(self, behavior: str) -> str:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bound_marker = root / "rocjitsu.bound"
            real_wait_for_server_ready = RUNNER.wait_for_server_ready

            def wait_after_server_bound(
                paths: list[Path],
                process: subprocess.Popen[bytes],
                ready_fd: int,
                timeout: float,
            ) -> dict[Path, tuple[int, int]]:
                deadline = time.monotonic() + 5
                while not bound_marker.is_file():
                    self.assertIsNone(
                        process.poll(), "fake rocjitsu exited before binding its socket"
                    )
                    if time.monotonic() >= deadline:
                        self.fail("fake rocjitsu did not bind within 5 seconds")
                    time.sleep(0.01)
                return real_wait_for_server_ready(paths, process, ready_fd, timeout)

            with mock.patch.object(
                RUNNER,
                "wait_for_server_ready",
                side_effect=wait_after_server_bound,
            ):
                status, diagnostics = self.run_fake_guest(
                    root, behavior, startup_timeout=0.05
                )
            self.assertTrue(bound_marker.is_file())
            self.assert_fake_process_reaped(root, "rocjitsu")
            self.assertFalse((root / "qemu.pid").exists())
            self.assertFalse((root / "run/vfio-user.sock").exists())

        self.assertEqual(status, 1)
        self.assertIn("did not report readiness within 0.05 seconds", diagnostics)
        return diagnostics

    def test_server_startup_timeout_stops_server_without_starting_qemu(self) -> None:
        diagnostics = self.run_server_startup_timeout("stall")
        self.assertNotIn("killed it with SIGKILL", diagnostics)

    def test_server_startup_timeout_force_kills_unresponsive_server(self) -> None:
        with mock.patch.object(RUNNER, "SERVER_SHUTDOWN_GRACE_SECONDS", 0.05):
            diagnostics = self.run_server_startup_timeout("ignore_sigterm")
        self.assertIn("killed it with SIGKILL", diagnostics)

    def test_shutdown_timeout_fails_and_reaps_stalled_server_after_guest_passes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "hang_on_stop", extra_options=["--shutdown-timeout", "0.05"]
            )
            self.assertEqual(status, 1)
            self.assertIn("within 0.05 seconds after SIGTERM", diagnostics)
            self.assertIn("killed it with SIGKILL", diagnostics)
            self.assert_fake_processes_reaped(root)
            self.assertFalse((root / "run/vfio-user.sock").exists())

    def test_clean_server_exit_while_qemu_runs_is_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "exit_clean", qemu_wait_for_signal=True
            )
            self.assert_fake_processes_reaped(root)

        self.assertEqual(status, 1)
        self.assertIn("rocjitsu exited while QEMU was running (status 0)", diagnostics)

    def test_nonzero_qemu_exit_fails_and_reaps_both_processes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "clean", qemu_returncode=17)
            self.assert_fake_processes_reaped(root)

        self.assertEqual(status, 1)
        self.assertIn("QEMU exited with status 17", diagnostics)

    def test_missing_log_marker_fails_and_reaps_both_processes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "clean", qemu_output="workload finished"
            )
            self.assert_fake_processes_reaped(root)

        self.assertEqual(status, 1)
        self.assertIn("guest log is missing expected text", diagnostics)

    def test_guest_failure_is_preserved_when_server_cleanup_also_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "fail_on_stop", qemu_returncode=17
            )
            self.assert_fake_processes_reaped(root)

        self.assertEqual(status, 1)
        self.assertIn("QEMU exited with status 17", diagnostics)
        self.assertIn(
            "cleanup also failed: rocjitsu exited with status 23", diagnostics
        )

    def test_shutdown_timeout_allows_slow_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "SERVER_SHUTDOWN_GRACE_SECONDS", 0.05
        ):
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "slow_stop", extra_options=["--shutdown-timeout", "3"]
            )
            self.assertEqual(status, 0, diagnostics)
            self.assert_fake_processes_reaped(root)

    def test_missing_marker_and_server_failure_are_both_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "fail_on_stop", qemu_output="workload finished"
            )
            self.assertEqual(status, 1)
            self.assertIn("guest log is missing expected text", diagnostics)
            self.assertIn("rocjitsu exited with status 23", diagnostics)
            self.assert_fake_processes_reaped(root)

    def test_exited_server_does_not_skip_guest_log(self) -> None:
        run_qemu = RUNNER.run_qemu

        def finish_both(arguments, server, guest_log):
            status = run_qemu(arguments, server, guest_log)
            server.send_signal(signal.SIGTERM)
            self.assertEqual(server.wait(timeout=5), 0)
            return status

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "run_qemu", side_effect=finish_both
        ):
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(
                root, "clean", qemu_output="workload finished"
            )
            self.assertEqual(status, 1)
            self.assertIn("guest log is missing expected text", diagnostics)
            self.assert_fake_processes_reaped(root)

    def test_nonzero_server_shutdown_fails_after_qemu_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "fail_on_stop")
            self.assert_fake_processes_reaped(root)

        self.assertEqual(status, 1)
        self.assertIn("rocjitsu exited with status 23", diagnostics)

    @requires_libc_pidfd
    def test_guest_and_server_cleanup_without_python_pidfd_open(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, without_python_pidfd_open():
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "clean")
            self.assertEqual(status, 0, diagnostics)
            self.assert_fake_processes_reaped(root)

    def test_without_pidfd_bindings_observes_either_child_exit(self) -> None:
        for server_first in (False, True):
            with self.subTest(
                server_first=server_first
            ), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with without_python_pidfd_open(), mock.patch.object(
                    RUNNER.ctypes, "CDLL", return_value=object()
                ):
                    status, diagnostics = self.run_fake_guest(
                        root,
                        "exit_clean" if server_first else "clean",
                        qemu_wait_for_signal=server_first,
                    )
                self.assert_fake_processes_reaped(root)
                self.assertEqual(status, 1 if server_first else 0, diagnostics)
                if server_first:
                    self.assertIn("rocjitsu exited while QEMU was running", diagnostics)

    def test_clean_exit_of_both_children_before_shutdown_fails(self) -> None:
        run_qemu = RUNNER.run_qemu

        def race_server_exit(arguments, server, guest_log):
            status = run_qemu(arguments, server, guest_log)
            self.assertEqual(status, 0)
            # Make both successful exits visible to the caller before it
            # requests shutdown, independent of how long QEMU took to run.
            os.kill(server.pid, signal.SIGUSR1)
            self.assertEqual(server.wait(timeout=5), 0)
            return status

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(
                RUNNER, "open_pidfd", return_value=None
            ), mock.patch.object(RUNNER, "run_qemu", side_effect=race_server_exit):
                status, diagnostics = self.run_fake_guest(root, "exit_clean")
            self.assert_fake_processes_reaped(root)
            self.assertEqual(status, 1, diagnostics)
            self.assertIn("rocjitsu exited before shutdown (status 0)", diagnostics)

    def test_server_exit_seen_by_send_signal_fails_before_shutdown(self) -> None:
        real_send_signal = subprocess.Popen.send_signal

        def exit_before_internal_poll(server, signum):
            self.assertEqual(signum, signal.SIGTERM)
            os.kill(server.pid, signal.SIGUSR1)
            # Observe its exit without reaping. Popen's own poll must set the
            # cached returncode and skip sending SIGTERM to this process.
            os.waitid(os.P_PID, server.pid, os.WEXITED | os.WNOWAIT)
            real_send_signal(server, signum)
            self.assertEqual(server.returncode, 0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(
                subprocess.Popen, "send_signal", new=exit_before_internal_poll
            ):
                status, diagnostics = self.run_fake_guest(root, "exit_clean")
            self.assert_fake_processes_reaped(root)
            self.assertEqual(status, 1, diagnostics)
            self.assertIn("rocjitsu exited before shutdown (status 0)", diagnostics)

    def test_clean_server_shutdown_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            status, diagnostics = self.run_fake_guest(root, "clean")
            self.assertEqual(stat.S_IMODE((root / "run").stat().st_mode), 0o700)
            self.assert_fake_processes_reaped(root)
            self.assertFalse((root / "run/vfio-user.sock").exists())

        self.assertEqual(status, 0, diagnostics)

    def test_multi_gpu_reaps_server_before_guest_log_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original_check = RUNNER.check_guest_log

            def check_after_shutdown(
                path: Path, expected: list[str], rejected: list[str]
            ) -> None:
                self.assert_fake_processes_reaped(root)
                original_check(path, expected, rejected)

            with mock.patch.object(
                RUNNER, "check_guest_log", side_effect=check_after_shutdown
            ):
                status, diagnostics = self.run_fake_guest(
                    root, "clean", socket_names=["gpu0.sock", "gpu1.sock"]
                )
            self.assertEqual(status, 0, diagnostics)
            self.assert_fake_processes_reaped(root)

    def test_two_and_four_gpu_runs_preserve_socket_order_and_cleanup(self) -> None:
        for count in (2, 4):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                names = [f"gpu{ordinal}.sock" for ordinal in range(count)]
                status, diagnostics = self.run_fake_guest(
                    root, "clean", socket_names=names, node="node-0"
                )
                self.assertEqual(status, 0, diagnostics)
                self.assert_fake_processes_reaped(root)
                server_arguments = json.loads((root / "rocjitsu.argv.json").read_text())
                self.assertEqual(
                    server_arguments[:-2],
                    [
                        "--config",
                        str(root / "config.json"),
                        "--node",
                        "node-0",
                        *(
                            argument
                            for name in names
                            for argument in ("--vfio-socket", str(root / "run" / name))
                        ),
                    ],
                )
                self.assertEqual(server_arguments[-2], "--vfio-ready-fd")
                self.assertTrue(server_arguments[-1].isdigit())
                qemu_arguments = json.loads((root / "qemu.argv.json").read_text())
                devices = [
                    json.loads(qemu_arguments[index + 1])
                    for index, value in enumerate(qemu_arguments)
                    if value == "-device"
                ]
                self.assertEqual(len(devices), count)
                self.assertEqual(
                    [device["socket"]["path"] for device in devices],
                    [str(root / "run" / name) for name in names],
                )
                self.assertEqual(
                    [device["addr"] for device in devices],
                    [f"0x{ordinal + 4:x}" for ordinal in range(count)],
                )
                for name in names:
                    self.assertFalse((root / "run" / name).exists())

    def test_fake_qemu_receives_read_only_disk_and_max_tcg_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            disk = root / "packages, part 1.squashfs"
            write_file(disk, b"disk")
            status, diagnostics = self.run_fake_guest(
                root,
                "clean",
                socket_names=["gpu0.sock", "gpu1.sock"],
                extra_options=["--tcg-cpu", "max", "--read-only-disk", str(disk)],
            )
            self.assertEqual(status, 0, diagnostics)
            self.assert_fake_processes_reaped(root)
            args = json.loads((root / "qemu.argv.json").read_text())
            self.assertEqual(args[args.index("-cpu") + 1], "max,+hypervisor")
            drive = json.loads(args[args.index("-blockdev") + 1])
            self.assertEqual(drive["driver"], "raw")
            self.assertIs(drive["read-only"], True)
            self.assertEqual(
                drive["file"],
                {"driver": "file", "filename": str(disk.resolve()), "read-only": True},
            )
            devices = [
                json.loads(args[i + 1]) for i, a in enumerate(args) if a == "-device"
            ]
            self.assertEqual([dev["addr"] for dev in devices[:2]], ["0x4", "0x5"])
            self.assertEqual(devices[2]["driver"], "virtio-blk-pci")
            self.assertEqual(devices[2]["drive"], drive["node-name"])

    def test_tcg_cpu_does_not_change_kvm(self) -> None:
        args = RUNNER.build_qemu_arguments(
            Path("qemu"),
            Path("kernel"),
            Path("initrd"),
            [Path("socket")],
            "kvm",
            "4G",
            "",
            tcg_cpu="max",
        )
        self.assertEqual(args[args.index("-cpu") + 1], "host,+hypervisor")
        self.assertNotIn("-blockdev", args)

    def test_missing_disk_fails_before_probes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(
                RUNNER, "available_accelerators", side_effect=AssertionError("probed")
            ):
                status, diagnostics = self.run_fake_guest(
                    root,
                    "clean",
                    extra_options=["--read-only-disk", str(root / "missing")],
                )
            self.assertEqual(status, 1)
            self.assertIn("guest disk is not a file", diagnostics)
            self.assertFalse((root / "run").exists())

    def test_fake_qemu_receives_only_opted_in_socket_network_arguments(self) -> None:
        for mode in ("listen", "connect"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                status, diagnostics = self.run_fake_guest(
                    root,
                    "clean",
                    extra_options=[
                        f"--net-socket-{mode}",
                        "127.0.0.1:17000",
                        "--net-mac",
                        "02:00:00:00:00:01",
                    ],
                )
                self.assertEqual(status, 0, diagnostics)
                self.assert_fake_processes_reaped(root)
                qemu_arguments = json.loads((root / "qemu.argv.json").read_text())
                gpu = json.loads(qemu_arguments[qemu_arguments.index("-device") + 1])
                self.assertEqual(gpu["addr"], "0x4")
                self.assertEqual(gpu["id"], "rocjitsu-gpu-0")
                netdev_index = qemu_arguments.index("-netdev")
                self.assertEqual(
                    qemu_arguments[netdev_index + 1],
                    f"socket,id=rocjitsu-net0,{mode}=127.0.0.1:17000",
                )
                self.assertEqual(qemu_arguments[netdev_index + 2], "-device")
                nic = json.loads(qemu_arguments[netdev_index + 3])
                self.assertEqual(nic["driver"], "virtio-net-pci")
                self.assertEqual(nic["netdev"], "rocjitsu-net0")
                self.assertEqual(nic["mac"], "02:00:00:00:00:01")
                self.assertEqual(nic["bus"], "pcie.0")
                self.assertEqual(nic["addr"], "0x8")
                server_arguments = json.loads((root / "rocjitsu.argv.json").read_text())
                self.assertEqual(
                    server_arguments[:-2],
                    [
                        "--config",
                        str(root / "config.json"),
                        "--vfio-socket",
                        str(root / "run/vfio-user.sock"),
                    ],
                )
                self.assertEqual(server_arguments[-2], "--vfio-ready-fd")
                self.assertFalse((root / "run/vfio-user.sock").exists())

    def test_fifth_gpu_with_socket_network_fails_before_probes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(
                RUNNER, "available_accelerators", side_effect=AssertionError("probed")
            ):
                status, diagnostics = self.run_fake_guest(
                    root,
                    "clean",
                    socket_names=[f"gpu{ordinal}.sock" for ordinal in range(5)],
                    extra_options=[
                        "--net-socket-listen",
                        "127.0.0.1:17000",
                        "--net-mac",
                        "02:00:00:00:00:01",
                    ],
                )
            self.assertEqual(status, 1)
            self.assertIn("at most four VFIO-user devices", diagnostics)
            self.assertFalse((root / "run").exists())
            self.assertFalse((root / "qemu.pid").exists())
            self.assertFalse((root / "rocjitsu.pid").exists())

    def test_sigterm_cleans_up_blocked_children_and_owned_socket(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel = root / "vmlinuz"
            initramfs = root / "initramfs.gz"
            config = root / "config.json"
            qemu = root / "qemu"
            rocjitsu = root / "rocjitsu"
            write_file(kernel, b"kernel")
            write_file(initramfs, b"initramfs")
            write_file(config, b"{}\n")
            fake_qemu(qemu, wait_for_signal=True, notify_server=False)
            fake_server(rocjitsu, "clean")
            output = root / "run"

            with subprocess.Popen(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--kernel",
                    str(kernel),
                    "--initramfs",
                    str(initramfs),
                    "--qemu",
                    str(qemu),
                    "--rocjitsu",
                    str(rocjitsu),
                    "--config",
                    str(config),
                    "--output",
                    str(output),
                    "--accel",
                    "tcg",
                    "--expect-log",
                    "workload: PASS",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ) as launcher:
                try:
                    qemu_pid_file = root / "qemu.pid"
                    server_pid_file = root / "rocjitsu.pid"
                    deadline = time.monotonic() + 5
                    while not (qemu_pid_file.is_file() and server_pid_file.is_file()):
                        if time.monotonic() >= deadline:
                            self.fail("launcher did not start both children")
                        time.sleep(0.01)

                    qemu_pid = int(qemu_pid_file.read_text(encoding="utf-8"))
                    server_pid = int(server_pid_file.read_text(encoding="utf-8"))
                    launcher.send_signal(signal.SIGTERM)
                    _stdout, stderr = launcher.communicate(timeout=10)

                    self.assertEqual(launcher.returncode, 1, stderr)
                    self.assertIn("launcher received SIGTERM", stderr)
                    self.assert_process_gone(qemu_pid)
                    self.assert_process_gone(server_pid)
                    self.assertFalse((output / "vfio-user.sock").exists())
                finally:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(launcher.pid, signal.SIGKILL)

    def test_sigterm_in_server_spawn_window_reaps_server(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            status, diagnostics, reaped = self.run_spawn_window_interrupt(
                Path(temporary), "server"
            )

        self.assertEqual(status, 1, diagnostics)
        self.assertIn("launcher received SIGTERM", diagnostics)
        self.assertTrue(reaped, "rocjitsu escaped cleanup during its spawn window")

    def test_sigterm_in_qemu_spawn_window_reaps_qemu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            status, diagnostics, reaped = self.run_spawn_window_interrupt(
                Path(temporary), "qemu"
            )

        self.assertEqual(status, 1, diagnostics)
        self.assertIn("launcher received SIGTERM", diagnostics)
        self.assertTrue(reaped, "QEMU escaped cleanup during its spawn window")

    def test_sigterm_after_readiness_close_reaps_server_and_socket(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            status, diagnostics, socket_removed = self.run_readiness_close_interrupt(
                Path(temporary)
            )

        self.assertEqual(status, 1, diagnostics)
        self.assertIn("launcher received SIGTERM", diagnostics)
        self.assertNotIn("readiness cleanup also failed", diagnostics)
        self.assertTrue(socket_removed)

    def test_sigterm_at_qemu_cleanup_entry_reaps_both_children(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            status, diagnostics, socket_removed = self.run_cleanup_window_interrupt(
                Path(temporary), "qemu"
            )

        self.assertEqual(status, 1, diagnostics)
        self.assertIn("launcher received SIGTERM", diagnostics)
        self.assertTrue(socket_removed)

    def test_sigterm_at_server_cleanup_entry_reaps_server_and_socket(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            status, diagnostics, socket_removed = self.run_cleanup_window_interrupt(
                Path(temporary), "server"
            )

        self.assertEqual(status, 1, diagnostics)
        self.assertIn("QEMU exited with status 17", diagnostics)
        self.assertIn("launcher received SIGTERM", diagnostics)
        self.assertTrue(socket_removed)


if __name__ == "__main__":
    unittest.main()
