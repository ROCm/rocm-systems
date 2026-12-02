#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise rocjitsu --attach target resolution without starting a daemon."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest


class AttachTargetCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("RJ_ROCJITSU"):
            raise unittest.SkipTest("RJ_ROCJITSU is not set")
        cls.cli = os.environ["RJ_ROCJITSU"]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rj-attach-cli-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runtime = self.root / "runtime"
        self.env = dict(os.environ)
        for key in (
            "LD_PRELOAD",
            "ROCJITSU_DAEMON_PID",
            "ROCJITSU_INVOCATION_DIR",
            "ROCJITSU_REQUIRE_SELECTED_DAEMON",
        ):
            self.env.pop(key, None)
        self.env["ROCJITSU_RUNTIME_DIR"] = str(self.runtime)
        self.sockets = []
        self.addCleanup(self.close_sockets)

    def close_sockets(self):
        for bound in self.sockets:
            bound.close()

    def bind_daemon_socket(self, runtime_dir):
        runtime_dir.mkdir(parents=True, exist_ok=True)
        bound = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bound.bind(str(runtime_dir / "daemon.sock"))
        bound.listen(1)
        self.sockets.append(bound)

    def run_attach(self, target, command=None):
        if command is None:
            command = [
                sys.executable,
                "-c",
                "import os; "
                "print(os.environ.get('ROCJITSU_INVOCATION_DIR', '')); "
                "print(os.environ.get('ROCJITSU_REQUIRE_SELECTED_DAEMON', ''))",
            ]
        return subprocess.run(
            [
                self.cli,
                "--attach",
                str(target),
                "--",
                *command,
            ],
            env=self.env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    def test_default_id_path_and_socket_targets(self):
        cases = [
            ("default", self.runtime, "default"),
            ("worker-a", self.runtime / "worker-a", "id"),
            ("9999999", self.runtime / "9999999", "numeric-id"),
            (self.root / "explicit", self.root / "explicit", "path"),
            (
                self.root / "explicit-socket" / "daemon.sock",
                self.root / "explicit-socket",
                "socket-path",
            ),
        ]
        for target, runtime_dir, label in cases:
            with self.subTest(label=label):
                self.bind_daemon_socket(runtime_dir)
                result = self.run_attach(target)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                lines = result.stdout.splitlines()
                self.assertEqual(lines, [str(runtime_dir), "1"])

    def test_explicit_attach_clears_inherited_daemon_pid(self):
        other_runtime = self.root / "other-daemon"
        self.bind_daemon_socket(other_runtime)
        self.env["ROCJITSU_DAEMON_PID"] = "4242"
        self.env["ROCJITSU_INVOCATION_DIR"] = str(self.root / "outer-daemon")
        self.env["ROCJITSU_REQUIRE_SELECTED_DAEMON"] = "1"
        result = self.run_attach(
            other_runtime,
            command=[
                sys.executable,
                "-c",
                "import os; "
                "print(os.environ.get('ROCJITSU_INVOCATION_DIR', '')); "
                "print(os.environ.get('ROCJITSU_REQUIRE_SELECTED_DAEMON', '')); "
                "print(os.environ.get('ROCJITSU_DAEMON_PID', '<unset>'))",
            ],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout.splitlines(), [str(other_runtime), "1", "<unset>"]
        )

    def test_nested_local_launch_resets_selected_daemon_requirement(self):
        self.bind_daemon_socket(self.runtime)
        result = self.run_attach(
            "default",
            [
                self.cli,
                "--profile",
                "mi350x",
                "--",
                sys.executable,
                "-c",
                "import os; "
                "fd = os.open('/dev/kfd', os.O_RDONLY); "
                "os.close(fd); "
                "print(os.environ.get('ROCJITSU_REQUIRE_SELECTED_DAEMON', '')); "
                "print(os.environ.get('ROCJITSU_DAEMON_PID', '<unset>'))",
            ],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["0", "<unset>"])

    def test_rejects_non_socket_target(self):
        runtime_dir = self.root / "not-a-socket"
        runtime_dir.mkdir()
        (runtime_dir / "daemon.sock").write_text("not a socket")
        result = self.run_attach(runtime_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no daemon socket", result.stderr)

    def test_local_launch_uses_reserved_invocation_directory(self):
        self.env["ROCJITSU_DAEMON_PID"] = "4242"
        read_fd, write_fd = os.pipe()
        child_pid = os.fork()
        if child_pid == 0:
            try:
                os.close(read_fd)
                runtime_dir = self.runtime / str(os.getpid())
                self.bind_daemon_socket(runtime_dir)
                os.dup2(write_fd, 1)
                os.close(write_fd)
                os.execve(
                    self.cli,
                    [
                        self.cli,
                        "--profile",
                        "mi350x",
                        "--",
                        sys.executable,
                        "-c",
                        "import os; "
                        "print(os.environ.get('ROCJITSU_INVOCATION_DIR', '')); "
                        "print(os.environ.get('ROCJITSU_DAEMON_PID', '<unset>'))",
                    ],
                    self.env,
                )
            except BaseException:
                os._exit(127)

        os.close(write_fd)
        with os.fdopen(read_fd, "r", encoding="utf-8") as pipe:
            output = pipe.read()
        _, status = os.waitpid(child_pid, 0)
        self.assertTrue(os.WIFEXITED(status), output)
        self.assertEqual(os.WEXITSTATUS(status), 0, output)
        self.assertEqual(
            output.splitlines(),
            [str(self.runtime / "invocations" / str(child_pid)), "<unset>"],
        )
        self.assertTrue((self.runtime / str(child_pid) / "daemon.sock").exists())


if __name__ == "__main__":
    unittest.main()
