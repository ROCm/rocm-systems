#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise rocjitsu ps daemon discovery without starting a VM daemon."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import unittest


class PsCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("RJ_ROCJITSU"):
            raise unittest.SkipTest("RJ_ROCJITSU is not set")
        cls.cli = os.environ["RJ_ROCJITSU"]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rj-ps-cli-")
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

    def bind_daemon_socket(self, runtime_dir, cwd=None):
        previous_cwd = Path.cwd()
        if cwd is not None:
            os.chdir(cwd)
        try:
            runtime_dir.mkdir(parents=True, exist_ok=True)
            bound = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            bound.bind(str(runtime_dir / "daemon.sock"))
            bound.listen(8)
            self.sockets.append(bound)
        finally:
            if cwd is not None:
                os.chdir(previous_cwd)

    def run_ps(self, *args, cwd=None, env=None):
        return subprocess.run(
            [self.cli, "ps", *args],
            cwd=cwd,
            env=self.env if env is None else env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    def test_no_daemons_reports_runtime_directory(self):
        result = self.run_ps()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("No rocjitsu daemons found", result.stdout)
        self.assertIn(str(self.runtime), result.stdout)

    def test_text_lists_default_and_named_daemon_targets(self):
        self.bind_daemon_socket(self.runtime)
        self.bind_daemon_socket(self.runtime / "worker-a")
        self.bind_daemon_socket(self.runtime / "42")
        invocation = self.runtime / "invocations" / "12345"
        self.bind_daemon_socket(invocation)
        stale = self.runtime / "stale"
        stale.mkdir(parents=True)
        (stale / "daemon.sock").write_text("not a socket", encoding="utf-8")

        result = self.run_ps()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"(?m)^TARGET\s+STATE\s+PID\s+UID\s+GID")
        self.assertRegex(result.stdout, rf"(?m)^default\s+listening\s+.*{self.runtime}")
        self.assertRegex(
            result.stdout,
            rf"(?m)^42\s+listening\s+.*{self.runtime / '42'}",
        )
        self.assertRegex(
            result.stdout,
            rf"(?m)^worker-a\s+listening\s+.*{self.runtime / 'worker-a'}",
        )
        self.assertRegex(
            result.stdout,
            rf"(?m)^{re.escape(str(invocation))}\s+listening\s+.*{invocation}",
        )
        self.assertNotIn("stale", result.stdout)

    def test_json_lists_attach_targets_and_socket_paths(self):
        self.bind_daemon_socket(self.runtime)
        self.bind_daemon_socket(self.runtime / "worker-a")
        invocation = self.runtime / "invocations" / "12345"
        self.bind_daemon_socket(invocation)

        result = self.run_ps("--json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(
            [entry["target"] for entry in payload],
            ["default", "worker-a", str(invocation)],
        )

        by_target = {entry["target"]: entry for entry in payload}
        self.assertEqual(by_target["default"]["state"], "listening")
        self.assertEqual(by_target["default"]["runtime_dir"], str(self.runtime))
        self.assertEqual(
            by_target["default"]["socket"], str(self.runtime / "daemon.sock")
        )
        self.assertEqual(
            by_target["worker-a"]["runtime_dir"], str(self.runtime / "worker-a")
        )
        self.assertEqual(
            by_target["worker-a"]["socket"],
            str(self.runtime / "worker-a" / "daemon.sock"),
        )
        self.assertEqual(by_target[str(invocation)]["runtime_dir"], str(invocation))
        self.assertEqual(
            by_target[str(invocation)]["socket"],
            str(invocation / "daemon.sock"),
        )
        self.assertNotIn("invocations", by_target)
        for entry in payload:
            self.assertIn("pid", entry)
            self.assertIn("uid", entry)
            self.assertIn("gid", entry)

    def test_named_default_daemon_uses_runtime_path_target(self):
        self.bind_daemon_socket(self.runtime)
        named_default = self.runtime / "default"
        self.bind_daemon_socket(named_default)

        result = self.run_ps("--json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(
            [entry["target"] for entry in payload],
            ["default", str(named_default)],
        )
        self.assertEqual(payload[1]["runtime_dir"], str(named_default))
        self.assertEqual(payload[1]["socket"], str(named_default / "daemon.sock"))

    def test_relative_runtime_dir_is_used_for_socket_probe(self):
        deep = self.root / ("a" * 48) / ("b" * 48)
        deep.mkdir(parents=True)
        relative_runtime = Path("r")
        absolute_socket = deep / relative_runtime / "daemon.sock"
        self.assertGreaterEqual(len(str(absolute_socket)), 108)
        self.assertLess(len(str(relative_runtime / "daemon.sock")), 108)

        self.bind_daemon_socket(relative_runtime, cwd=deep)
        env = dict(self.env)
        env["ROCJITSU_RUNTIME_DIR"] = str(relative_runtime)

        result = self.run_ps("--json", cwd=deep, env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual([entry["target"] for entry in payload], ["default"])
        self.assertEqual(payload[0]["runtime_dir"], str(deep / relative_runtime))
        self.assertEqual(payload[0]["socket"], str(absolute_socket))

    def test_rejects_unknown_flag(self):
        result = self.run_ps("--bogus")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rocjitsu ps: unknown flag '--bogus'", result.stderr)


if __name__ == "__main__":
    unittest.main()
