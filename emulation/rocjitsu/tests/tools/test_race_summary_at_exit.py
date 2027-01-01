#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check that the race plugin's summary reaches the launcher's output at process exit."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

# Open the emulated device and exit normally, either after closing it or with it still open,
# as a runtime that skips device teardown at exit does.
PROGRAM = """
import os, sys
fd = os.open('/dev/kfd', os.O_RDWR | os.O_CLOEXEC)
if sys.argv[1] == 'close':
    os.close(fd)
print('opened /dev/kfd', flush=True)
"""
SUMMARY = "ROCJITSU RACE DETECTION SUMMARY"


class RaceSummaryAtExitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("RJ_ROCJITSU"):
            raise unittest.SkipTest("RJ_ROCJITSU is not set")
        cls.cli = os.environ["RJ_ROCJITSU"]
        cls.template = Path(os.environ["RJ_SIM_CONFIG"])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rj-race-summary-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        config = json.loads(self.template.read_text())
        config.update(
            wait_checking="on", require_all_plugins=True, plugins={"race": {}}
        )
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(config, indent=2) + "\n")
        self.env = dict(os.environ)
        for key in ("LD_PRELOAD", "ROCJITSU_INVOCATION_DIR", "ROCJITSU_SOCKET_PATH"):
            self.env.pop(key, None)
        self.env["ROCJITSU_RUNTIME_DIR"] = str(self.root / "runtime")

    def run_program(self, mode):
        result = subprocess.run(
            [
                self.cli,
                "--config",
                str(self.config),
                "--",
                sys.executable,
                "-c",
                PROGRAM,
                mode,
            ],
            env=self.env,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("opened /dev/kfd", output)
        return output

    def test_summary_once_after_closing_the_device(self):
        output = self.run_program("close")
        self.assertEqual(output.count(SUMMARY), 1, output)
        self.assertIn("No races detected.", output)

    def test_summary_once_when_the_device_stays_open_at_exit(self):
        output = self.run_program("keep")
        self.assertEqual(output.count(SUMMARY), 1, output)
        self.assertIn("No races detected.", output)


if __name__ == "__main__":
    unittest.main()
