#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for amd-smi's interpreter re-exec fallback.

Distro packages install the amdsmi library for the system Python, but the
amd-smi executable keeps its ``#!/usr/bin/env python3`` shebang. When an
interpreter that shadows ``python3`` on PATH (mise, asdf, pyenv, virtualenvs)
runs the CLI, the library import fails; amdsmi_cli.py then searches for a
system interpreter that can import it and re-execs under the first match.

The helpers are tested by AST-extracting their def blocks from amdsmi_cli.py
into a bare namespace: importing amdsmi_cli as a module would run its
module-level CLI bootstrap (and sys.exit) on machines without the library,
including GPU-less CI. The orchestration (self-skip, stderr message, exit
code) is exercised end-to-end by running the real script as a subprocess.
"""

import ast
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _find_cli_script():
    """amdsmi_cli.py in the source tree or the installed layout.

    Source: <repo>/projects/amdsmi/amdsmi_cli/amdsmi_cli.py.
    Installed: <prefix>/share/amd_smi/tests/python_unittest/ is three levels
    below <prefix>/, which holds libexec/amdsmi_cli/amdsmi_cli.py.
    """
    for candidate in (
        PROJECT_ROOT / "amdsmi_cli" / "amdsmi_cli.py",
        PROJECT_ROOT.parents[0] / "libexec" / "amdsmi_cli" / "amdsmi_cli.py",
    ):
        if candidate.is_file():
            return candidate
    return None


CLI_PATH = _find_cli_script()

HELPERS = ("_imports_amdsmi", "_system_python_candidates")


def _load_helpers():
    """Exec only the helper def blocks from amdsmi_cli.py; no module body."""
    if CLI_PATH is None:
        raise unittest.SkipTest("amdsmi_cli.py not found in source or installed layout")
    tree = ast.parse(CLI_PATH.read_text(encoding="utf-8"))
    wanted = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in HELPERS
    ]
    found = {node.name for node in wanted}
    missing = set(HELPERS) - found
    if missing:
        raise unittest.SkipTest(f"{CLI_PATH.name} no longer defines {sorted(missing)}")
    module = ast.Module(body=cast(list, wanted), type_ignores=[])
    # Seed the module-level names the helpers reference (imports at the top
    # of amdsmi_cli.py; the helpers import glob/shutil/subprocess themselves).
    namespace = cast(dict, {"__name__": "amdsmi_cli_reexec_helpers", "os": os})
    exec(compile(module, str(CLI_PATH), "exec"), namespace)
    return namespace


class SystemPythonCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.helpers = _load_helpers()
        self._tmp = tempfile.TemporaryDirectory()
        self.bin = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _stub(self, name):
        path = self.bin / name
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_prefers_python3_then_versioned_newest_first(self):
        self._stub("python3")
        self._stub("python3.9")
        self._stub("python3.12")
        self._stub("python3.11")
        candidates = self.helpers["_system_python_candidates"](search_path=str(self.bin))
        self.assertEqual(
            candidates,
            [
                str(self.bin / "python3"),
                str(self.bin / "python3.12"),
                str(self.bin / "python3.11"),
                str(self.bin / "python3.9"),
            ],
        )

    def test_returns_empty_when_nothing_found(self):
        self.assertEqual(self.helpers["_system_python_candidates"](search_path=str(self.bin)), [])

    def test_does_not_duplicate_python3(self):
        # A versioned glob hit that resolves to the same file as python3 (e.g.
        # a symlink farm) must not be queued twice.
        self._stub("python3")
        (self.bin / "python3.11").symlink_to(self.bin / "python3")
        candidates = self.helpers["_system_python_candidates"](search_path=str(self.bin))
        self.assertEqual(candidates, [str(self.bin / "python3")])


class ImportsAmdsmiTest(unittest.TestCase):
    def setUp(self):
        self.helpers = _load_helpers()
        self._tmp = tempfile.TemporaryDirectory()
        self.bin = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _python(self, imports_amdsmi):
        # The helper probes with `python -c "import amdsmi"` and judges by
        # exit code, so a stub that ignores argv and exits 0 simulates an
        # interpreter that has the library; exit 1 simulates one without it.
        body = "sys.exit(0)" if imports_amdsmi else "sys.exit(1)"
        script = f"#!{sys.executable}\nimport sys\n{body}\n"
        name = "py-ok" if imports_amdsmi else "py-bad"
        path = self.bin / name
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_true_when_interpreter_imports_the_library(self):
        python = self._python(imports_amdsmi=True)
        self.assertTrue(self.helpers["_imports_amdsmi"](python))

    def test_false_when_import_fails(self):
        python = self._python(imports_amdsmi=False)
        self.assertFalse(self.helpers["_imports_amdsmi"](python))

    def test_false_when_interpreter_missing(self):
        self.assertFalse(self.helpers["_imports_amdsmi"](str(self.bin / "nonexistent")))


class ReexecOrchestrationTest(unittest.TestCase):
    """End-to-end: run the real CLI under an interpreter without the library."""

    def _run_cli(self, reexec_enabled):
        env = dict(os.environ)
        if not reexec_enabled:
            env["AMDSMI_NO_REEXEC"] = "1"
        return subprocess.run(
            [sys.executable, str(CLI_PATH), "list"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    # IMPORT_ERROR, the CLI's reserved exit code for a missing library
    # (AmdSmiExitCode.IMPORT_ERROR in amdsmi_cli_exceptions.py).
    IMPORT_ERROR = 193

    def test_fail_closed_reports_search_and_preserves_exit_code(self):
        # No system interpreter here can import amdsmi, so the search runs,
        # finds nothing worth re-execing under, reports it on stderr, and the
        # CLI still exits with IMPORT_ERROR through the original handler.
        proc = self._run_cli(reexec_enabled=True)
        self.assertEqual(proc.returncode, self.IMPORT_ERROR, proc.stderr)
        self.assertIn("no system Python interpreter found", proc.stderr)
        self.assertIn("import error", (proc.stdout + proc.stderr).lower())

    def test_no_reexec_flag_skips_the_search_entirely(self):
        # With the search disabled the CLI fails the same way it always has:
        # the raw import error, never the re-exec search message.
        proc = self._run_cli(reexec_enabled=False)
        self.assertEqual(proc.returncode, self.IMPORT_ERROR, proc.stderr)
        self.assertNotIn("no system Python interpreter found", proc.stderr)
        self.assertIn("import error", (proc.stdout + proc.stderr).lower())


if __name__ == "__main__":
    unittest.main()
