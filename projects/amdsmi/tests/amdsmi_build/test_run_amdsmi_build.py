# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the pure helpers in run_amdsmi_build.py.

These tests deliberately avoid anything that requires root, a build env, or
network access -- they cover argument parsing, /etc/os-release detection,
package-manager/format inference, package globbing, the Clang compiler
check, the wheel build command and the summarize step.

Run with:  python3 -m unittest discover -s projects/amdsmi/tests/amdsmi_build
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import textwrap
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _load_module():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("run_amdsmi_build", here / "run_amdsmi_build.py")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec: @dataclass resolves its module via sys.modules on
    # Python 3.12+, so a module loaded outside sys.modules fails to import.
    sys.modules[spec.name] = mod
    # Bootstrap is a no-op on Python 3.7+ which the test env always satisfies.
    spec.loader.exec_module(mod)
    return mod


rab = _load_module()


def _make_osr(tmp: Path, body: str) -> Path:
    path = tmp / "os-release"
    path.write_text(textwrap.dedent(body).lstrip("\n"), encoding="utf-8")
    return path


class DetectOsProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.addCleanup(self.tmpdir.cleanup)

    def test_missing_file_returns_empty(self):
        self.assertEqual(rab.detect_os_profile(self.tmp / "nope"), {})

    def test_ubuntu22(self):
        osr = _make_osr(
            self.tmp,
            """
            ID=ubuntu
            VERSION_ID="22.04"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["package_manager"], "apt")
        self.assertEqual(prof["package_format"], "deb")
        self.assertEqual(prof["os_label"], "Ubuntu22")
        self.assertFalse(prof["qa_rpaths"])

    def test_debian13(self):
        osr = _make_osr(
            self.tmp,
            """
            ID=debian
            VERSION_ID="13"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["os_label"], "Debian13")
        self.assertEqual(prof["package_manager"], "apt")
        self.assertEqual(prof["package_format"], "deb")

    def test_rhel10_sets_qa_rpaths(self):
        osr = _make_osr(
            self.tmp,
            """
            ID="rhel"
            VERSION_ID="10.0"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["os_label"], "RHEL10")
        self.assertTrue(prof["qa_rpaths"])

    def test_almalinux8_sets_qa_rpaths(self):
        osr = _make_osr(
            self.tmp,
            """
            ID=almalinux
            VERSION_ID="8.10"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["os_label"], "AlmaLinux8")
        self.assertTrue(prof["qa_rpaths"])

    def test_azurelinux3_sets_quirks(self):
        osr = _make_osr(
            self.tmp,
            """
            ID=azurelinux
            VERSION_ID="3.0"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["os_label"], "AzureLinux3")
        self.assertTrue(prof["skip_setuptools_upgrade"])
        self.assertTrue(prof["install_more_itertools"])
        self.assertEqual(prof["package_manager"], "dnf")

    def test_sles_family(self):
        osr = _make_osr(
            self.tmp,
            """
            ID="sles"
            VERSION_ID="15.5"
            ID_LIKE="suse"
            """,
        )
        prof = rab.detect_os_profile(osr)
        self.assertEqual(prof["package_manager"], "zypper")
        self.assertEqual(prof["package_format"], "rpm")
        self.assertEqual(prof["os_label"], "SLES")


class DetectPackageMgrTests(unittest.TestCase):
    def test_explicit_passthrough(self):
        self.assertEqual(rab.detect_package_manager("apt"), "apt")
        self.assertEqual(rab.detect_package_manager("dnf"), "dnf")
        self.assertEqual(rab.detect_package_manager("zypper"), "zypper")

    def test_format_inference(self):
        self.assertEqual(rab.detect_package_format("apt", None), "deb")
        self.assertEqual(rab.detect_package_format("dnf", None), "rpm")
        self.assertEqual(rab.detect_package_format("zypper", None), "rpm")
        # explicit override wins
        self.assertEqual(rab.detect_package_format("apt", "rpm"), "rpm")

    def test_unsupported_manager_raises(self):
        with self.assertRaises(ValueError):
            rab.detect_package_format("xbps", None)


class PackageGlobTests(unittest.TestCase):
    def test_deb_glob(self):
        self.assertEqual(rab.package_glob("deb"), "amd-smi-lib*99999-local_amd64.deb")

    def test_rpm_glob(self):
        self.assertEqual(rab.package_glob("rpm"), "amd-smi-lib-*99999-local*.rpm")


class LocatePackageTests(unittest.TestCase):
    def test_prefers_main_over_tests(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td)
            main_pkg = build / "amd-smi-lib_99999-local_amd64.deb"
            tests_pkg = build / "amd-smi-lib-tests_99999-local_amd64.deb"
            main_pkg.write_bytes(b"")
            tests_pkg.write_bytes(b"")
            picked = rab.locate_package(build, "deb")
            self.assertEqual(picked.name, "amd-smi-lib_99999-local_amd64.deb")

    def test_raises_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                rab.locate_package(Path(td), "deb")


def _write_tool(directory: Path, name: str, body: str = "exit 0") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tool = directory / name
    tool.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    tool.chmod(0o755)


class ClangToolchainPresentTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.bin = Path(self.tmpdir.name) / "bin"
        self.bin.mkdir()

    def _present(self, **extra_env) -> bool:
        env = {k: v for k, v in os.environ.items() if k not in ("CC", "CXX")}
        env["PATH"] = str(self.bin)
        env.update(extra_env)
        with mock.patch.dict(os.environ, env, clear=True):
            return rab.clang_toolchain_present()

    def test_amdclang_on_path_alone_is_not_enough(self):
        # CMake looks for amdclang only under ROCm's LLVM, so even a working
        # amdclang++ on PATH does not count (the CI images carry ccache links
        # by that name).
        _write_tool(self.bin, "amdclang++")
        _write_tool(self.bin, "amdclang")
        self.assertFalse(self._present())

    def test_system_clang_pair_is_present(self):
        _write_tool(self.bin, "clang++")
        _write_tool(self.bin, "clang")
        self.assertTrue(self._present())

    def test_clang_without_c_driver_is_missing(self):
        _write_tool(self.bin, "clang++")
        self.assertFalse(self._present())

    def test_clang_pair_that_does_not_run_is_missing(self):
        _write_tool(self.bin, "clang++", "exit 1")
        _write_tool(self.bin, "clang", "exit 1")
        self.assertFalse(self._present())

    def test_hipconfig_without_a_path_searches_path(self):
        _write_tool(self.bin, "hipconfig", "true")
        _write_tool(self.bin, "clang++")
        _write_tool(self.bin, "clang")
        self.assertTrue(self._present())

    def test_cc_cxx_from_environment_skip_the_search(self):
        self.assertTrue(self._present(CC="gcc", CXX="g++"))

    def test_hipconfig_path_that_is_not_a_directory_searches_path(self):
        # A stale HIP_PATH makes hipconfig print a directory that is gone.
        _write_tool(self.bin, "clang++")
        _write_tool(self.bin, "clang")
        a_file = Path(self.tmpdir.name) / "file"
        a_file.write_text("", encoding="utf-8")
        for path in (Path(self.tmpdir.name) / "gone", a_file):
            with self.subTest(path=path):
                _write_tool(self.bin, "hipconfig", f"echo {path}")
                self.assertTrue(self._present())

    def test_rocm_install_searches_only_rocm_llvm(self):
        rocm = Path(self.tmpdir.name) / "rocm"
        rocm.mkdir()
        _write_tool(self.bin, "hipconfig", f"echo {rocm}")
        _write_tool(self.bin, "clang++")
        _write_tool(self.bin, "clang")
        self.assertFalse(self._present())
        llvm_bin = rocm / "lib" / "llvm" / "bin"
        _write_tool(llvm_bin, "amdclang++", "exit 1")
        _write_tool(llvm_bin, "amdclang", "exit 1")
        self.assertFalse(self._present())
        _write_tool(llvm_bin, "clang++")
        _write_tool(llvm_bin, "clang")
        self.assertTrue(self._present())
        _write_tool(llvm_bin, "amdclang++")
        _write_tool(llvm_bin, "amdclang")
        self.assertTrue(self._present())


class InstallClangTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.bin = Path(self.tmpdir.name) / "bin"
        self.bin.mkdir()
        self.cfg = types.SimpleNamespace(
            package_manager="apt", refresh_apt=False, retries=1, log_dir=Path(self.tmpdir.name)
        )

    def _install(self) -> mock.MagicMock:
        env = {k: v for k, v in os.environ.items() if k not in ("CC", "CXX")}
        env["PATH"] = str(self.bin)
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(rab, "run_command") as run_command:
                rab.install_clang(self.cfg)
        return run_command

    def test_installs_distro_clang_when_none_works(self):
        _write_tool(self.bin, "amdclang++", "exit 1")
        _write_tool(self.bin, "amdclang", "exit 1")
        run_command = self._install()
        run_command.assert_called_once()
        self.assertEqual(
            run_command.call_args[0][0],
            ["apt-get", "install", "-y", "--no-install-recommends", "clang"],
        )

    def test_dnf_installs_clang_with_the_shared_prefix(self):
        self.cfg.package_manager = "dnf"
        run_command = self._install()
        run_command.assert_called_once()
        self.assertEqual(
            run_command.call_args[0][0],
            ["dnf", "install", "-y", "--setopt=skip_if_unavailable=True", "clang"],
        )

    def test_skips_install_when_rocm_lacks_llvm(self):
        # CMake searches only ROCm's LLVM once hipconfig finds ROCm.
        (Path(self.tmpdir.name) / "rocm").mkdir()
        _write_tool(self.bin, "hipconfig", f"echo {self.tmpdir.name}/rocm")
        self._install().assert_not_called()

    def test_installs_clang_when_hipconfig_path_is_not_a_directory(self):
        _write_tool(self.bin, "hipconfig", f"echo {self.tmpdir.name}/gone")
        self._install().assert_called_once()


class CheckHardeningFlagsTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.build = Path(self.tmpdir.name)

    def _check(self, entries=None) -> str:
        """Run the check; return its log, or raise what it raises."""
        if entries is not None:
            database = self.build / "compile_commands.json"
            database.write_text(json.dumps(entries), encoding="utf-8")
        try:
            rab.check_hardening_flags(self.build, self.build / "logs")
        finally:
            log = self.build / "logs" / "check-hardening-flags.log"
            self.log = log.read_text(encoding="utf-8") if log.exists() else ""
        return self.log

    def _entries(self, command):
        return [
            {"file": "/src/projects/amdsmi/src/amd_smi/amd_smi_utils.cc", "command": "c++ -c"},
            {"file": "/src/projects/amdsmi/src/amd_smi/amd_smi.cc", "command": command},
        ]

    def test_passes_with_the_stack_protector(self):
        log = self._check(self._entries("g++ -O2 -fstack-protector-all -Wcast-align -c x.cc"))
        self.assertTrue(log.startswith("OK"))

    def test_fails_without_it(self):
        # What GCC builds compiled with while each flag had its own export, plus
        # the weaker -fstack-protector-strong that distro flags often add.
        with self.assertRaises(rab.CommandError):
            self._check(
                self._entries("g++ -fstack-protector-strong -Werror=stringop-overflow -c x.cc")
            )
        self.assertIn("no -fstack-protector-all", self.log)

    def test_fails_without_amd_smi_cc_or_a_compile_database(self):
        with self.assertRaises(rab.CommandError):
            self._check()
        self.assertIn("cannot read", self.log)
        with self.assertRaises(rab.CommandError):
            self._check([])
        self.assertIn("no entry for src/amd_smi/amd_smi.cc", self.log)

    def test_reads_the_arguments_form(self):
        entry = {
            "file": "/src/src/amd_smi/amd_smi.cc",
            "arguments": ["c++", "-fstack-protector-all"],
        }
        self.assertTrue(self._check([entry]).startswith("OK"))


class SummarizeTests(unittest.TestCase):
    def test_pass_case(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "build_result.txt").write_text("BUILD PASSED\n")
            (results / "install_result.txt").write_text("INSTALL PASSED\n")
            n = rab.summarize_results(results, "TestOS", None)
        self.assertEqual(n, 0)

    def test_fail_case_counts(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "build_result.txt").write_text("BUILD FAILED: cmake exited 1\n")
            (results / "amdsmi_tests.log").write_text("[  FAILED  ] one\n[  FAILED  ] two\n")
            (results / "amd-smi_version.log").write_text("Traceback (most recent call last):\n")
            (results / "integration_test_output.txt").write_text("FAIL: test_a\n")
            summary = results / "summary.md"
            n = rab.summarize_results(results, "TestOS", summary)
            self.assertGreater(n, 0)
            self.assertIn(":x: CI Failed", summary.read_text())

    def test_command_failure_fails_the_summary(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "amd-smi_list.log").write_text("...\nError code: 2\n")
            summary = results / "summary.md"
            n = rab.summarize_results(results, "TestOS", summary)
            self.assertEqual(n, 1)
            self.assertIn("Command Tests (1)", summary.read_text())

    def test_wrapped_status_code_is_not_a_command_failure(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "amd-smi_xgmi.log").write_text("Error code:\n\t2 | not supported\n")
            self.assertEqual(rab.summarize_results(results, "TestOS", None), 0)

    def test_exit_code_line_fails_a_suite_without_failed_tests(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "amdsmi_tests.log").write_text("[ RUN      ] A.B\nExit code: 139\n")
            (results / "cli_test_output.txt").write_text("Ran 3 tests\nExit code: 1\n")
            (results / "amd_smi_nodrm_ex.log").write_text("no device\nExit code: 1\n")
            summary = results / "summary.md"
            n = rab.summarize_results(results, "TestOS", summary)
            text = summary.read_text()
            self.assertEqual(n, 3)
            self.assertIn("AMDSMI Tests (exit 139)", text)
            self.assertIn("cli test (exit 1)", text)
            self.assertIn("Example amd_smi_nodrm_ex", text)

    def test_nic_suite_exit_code_fails_the_summary(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "test_nic_vpd_suite.log").write_text("20 tests run, 0 failed\n")
            (results / "test_nic_stats_suite.log").write_text(
                "175 tests run, 1 failed\nExit code: 1\n"
            )
            summary = results / "summary.md"
            n = rab.summarize_results(results, "TestOS", summary)
            text = summary.read_text()
            self.assertEqual(n, 1)
            self.assertIn("test_nic_stats_suite (exit 1)", text)
            self.assertNotIn("test_nic_vpd_suite", text)

    def test_cli_test_failures_are_counted(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / "cli_test_output.txt").write_text("FAIL: test_command\n")
            self.assertEqual(rab.summarize_results(results, "TestOS", None), 1)

    def test_suite_output_cannot_hide_the_exit_code_line(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            log = "Exit code: 0\nRan 3 tests\n\nExit code: 1\n"
            (results / "unit_test_output.txt").write_text(log)
            summary = results / "summary.md"
            self.assertEqual(rab.summarize_results(results, "TestOS", summary), 1)
            self.assertIn("unit test (exit 1)", summary.read_text())

    def test_a_huge_log_gives_a_short_summary_that_keeps_the_failures(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            noise = "".join(f"[       OK ] Suite.Test{i} (1 ms)\n" for i in range(200000))
            failed = "[  FAILED  ] Suite.Broken (5 ms)\n"
            (results / "amdsmi_tests.log").write_text(
                noise + failed + "[  FAILED  ] 1 test\nExit code: 1\n"
            )
            (results / "build_result.txt").write_text(
                "BUILD FAILED: make exited 2\n" + "x" * 3_000_000 + "\nlast error\n"
            )
            summary = results / "summary.md"
            n = rab.summarize_results(results, "TestOS", summary)
            text = summary.read_text()
            self.assertEqual(n, 2)
            self.assertLess(len(text), 100_000)
            self.assertIn("Suite.Broken", text)
            self.assertIn("last error", text)
            self.assertIn("BUILD FAILED: make exited 2", text)
            self.assertIn("lines not shown", text)

    def test_excerpt_of_a_short_log_is_the_whole_log(self):
        self.assertEqual(rab._excerpt("a\nb\nc"), "```\na\nb\nc\n```")

    def test_gtest_assertion_above_a_failed_line_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            noise = "".join(f"[       OK ] Suite.Test{i} (1 ms)\n" for i in range(500))
            failure = (
                "src/foo_test.cc:123: Failure\n"
                "Expected equality of these values:\n"
                "  GetValue()\n"
                "    Which is: 1\n"
                "  2\n"
                "[  FAILED  ] Suite.Broken (3 ms)\n"
            )
            (results / "amdsmi_tests.log").write_text(noise + failure + noise + "Exit code: 1\n")
            summary = results / "summary.md"
            rab.summarize_results(results, "TestOS", summary)
            text = summary.read_text()
            self.assertIn("src/foo_test.cc:123: Failure", text)
            self.assertIn("Which is: 1", text)
            self.assertIn("[  FAILED  ] Suite.Broken", text)
            self.assertNotIn("Suite.Test3 ", text)

    def test_unittest_traceback_under_a_fail_line_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            sep = "=" * 70 + "\n"
            dash = "-" * 70 + "\n"
            first = (
                sep
                + "FAIL: test_a (mod.Case.test_a)\n"
                + dash
                + "Traceback (most recent call last):\n"
                + '  File "tests/test_mod.py", line 9, in test_a\n'
                + "    self.assertEqual(1, 2)\n"
                + "AssertionError: 1 != 2\n\n"
            )
            # A deep traceback pushes the first failure out of the last 40 lines.
            deep = "".join(
                f'  File "lib/deep.py", line {n}, in f{n}\n    f{n + 1}()\n' for n in range(30)
            )
            second = (
                sep
                + "ERROR: test_b (mod.Case.test_b)\n"
                + dash
                + "Traceback (most recent call last):\n"
                + deep
                + "RecursionError: maximum depth\n\n"
            )
            progress = "".join(f"test_{i} ... ok\n" for i in range(300))
            (results / "integration_test_output.txt").write_text(
                progress
                + first
                + second
                + "Ran 300 tests\n\nFAILED (failures=1, errors=1)\nExit code: 1\n"
            )
            summary = results / "summary.md"
            rab.summarize_results(results, "TestOS", summary)
            text = summary.read_text()
            self.assertIn('File "tests/test_mod.py", line 9, in test_a', text)
            self.assertIn("AssertionError: 1 != 2", text)
            self.assertIn("RecursionError: maximum depth", text)
            self.assertNotIn("test_3 ... ok", text)

    def test_context_stays_within_the_size_budget(self):
        block = "".join(f"detail line {k} " + "x" * 300 + "\n" for k in range(6))
        log = "".join(block + f"[  FAILED  ] Suite.Test{i}\n" for i in range(100))
        excerpt = rab._excerpt(log, re.compile(r"\[  FAILED  \]"), before=6)
        self.assertLess(len(excerpt), rab.SUMMARY_MAX_CHARS + 2_000)
        self.assertIn("[  FAILED  ] Suite.Test0", excerpt)
        self.assertIn("detail line 5", excerpt)

    def test_a_spent_budget_trims_the_far_context_of_every_failure(self):
        log = "".join(
            "".join(f"detail {i}.{k} " + "x" * 300 + "\n" for k in range(6))
            + f"[  FAILED  ] Suite.Test{i}\n"
            for i in range(100)
        )
        excerpt = rab._excerpt(log, re.compile(r"\[  FAILED  \]"), before=6)
        # The line next to the failure is kept for the first failures, the farthest is not.
        self.assertIn("detail 0.5 ", excerpt)
        self.assertIn("detail 10.5 ", excerpt)
        self.assertNotIn("detail 0.0 ", excerpt)

    def test_the_number_of_failing_lines_shown_is_capped(self):
        log = "".join(f"[  FAILED  ] Suite.Test{i}\n" for i in range(500))
        excerpt = rab._excerpt(log, re.compile(r"\[  FAILED  \]"))
        self.assertLessEqual(
            excerpt.count("[  FAILED  ]"), rab.SUMMARY_MAX_MATCHES + rab.SUMMARY_TAIL_LINES
        )
        self.assertIn("lines not shown", excerpt)

    def test_a_pattern_with_no_context_shows_only_the_matching_line(self):
        log = "".join(f"noise {i}\n" for i in range(100)) + "FAIL: x\n"
        log += "".join(f"after {i}\n" for i in range(100))
        excerpt = rab._excerpt(log, re.compile("FAIL:"), before=0, after=0)
        self.assertIn("FAIL: x", excerpt)
        self.assertNotIn("noise 99", excerpt)
        self.assertNotIn("after 0\n", excerpt)

    def _summary_text(self, name, content):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            (results / name).write_text(content)
            summary = results / "summary.md"
            rab.summarize_results(results, "TestOS", summary)
            return summary.read_text()

    def test_nic_failing_check_early_in_a_long_suite_is_kept(self):
        checks = "".join(f"  PASS: check {i}\n" for i in range(177))
        checks = checks.replace("  PASS: check 50\n", "  FAIL: check 50 - bad value\n")
        text = self._summary_text(
            "test_nic_stats_suite.log", checks + "\n177 tests run, 1 failed\nExit code: 1\n"
        )
        self.assertIn("FAIL: check 50 - bad value", text)
        self.assertNotIn("PASS: check 60", text)

    def test_nic_crash_without_a_failing_check_shows_the_tail(self):
        text = self._summary_text(
            "test_nic_stats_suite.log", "  PASS: check 1\nsegmentation fault\nExit code: 139\n"
        )
        self.assertIn("segmentation fault", text)

    def test_stage_failure_keeps_its_headline_and_last_error(self):
        steps = "".join(f"step {i}\n" for i in range(100))
        text = self._summary_text(
            "build_result.txt", "BUILD FAILED: make exited 2\n" + steps + "last error\n"
        )
        self.assertIn("BUILD FAILED: make exited 2", text)
        self.assertIn("last error", text)
        self.assertNotIn("step 50\n", text)

    def test_example_crash_keeps_three_lines_each_side(self):
        pre = "".join(f"pre {i}\n" for i in range(100))
        post = "".join(f"post {i}\n" for i in range(100))
        text = self._summary_text("amd_smi_drm_ex.log", pre + "SIGSEGV\n" + post)
        self.assertIn("pre 97\n", text)
        self.assertNotIn("pre 96\n", text)
        self.assertIn("post 2\n", text)
        self.assertNotIn("post 3\n", text)

    def test_python_failure_keeps_twelve_lines_after_and_none_before(self):
        pre = "".join(f"pre {i}\n" for i in range(100))
        post = "".join(f"post {i}\n" for i in range(100))
        text = self._summary_text("unit_test_output.txt", pre + "FAIL: test_a\n" + post)
        self.assertIn("post 11\n", text)
        self.assertNotIn("post 12\n", text)
        self.assertNotIn("pre 99\n", text)

    def test_a_line_that_does_not_fit_ends_the_context(self):
        log = "noise\n" * 10 + "MATCH\n" + "B" * 60 + "\nc\n" + "noise\n" * 50
        with mock.patch.object(rab, "SUMMARY_TAIL_LINES", 1), mock.patch.object(
            rab, "SUMMARY_MAX_CHARS", 50
        ):
            excerpt = rab._excerpt(log, re.compile("MATCH"), after=3)
        self.assertIn("MATCH", excerpt)
        self.assertNotIn("\nc\n", excerpt)

    def test_a_line_that_does_not_fit_stops_all_further_context(self):
        log = (
            "n0\nn1\n"
            + "L" * 60
            + "\nMATCH1\nafter-1-m1\nafter-2-m1\n"
            + "filler\n" * 5
            + "before-2-m2\nbefore-1-m2\nMATCH2\nafter-1-m2\nafter-2-m2\n"
            + "filler\n" * 50
            + "end\n"
        )
        with mock.patch.object(rab, "SUMMARY_TAIL_LINES", 1), mock.patch.object(
            rab, "SUMMARY_MAX_CHARS", 50
        ):
            excerpt = rab._excerpt(log, re.compile("MATCH"), before=2, after=2)
        self.assertIn("MATCH1", excerpt)
        self.assertIn("MATCH2", excerpt)
        for line in ("n1", "after-1-m1", "after-2-m1", "before-1-m2", "before-2-m2", "after-1-m2"):
            self.assertNotIn(line, excerpt)

    def test_gtest_failure_keeps_exactly_six_lines_above_it(self):
        pre = "".join(f"pre {i}\n" for i in range(10))
        post = "".join(f"post {i}\n" for i in range(100))
        log = pre + "[  FAILED  ] Suite.A\n" + post + "Exit code: 1\n"
        text = self._summary_text("amdsmi_tests.log", log)
        self.assertIn("pre 4\n", text)
        self.assertNotIn("pre 3\n", text)
        self.assertNotIn("post 0\n", text)

    def test_nic_failing_check_keeps_its_detail_lines(self):
        checks = "".join(f"  PASS: check {i}\n" for i in range(177))
        failing = "  FAIL: check 50\n" + "".join(f"    detail {c}\n" for c in "abcd")
        checks = checks.replace("  PASS: check 50\n", failing)
        text = self._summary_text(
            "test_nic_log_suite.log", checks + "\n177 tests run, 1 failed\nExit code: 1\n"
        )
        self.assertIn("detail c", text)
        self.assertNotIn("detail d", text)


class VerifyModeTests(unittest.TestCase):
    PROJECT_DIR = Path(__file__).resolve().parents[2]

    def _parse(self, *extra):
        argv = [
            "run_amdsmi_build.py",
            "--project-dir",
            str(self.PROJECT_DIR),
            "--package-manager",
            "apt",
            "--package-format",
            "deb",
            "--no-autodetect",
            *extra,
        ]
        with mock.patch.object(sys, "argv", argv):
            return rab.parse_args()

    def test_mode_defaults_to_auto(self):
        self.assertEqual(self._parse().verify_mode, "auto")

    def test_mode_can_be_chosen(self):
        self.assertEqual(self._parse("--verify-mode", "full").verify_mode, "full")
        self.assertEqual(self._parse("--verify-mode", "no-gpu").verify_mode, "no-gpu")

    def test_the_old_skip_verify_flag_is_gone(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            self._parse("--skip-verify")
        self.assertEqual(ctx.exception.code, 2)

    def _install(
        self,
        mode,
        ldd_output="libc.so.6 => /lib/libc.so.6\n",
        lib_dir="lib",
        lib_name="libamd_smi.so",
        shebang="#!/usr/bin/env python3",
        exit_codes=None,
        which=None,
        package_manager="apt",
    ):
        """Run install_package with the commands recorded, not run, and with the
        /opt/rocm and /usr paths pointed at a temp tree that holds a fake amd-smi and
        a library (lib_name in lib_dir; None for no library), so the symlink step runs
        for real inside the temp tree. Returns the recorded commands, the rooted amd-smi
        path and whether it was linked. self.mode is the mode install_package returned."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def rooted(path):
                return root / "fs" / str(path).lstrip("/")

            rocm_binary = rooted("/opt/rocm/bin/amd-smi")
            rocm_binary.parent.mkdir(parents=True)
            rocm_binary.write_text(shebang + "\n")
            if lib_name:
                lib = rooted(f"/opt/rocm/{lib_dir}/{lib_name}")
                lib.parent.mkdir(parents=True)
                lib.write_text("")
            interpreter = shebang[2:].split()[0]
            if interpreter.startswith("/") and not interpreter.endswith("/env"):
                rooted(interpreter).parent.mkdir(parents=True, exist_ok=True)
                rooted(interpreter).write_text("")
            package_file = (
                "amd-smi-lib_1.0_amd64.deb" if package_manager == "apt" else "amd-smi-lib-1.0.rpm"
            )
            cfg = SimpleNamespace(
                package_manager=package_manager,
                refresh_apt=False,
                retries=1,
                log_dir=root / "logs",
                verify_mode=mode,
            )
            commands = []

            def fake_run(cmd, name, **_kwargs):
                commands.append([str(part) for part in cmd])
                log = root / f"{len(commands)}.log"
                log.write_text(ldd_output if cmd[0] == "ldd" else "")
                if name in (exit_codes or {}):
                    raise rab.CommandError(name, list(cmd), exit_codes[name], log)
                return log

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(rab, "run_command", fake_run))
                stack.enter_context(mock.patch.object(rab, "Path", rooted))
                if which is not None:
                    stack.enter_context(mock.patch.object(rab.shutil, "which", which))
                self.mode = rab.install_package(cfg, root / package_file)
            symlink = rooted("/usr/local/bin/amd-smi")
            linked = symlink.is_symlink() and symlink.resolve() == rocm_binary.resolve()
        return commands, str(rocm_binary), linked

    @staticmethod
    def _needs_driver(commands, rocm_binary):
        """The commands that need the amdgpu driver: amd-smi version, and the Python
        check that calls amdsmi_init."""
        return [
            cmd
            for cmd in commands
            if cmd == [rocm_binary, "version"] or any("amdsmi_init" in part for part in cmd)
        ]

    def test_full_mode_runs_the_driver_checks(self):
        commands, rocm_binary, _ = self._install("full")
        needs_driver = self._needs_driver(commands, rocm_binary)
        self.assertIn([rocm_binary, "version"], needs_driver)
        self.assertEqual(len(needs_driver), 2)

    def test_no_gpu_mode_checks_without_the_driver(self):
        commands, rocm_binary, _ = self._install("no-gpu")
        self.assertEqual(self._needs_driver(commands, rocm_binary), [])
        self.assertTrue(any(cmd[0] == "ldd" for cmd in commands))
        self.assertIn([rocm_binary, "--help"], commands)
        self.assertTrue(any(cmd[1:2] == ["-c"] and "import amdsmi" in cmd[-1] for cmd in commands))

    def test_full_mode_also_runs_the_checks_that_need_no_driver(self):
        commands, rocm_binary, _ = self._install("full")
        self.assertTrue(any(cmd[0] == "ldd" for cmd in commands))
        self.assertIn([rocm_binary, "--help"], commands)
        self.assertTrue(
            any(cmd[1:2] == ["-c"] and "amdsmi_init" not in cmd[-1] for cmd in commands)
        )

    def test_no_gpu_mode_accepts_the_drivers_not_loaded_exit_of_help(self):
        # Without the driver, amd-smi exits 206 at import, before --help is parsed.
        commands, rocm_binary, _ = self._install("no-gpu", exit_codes={"verify-cli-help": 206})
        self.assertIn([rocm_binary, "--help"], commands)
        # The checks after it still run.
        self.assertTrue(any(cmd[1:2] == ["-c"] and "import amdsmi" in cmd[-1] for cmd in commands))

    def test_no_gpu_mode_still_fails_on_any_other_help_exit_code(self):
        for code in (1, 193, 205):
            with self.subTest(code=code), self.assertRaises(rab.CommandError) as ctx:
                self._install("no-gpu", exit_codes={"verify-cli-help": code})
            self.assertEqual(ctx.exception.name, "verify-cli-help")
            self.assertEqual(ctx.exception.code, code)

    def test_full_mode_does_not_accept_the_drivers_not_loaded_exit(self):
        with self.assertRaises(rab.CommandError) as ctx:
            self._install("full", exit_codes={"verify-cli-help": 206})
        self.assertEqual(ctx.exception.name, "verify-cli-help")

    def test_no_gpu_mode_does_not_forgive_a_failing_import(self):
        with self.assertRaises(rab.CommandError) as ctx:
            self._install("no-gpu", exit_codes={"verify-import": 206})
        self.assertEqual(ctx.exception.name, "verify-import")

    def test_a_failing_ldd_fails_the_check(self):
        # ldd exits 1 for a file that is not a dynamic executable.
        with self.assertRaises(rab.CommandError) as ctx:
            self._install("no-gpu", exit_codes={"verify-lib-deps": 1})
        self.assertEqual(ctx.exception.name, "verify-lib-deps")

    def test_the_rpm_installers_verify_the_lib64_library_too(self):
        for manager, command in (("dnf", "dnf"), ("zypper", "zypper")):
            with self.subTest(manager=manager):
                commands, rocm_binary, linked = self._install(
                    "no-gpu", lib_dir="lib64", package_manager=manager
                )
                self.assertTrue(any(cmd[0] == command and "install" in cmd for cmd in commands))
                self.assertTrue(any(cmd[0] == "ldd" and "/lib64/" in cmd[1] for cmd in commands))
                self.assertIn([rocm_binary, "--help"], commands)
                self.assertTrue(linked)

    def test_the_env_shebang_is_resolved_through_which(self):
        def which(name):
            return "/opt/fakepy/bin/python3" if name == "python3" else None

        commands, _, _ = self._install("no-gpu", shebang="#!/usr/bin/env python3", which=which)
        imports = [cmd for cmd in commands if cmd[1:2] == ["-c"]]
        self.assertEqual(imports[0][0], "/opt/fakepy/bin/python3")

    def test_no_gpu_mode_fails_on_a_missing_library_dependency(self):
        with self.assertRaises(rab.CommandError) as ctx:
            self._install("no-gpu", ldd_output="libgone.so.1 => not found\n")
        self.assertEqual(ctx.exception.name, "verify-lib-deps")

    def test_the_library_is_found_under_lib64_on_rpm_distros(self):
        commands, _, _ = self._install("no-gpu", lib_dir="lib64")
        ldd = [cmd for cmd in commands if cmd[0] == "ldd"]
        self.assertEqual(len(ldd), 1)
        self.assertTrue(ldd[0][1].endswith("/opt/rocm/lib64/libamd_smi.so"))

    def test_a_versioned_only_library_is_checked(self):
        commands, _, _ = self._install("no-gpu", lib_name="libamd_smi.so.26.0.0")
        ldd = [cmd for cmd in commands if cmd[0] == "ldd"]
        self.assertEqual(len(ldd), 1)
        self.assertTrue(ldd[0][1].endswith("/opt/rocm/lib/libamd_smi.so.26.0.0"))

    def test_a_missing_library_fails_and_names_both_directories(self):
        messages = []

        def record(name, cmd, message, log_dir):
            messages.append(message)
            raise rab.CommandError(name, cmd, 1, log_dir / "x.log")

        with mock.patch.object(rab, "_fail_stage", record), self.assertRaises(
            rab.CommandError
        ) as ctx:
            self._install("no-gpu", lib_name=None)
        self.assertEqual(ctx.exception.name, "verify-lib-deps")
        self.assertRegex(messages[0], r"/opt/rocm/lib or .*/opt/rocm/lib64")

    def test_the_import_check_uses_the_interpreter_the_cli_names(self):
        commands, _, _ = self._install("no-gpu", shebang="#!/usr/local/bin/mypython")
        imports = [cmd for cmd in commands if cmd[1:2] == ["-c"]]
        self.assertEqual(len(imports), 1)
        self.assertTrue(imports[0][0].endswith("/usr/local/bin/mypython"))

    def test_the_mode_that_ran_is_returned(self):
        self._install("full")
        self.assertEqual(self.mode, "full")
        self._install("no-gpu")
        self.assertEqual(self.mode, "no-gpu")

    def test_auto_mode_follows_the_hardware(self):
        for has_gpu, expected in ((True, "full"), (False, "no-gpu")):
            with self.subTest(has_gpu=has_gpu):
                with mock.patch.object(rab, "host_has_amd_gpu", return_value=has_gpu):
                    self.assertEqual(rab.resolve_verify_mode("auto"), expected)
        self.assertEqual(rab.resolve_verify_mode("full"), "full")
        self.assertEqual(rab.resolve_verify_mode("no-gpu"), "no-gpu")

    def test_auto_mode_picks_the_checks_from_the_hardware(self):
        for has_gpu, driver_checks in ((True, 2), (False, 0)):
            with self.subTest(has_gpu=has_gpu), mock.patch.object(
                rab, "host_has_amd_gpu", return_value=has_gpu
            ):
                commands, rocm_binary, _ = self._install("auto")
                self.assertEqual(len(self._needs_driver(commands, rocm_binary)), driver_checks)

    def test_amd_smi_is_linked_in_every_mode(self):
        for mode in ("full", "no-gpu"):
            with self.subTest(mode=mode):
                _, _, linked = self._install(mode)
                self.assertTrue(linked)


class HostHasAmdGpuTests(unittest.TestCase):
    """host_has_amd_gpu over a fake /sys/bus/pci/devices."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.devices = self.root / "devices"
        self.devices.mkdir()

    def _add(self, bdf, vendor, pci_class, driver="", relative=False):
        dev = self.devices / bdf
        dev.mkdir()
        (dev / "vendor").write_text(vendor + "\n")
        (dev / "class").write_text(pci_class + "\n")
        if driver and relative:
            # As in sysfs: a relative link that dangles here, since there is no drivers tree.
            (dev / "driver").symlink_to("../../../bus/pci/drivers/" + driver)
        elif driver:
            (dev / "driver").symlink_to(self.root / "drivers" / driver)

    def test_a_display_class_gpu_counts(self):
        self._add("0000:03:00.0", "0x1002", "0x030000")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_processing_accelerator_counts(self):
        self._add("0001:01:00.0", "0x1002", "0x120000")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_gpu_with_the_amdgpu_driver_counts(self):
        self._add("0000:05:00.0", "0x1002", "0x120000", "amdgpu")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_passed_through_gpu_does_not_count(self):
        self._add("0000:06:00.0", "0x1002", "0x120000", "vfio-pci")
        self.assertFalse(rab.host_has_amd_gpu(self.devices))

    def test_other_amd_and_non_amd_devices_do_not_count(self):
        self._add("0000:03:00.1", "0x1002", "0x040300")  # the GPU's audio function
        self._add("0000:00:18.0", "0x1022", "0x060000")  # a CPU host bridge
        self._add("0000:04:00.0", "0x10de", "0x030000")  # another vendor's display
        self.assertFalse(rab.host_has_amd_gpu(self.devices))

    def test_display_other_class_and_uppercase_hex_count(self):
        self._add("0000:07:00.0", "0x1002", "0x038000")  # display controller, other subclass
        self.assertTrue(rab.host_has_amd_gpu(self.devices))
        other = self.root / "upper"
        other.mkdir()
        dev = other / "0000:08:00.0"
        dev.mkdir()
        (dev / "vendor").write_text("0x1002\n")
        (dev / "class").write_text("0X0300AB\n")
        self.assertTrue(rab.host_has_amd_gpu(other))

    def test_a_scan_goes_on_past_a_gpu_another_driver_owns(self):
        # The first AMD GPU is passed through and the second is usable: the host has a usable GPU.
        self._add("0000:03:00.0", "0x1002", "0x120000", "vfio-pci")
        self._add("0000:04:00.0", "0x1002", "0x120000", "amdgpu")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_scan_goes_on_past_a_device_it_cannot_read(self):
        if os.geteuid() == 0:
            self.skipTest("root can read any file")
        self._add("0000:03:00.0", "0x1002", "0x120000")
        (self.devices / "0000:03:00.0" / "vendor").chmod(0)
        self._add("0000:04:00.0", "0x1002", "0x120000")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_driver_links_are_read_the_same_when_they_are_relative(self):
        self._add("0000:03:00.0", "0x1002", "0x120000", "vfio-pci", relative=True)
        self.assertFalse(rab.host_has_amd_gpu(self.devices))
        self._add("0000:04:00.0", "0x1002", "0x120000", "amdgpu", relative=True)
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_vendor_file_with_trailing_space_and_a_capital_prefix_counts(self):
        self._add("0000:03:00.0", "0X1002 ", "0X030000")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_a_gpu_bound_to_radeon_does_not_count(self):
        self._add("0000:0a:00.0", "0x1002", "0x030000", "radeon")
        self.assertFalse(rab.host_has_amd_gpu(self.devices))

    def test_a_device_that_vanishes_mid_scan_is_skipped(self):
        (self.devices / "0000:00:01.0").mkdir()  # no vendor or class file: OSError
        self._add("0000:03:00.0", "0x1002", "0x030000")
        self.assertTrue(rab.host_has_amd_gpu(self.devices))

    def test_the_rule_matches_the_cli(self):
        """The CLI cannot be imported before the package is verified, so read its table."""
        source = (VerifyModeTests.PROJECT_DIR / "amdsmi_cli" / "amdsmi_helpers.py").read_text()
        table = None
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "DRIVER_DEVICES" for t in node.targets
            ):
                table = ast.literal_eval(node.value)
        self.assertIsNotNone(table)
        _, vendor, base_classes = table["amdgpu"]
        self.assertEqual(vendor, rab.AMD_VENDOR_ID)
        self.assertEqual(tuple(base_classes), rab.GPU_PCI_BASE_CLASSES)

    def test_unreadable_entries_and_missing_sysfs_are_skipped(self):
        self._add("0000:09:00.0", "garbage", "0x120000")
        self.assertFalse(rab.host_has_amd_gpu(self.devices))
        self.assertFalse(rab.host_has_amd_gpu(self.root / "absent"))


class RunCommandTests(unittest.TestCase):
    def test_a_missing_binary_is_a_command_error_with_a_log(self):
        with tempfile.TemporaryDirectory() as td:
            with redirect_stdout(io.StringIO()), self.assertRaises(rab.CommandError) as ctx:
                rab.run_command(["no-such-binary-xyz"], name="missing", log_dir=Path(td))
            self.assertEqual(ctx.exception.code, 127)
            self.assertIn("no-such-binary-xyz", ctx.exception.log_path.read_text())

    def test_a_command_that_cannot_be_executed_is_a_command_error(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "not-executable"
            script.write_text("#!/bin/sh\n")
            script.chmod(0o644)  # no execute bit: Popen raises PermissionError
            with redirect_stdout(io.StringIO()), self.assertRaises(rab.CommandError) as ctx:
                rab.run_command([str(script)], name="denied", log_dir=Path(td))
            self.assertEqual(ctx.exception.code, rab.COMMAND_NOT_STARTED_EXIT)
            self.assertIn("could not run", ctx.exception.log_path.read_text())

    def test_a_failed_check_adds_to_the_command_log_instead_of_replacing_it(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            rab, "_timestamp", return_value="T"
        ):
            log_dir = Path(td)
            with redirect_stdout(io.StringIO()):
                rab.run_command(["echo", "resolved libs"], name="verify-lib-deps", log_dir=log_dir)
            with self.assertRaises(rab.CommandError) as ctx:
                rab._fail_stage("verify-lib-deps", ["ldd"], "missing dependencies:\nx", log_dir)
            text = ctx.exception.log_path.read_text()
            self.assertIn("resolved libs", text)
            self.assertIn("missing dependencies:", text)

    def test_a_failed_check_writes_to_the_log_it_is_given_across_seconds(self):
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            with mock.patch.object(rab, "_timestamp", return_value="T1"), redirect_stdout(
                io.StringIO()
            ):
                log_path = rab.run_command(
                    ["echo", "resolved libs"], name="verify-lib-deps", log_dir=log_dir
                )
            with mock.patch.object(rab, "_timestamp", return_value="T2"):
                with self.assertRaises(rab.CommandError) as ctx:
                    rab._fail_stage(
                        "verify-lib-deps", ["ldd"], "missing dependencies:\nx", log_dir, log_path
                    )
            self.assertEqual(ctx.exception.log_path, log_path)
            self.assertIn("resolved libs", log_path.read_text())
            self.assertIn("missing dependencies:", log_path.read_text())
            self.assertEqual(len(list(log_dir.glob("*.log"))), 1)


class BuildWheelTests(unittest.TestCase):
    def _build_commands(self, version_info, setuptools_major=84, check_error=None):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        cfg = rab.RunnerConfig(
            project_dir=tmp / "amdsmi",
            build_dir=tmp / "build",
            package_manager="apt",
            package_format="deb",
            log_dir=tmp / "logs",
            test_results_dir=tmp / "results",
            retries=1,
            build_type="Release",
            jobs=1,
            os_label="Test",
            refresh_apt=False,
            skip_setuptools_upgrade=False,
            install_more_itertools=False,
            qa_rpaths=False,
            skip_build=False,
            skip_install=False,
            verify_mode="auto",
            upgrade_from=None,
            python_interpreters=None,
        )
        commands = self.commands = {}

        def record(cmd, *, name, **_kwargs):
            commands[name] = list(cmd)

        def check(build_dir, _log_dir):
            commands["check-hardening-flags"] = [str(build_dir)]
            if check_error:
                raise check_error

        for patcher in (
            mock.patch.object(rab, "run_command", record),
            mock.patch.object(rab, "check_hardening_flags", check),
            mock.patch.object(rab, "_mark_safe_git_dir"),
            mock.patch.object(rab, "setuptools_major", return_value=setuptools_major),
            mock.patch.object(rab, "sys", SimpleNamespace(version_info=version_info)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        rab.build_amdsmi(cfg)
        return commands

    def test_build_checks_the_hardening_flags_between_configure_and_make(self):
        names = list(self._build_commands((3, 12, 0)))
        self.assertLess(names.index("cmake-configure"), names.index("check-hardening-flags"))
        self.assertLess(names.index("check-hardening-flags"), names.index("make"))

    def test_build_stops_when_the_hardening_check_fails(self):
        error = rab.CommandError("check-hardening-flags", ["check_hardening_flags"], 1, Path("x"))
        with self.assertRaises(rab.CommandError):
            self._build_commands((3, 12, 0), check_error=error)
        self.assertIn("check-hardening-flags", self.commands)
        self.assertNotIn("make", self.commands)

    def test_wheel_build_uses_new_enough_installed_setuptools(self):
        wheel_cmd = self._build_commands((3, 12, 0), setuptools_major=84)["python-wheel"]
        self.assertIn("--no-build-isolation", wheel_cmd)

    def test_wheel_build_lets_pip_install_newer_setuptools(self):
        # The distro setuptools on Debian 12 and Azure Linux 3 is older than
        # the version pyproject.toml requires.
        wheel_cmd = self._build_commands((3, 11, 2), setuptools_major=66)["python-wheel"]
        self.assertNotIn("--no-build-isolation", wheel_cmd)

    def test_wheel_build_skipped_on_python_38(self):
        commands = self._build_commands((3, 8, 10))
        self.assertNotIn("python-wheel", commands)
        self.assertIn("make-package", commands)


class MainResultFileTests(unittest.TestCase):
    def _run_main(self, verify_mode="no-gpu"):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        cfg = rab.RunnerConfig(
            project_dir=tmp / "amdsmi",
            build_dir=tmp / "build",
            package_manager="apt",
            package_format="deb",
            log_dir=tmp / "logs",
            test_results_dir=tmp / "results",
            retries=1,
            build_type="Release",
            jobs=1,
            os_label="Test",
            refresh_apt=False,
            skip_setuptools_upgrade=True,
            install_more_itertools=False,
            qa_rpaths=False,
            skip_build=True,
            skip_install=False,
            verify_mode="auto",
            upgrade_from=None,
            python_interpreters=None,
        )
        artifact = tmp / "build" / "amd-smi-lib.deb"
        patches = [
            mock.patch.object(rab, "parse_args", return_value=cfg),
            mock.patch.object(rab, "repair_cmake"),
            mock.patch.object(rab, "clean_stale_artifacts"),
            mock.patch.object(rab, "install_build_prereqs"),
            mock.patch.object(rab, "install_netlink_deps"),
            mock.patch.object(rab, "locate_package", return_value=artifact),
            mock.patch.object(rab, "verify_cpack_paths"),
            mock.patch.object(rab, "verify_python_versions"),
            mock.patch.object(rab, "install_package", return_value=verify_mode),
            mock.patch.object(rab, "verify_wheel_site_packages"),
            mock.patch.object(rab, "verify_soname_distinct"),
            mock.patch.object(rab, "verify_dual_copy"),
            mock.patch.object(rab.sys, "argv", ["run_amdsmi_build.py"]),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with redirect_stdout(io.StringIO()):
            rab.main()
        return tmp / "results", artifact

    def test_install_result_names_the_verification_mode_that_ran(self):
        results, artifact = self._run_main("no-gpu")
        self.assertEqual(
            (results / "install_result.txt").read_text(),
            f"INSTALL PASSED\nPackage: {artifact}\nVerification: no-gpu\n",
        )

    def test_install_result_follows_the_mode_install_package_returns(self):
        results, _ = self._run_main("full")
        self.assertIn("Verification: full", (results / "install_result.txt").read_text())

    def test_every_passing_stage_writes_its_result_file(self):
        results, _ = self._run_main()
        written = {p.name for p in results.glob("*_result.txt")}
        self.assertEqual(
            written,
            {
                "build_result.txt",
                "cpack_path_result.txt",
                "python_versions_result.txt",
                "install_result.txt",
                "verify_wheel_result.txt",
                "pkg_conflict_result.txt",
                "dual_copy_result.txt",
            },
        )


class UpgradeSetuptoolsTests(unittest.TestCase):
    def _run(self, package_manager):
        cfg = SimpleNamespace(
            package_manager=package_manager, retries=1, log_dir=Path("/tmp"), refresh_apt=False
        )
        names = []
        with mock.patch.object(
            rab, "run_command", lambda cmd, *, name, **_kw: names.append(name)
        ), mock.patch.object(rab, "is_externally_managed", return_value=False):
            rab.upgrade_setuptools(cfg)
        return names

    def test_zypper_updates_libexpat_before_pip(self):
        self.assertEqual(self._run("zypper"), ["zypper-update-libexpat", "pip-upgrade"])

    def test_other_managers_skip_libexpat_update(self):
        self.assertEqual(self._run("dnf"), ["pip-upgrade"])


if __name__ == "__main__":
    unittest.main()
