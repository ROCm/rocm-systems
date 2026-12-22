# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the pure helpers in run_amdsmi_build.py.

These tests deliberately avoid anything that requires root, a build env, or
network access -- they cover argument parsing, /etc/os-release detection,
package-manager/format inference, package globbing, the wheel build command
and the summarize step.

Run with:  python3 -m unittest discover -s projects/amdsmi/tests/amdsmi_build
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _load_module():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "run_amdsmi_build", here / "run_amdsmi_build.py"
    )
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
            (results / "test_nic_stats_suite.log").write_text("175 tests run, 1 failed\nExit code: 1\n")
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


class BuildWheelTests(unittest.TestCase):
    def _build_commands(self, version_info, setuptools_major=84):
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
            upgrade_from=None,
            python_interpreters=None,
        )
        commands = {}

        def record(cmd, *, name, **_kwargs):
            commands[name] = list(cmd)

        for patcher in (
            mock.patch.object(rab, "run_command", record),
            mock.patch.object(rab, "_mark_safe_git_dir"),
            mock.patch.object(rab, "setuptools_major", return_value=setuptools_major),
            mock.patch.object(rab, "sys", SimpleNamespace(version_info=version_info)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        rab.build_amdsmi(cfg)
        return commands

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
