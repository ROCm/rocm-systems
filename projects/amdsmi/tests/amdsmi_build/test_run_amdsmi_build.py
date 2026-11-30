# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the pure helpers in run_amdsmi_build.py.

These tests deliberately avoid anything that requires root, a build env, or
network access -- they cover argument parsing, /etc/os-release detection,
package-manager/format inference, package globbing, and the summarize step.

Run with:  python3 -m unittest discover -s projects/amdsmi/tests/amdsmi_build
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import textwrap
import unittest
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


class SkipVerifyTests(unittest.TestCase):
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

    def test_flag_defaults_to_off_and_turns_on(self):
        self.assertFalse(self._parse().skip_verify)
        self.assertTrue(self._parse("--skip-verify").skip_verify)

    def _install(self, skip_verify):
        """Run install_package with the commands recorded, not run, and with the
        /opt/rocm and /usr paths pointed at a temp tree that holds a fake amd-smi,
        so the symlink step runs for real inside the temp tree. Returns the
        recorded commands, the rooted amd-smi path and the rooted symlink path."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def rooted(path):
                return root / "fs" / str(path).lstrip("/")

            rocm_binary = rooted("/opt/rocm/bin/amd-smi")
            rocm_binary.parent.mkdir(parents=True)
            rocm_binary.write_text("#!/usr/bin/env python3\n")
            cfg = SimpleNamespace(
                package_manager="apt",
                refresh_apt=False,
                retries=1,
                log_dir=root / "logs",
                skip_verify=skip_verify,
            )
            commands = []

            def fake_run(cmd, name, **_kwargs):
                commands.append([str(part) for part in cmd])

            with mock.patch.object(rab, "run_command", fake_run), mock.patch.object(
                rab, "Path", rooted
            ):
                rab.install_package(cfg, root / "amd-smi-lib_1.0_amd64.deb")
            symlink = rooted("/usr/local/bin/amd-smi")
            linked = symlink.is_symlink() and symlink.resolve() == rocm_binary.resolve()
        return commands, str(rocm_binary), linked

    @staticmethod
    def _verify_commands(commands, rocm_binary):
        """The commands that check the install: amd-smi version, and the Python
        import and amdsmi_init check."""
        return [
            cmd
            for cmd in commands
            if cmd == [rocm_binary, "version"] or any("amdsmi_init" in part for part in cmd)
        ]

    def test_skip_verify_skips_only_the_driver_checks(self):
        commands, rocm_binary, _ = self._install(skip_verify=True)
        self.assertEqual(commands[0][:2], ["apt", "install"])
        # No `amd-smi version` and no amdsmi_init call: both need the driver.
        verify = self._verify_commands(commands, rocm_binary)
        self.assertEqual(verify, [])
        # The import check still runs, so a package that does not import is caught.
        imports = [cmd for cmd in commands[1:] if "-c" in cmd and "import amdsmi" in cmd[-1]]
        self.assertEqual(len(imports), 1)
        self.assertEqual(len(commands), 2)

    def test_verification_still_runs_by_default(self):
        commands, rocm_binary, _ = self._install(skip_verify=False)
        verify = self._verify_commands(commands, rocm_binary)
        self.assertIn([rocm_binary, "version"], verify)
        self.assertTrue(any("amdsmi_init" in part for cmd in verify for part in cmd))

    def test_amd_smi_is_linked_with_and_without_the_flag(self):
        for skip_verify in (True, False):
            with self.subTest(skip_verify=skip_verify):
                _, _, linked = self._install(skip_verify=skip_verify)
                self.assertTrue(linked)


if __name__ == "__main__":
    unittest.main()
