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
class Cxx20CompilerTests(unittest.TestCase):
    def _cfg(self, package_manager="apt"):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        return rab.RunnerConfig(
            project_dir=tmp / "amdsmi",
            build_dir=tmp / "build",
            package_manager=package_manager,
            package_format="deb" if package_manager == "apt" else "rpm",
            log_dir=tmp / "logs",
            test_results_dir=tmp / "results",
            retries=1,
            build_type="Release",
            jobs=1,
            os_label="Test",
            refresh_apt=True,
            skip_setuptools_upgrade=False,
            install_more_itertools=False,
            qa_rpaths=False,
            skip_build=False,
            skip_install=False,
            upgrade_from=None,
            python_interpreters=None,
        )

    def _select(self, gcc_major, package_manager="apt"):
        commands = {}

        def record(cmd, *, name, **_kwargs):
            commands[name] = list(cmd)

        with mock.patch.object(rab, "run_command", record), mock.patch.object(
            rab, "default_gcc_major", return_value=gcc_major
        ):
            env = rab.cxx20_compiler_env(self._cfg(package_manager))
        return env, commands

    def test_gcc9_on_apt_installs_and_selects_gxx10(self):
        env, commands = self._select(9)
        self.assertEqual(env, {"CC": "gcc-10", "CXX": "g++-10"})
        self.assertIn("g++-10", commands["apt-install-gxx"])
        self.assertIn("apt-update-gxx", commands)

    def test_gcc10_and_newer_keep_the_default_compiler(self):
        for major in (10, 11, 13):
            env, commands = self._select(major)
            self.assertEqual(env, {})
            self.assertEqual(commands, {})

    def test_clang_or_no_compiler_keeps_the_default(self):
        env, commands = self._select(None)
        self.assertEqual(env, {})
        self.assertEqual(commands, {})

    def test_rpm_distros_are_left_alone(self):
        env, commands = self._select(8, package_manager="dnf")
        self.assertEqual(env, {})
        self.assertEqual(commands, {})

    def test_default_gcc_major_reads_the_predefined_macros(self):
        gcc = "#define __GNUC__ 9\n#define __GNUC_MINOR__ 4\n"
        clang = "#define __GNUC__ 4\n#define __clang__ 1\n"
        for output, expected in ((gcc, 9), (clang, None), ("", None)):
            with mock.patch.object(
                rab.subprocess, "run", return_value=SimpleNamespace(stdout=output)
            ):
                self.assertEqual(rab.default_gcc_major(), expected)

    def test_default_gcc_major_without_a_compiler(self):
        with mock.patch.object(rab.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(rab.default_gcc_major())

    def test_build_passes_the_selected_compiler_to_cmake(self):
        configure_env = {}

        def record(cmd, *, name, env=None, **_kwargs):
            if name == "cmake-configure":
                configure_env.update(env)

        for patcher in (
            mock.patch.object(rab, "run_command", record),
            mock.patch.object(rab, "_mark_safe_git_dir"),
            mock.patch.object(rab, "setuptools_major", return_value=84),
            mock.patch.object(rab, "default_gcc_major", return_value=9),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        rab.build_amdsmi(self._cfg())
        self.assertEqual(configure_env["CXX"], "g++-10")
        self.assertEqual(configure_env["CC"], "gcc-10")


if __name__ == "__main__":
    unittest.main()
