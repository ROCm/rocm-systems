"""Tests for how test_jax_collective.py checks the installed JAX stack.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
import test_jax_collective as tjc

TODAY = date(2026, 12, 4)
NIGHTLY = "0.12.0+rocm10.4.0a20261204"
# What the 2026-12-04 nightly index resolves JAX_VERSION=0.12.0 to.
GOOD_STACK = {
    "jax": "0.12.0",
    "jaxlib": "0.12.0",
    "jax-rocm10-plugin": NIGHTLY,
    "jax-rocm10-pjrt": NIGHTLY,
    "rocm-sdk-core": "10.4.0a20261204",
}


def stack(changes: dict[str, str | None] | None = None) -> dict[str, str]:
    """GOOD_STACK with *changes* applied; a None value uninstalls a package."""
    installed = dict(GOOD_STACK)
    for name, version in (changes or {}).items():
        if version is None:
            installed.pop(name, None)
        else:
            installed[name] = version
    return installed


class RocmNightlyBuildTest(unittest.TestCase):
    def test_reads_sdk_versions_and_plugin_labels(self) -> None:
        self.assertEqual(tjc.rocm_nightly_build("10.4.0a20261204"),
                         ("10.4", date(2026, 12, 4)))
        self.assertEqual(tjc.rocm_nightly_build("rocm10.3.0a20261203"),
                         ("10.3", date(2026, 12, 3)))

    def test_rejects_anything_else(self) -> None:
        for version in ("", "0.12.0", "10.4.0", "rocm10.4", "10.4.0a20261399"):
            with self.subTest(version=version):
                self.assertIsNone(tjc.rocm_nightly_build(version))


class CheckJaxStackTest(unittest.TestCase):
    def check(self, changes: dict[str, str | None] | None = None,
              jax_version: str = "0.12.0") -> tuple[list[str], list[str]]:
        return tjc.check_jax_stack(stack(changes), jax_version, TODAY)

    def test_nightly_stack_passes_cleanly(self) -> None:
        self.assertEqual(self.check(), ([], []))

    def test_pypi_generic_plugin_is_an_error(self) -> None:
        # 2026-08 to 2026-10: PyPI's plugin installed in place of the nightly
        # build, and the job stayed green.
        errors, _ = self.check({"jax-rocm10-plugin": "0.12.0",
                                "jax-rocm10-pjrt": "0.12.0"})
        self.assertEqual(len(errors), 2)
        self.assertIn("jax-rocm10-plugin 0.12.0 is not a nightly ROCm build", errors[0])
        self.assertIn("jax-rocm10-pjrt 0.12.0 is not a nightly ROCm build", errors[1])

    def test_another_release_is_an_error(self) -> None:
        # 2026-10-22: jaxlib 0.12.0.1 arrived next to a 0.12.0 stack.
        errors, _ = self.check({"jaxlib": "0.12.0.1"})
        self.assertEqual(errors, ["jaxlib 0.12.0.1 is installed, expected 0.12.0"])

    def test_development_jax_from_the_nightly_index_is_an_error(self) -> None:
        # 2026-12-03 onward: the nightly index carries development jax builds.
        errors, _ = self.check({"jax": "0.12.2.dev20261204+rocm10.4.0a20261204"})
        self.assertEqual(len(errors), 1)
        self.assertIn("expected 0.12.0", errors[0])

    def test_plugin_from_another_release_is_an_error(self) -> None:
        # 2026-10-27 to 2026-11-01: plugin 0.12.0 ran with jaxlib 0.11.2.
        errors, _ = self.check(jax_version="0.11.2",
                               changes={"jax": "0.11.2", "jaxlib": "0.11.2"})
        self.assertEqual(errors, [
            f"jax-rocm10-plugin {NIGHTLY} is installed, expected 0.11.2",
            f"jax-rocm10-pjrt {NIGHTLY} is installed, expected 0.11.2",
        ])

    def test_missing_package_is_an_error(self) -> None:
        errors, _ = self.check({"jax-rocm10-pjrt": None})
        self.assertEqual(errors, ["jax-rocm10-pjrt is not installed"])

    def test_plugin_from_another_nightly_only_warns(self) -> None:
        errors, warnings = self.check({"jax-rocm10-plugin": "0.12.0+rocm10.4.0a20261203"})
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [
            "jax-rocm10-plugin was built for ROCm 10.4 nightly 20261203, "
            "but rocm-sdk-core is 10.4.0a20261204",
        ])

    def test_plugin_for_another_rocm_minor_only_warns(self) -> None:
        errors, warnings = self.check({"jax-rocm10-plugin": "0.12.0+rocm10.3.0a20261204"})
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("built for ROCm 10.3 nightly 20261204", warnings[0])

    def test_stale_builds_warn(self) -> None:
        old = "0.12.0+rocm10.4.0a20261120"
        errors, warnings = self.check({"jax-rocm10-plugin": old,
                                       "jax-rocm10-pjrt": old,
                                       "rocm-sdk-core": "10.4.0a20261120"})
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [
            f"jax-rocm10-plugin {old} was built 14 days ago; "
            "the nightly index may have stopped publishing it",
            "rocm-sdk-core 10.4.0a20261120 was built 14 days ago; "
            "the nightly index may have stopped publishing it",
        ])

    def test_a_week_old_build_is_not_stale(self) -> None:
        week_old = "0.12.0+rocm10.4.0a20261127"
        self.assertEqual(self.check({"jax-rocm10-plugin": week_old,
                                     "jax-rocm10-pjrt": week_old,
                                     "rocm-sdk-core": "10.4.0a20261127"}), ([], []))

    def test_missing_sdk_only_warns(self) -> None:
        self.assertEqual(self.check({"rocm-sdk-core": None}),
                         ([], ["rocm-sdk-core is not installed"]))

    def test_unrecognised_rocm_label_is_not_an_error(self) -> None:
        # A label this check cannot date still names a ROCm build.
        self.assertEqual(self.check({"jax-rocm10-plugin": "0.12.0+rocm10.4",
                                     "jax-rocm10-pjrt": "0.12.0+rocm10.4"}), ([], []))


class VerifyJaxStackTest(unittest.TestCase):
    def verify(self, changes: dict[str, str | None] | None = None,
               github_actions: bool = False) -> str:
        """Run verify_jax_stack against a faked venv; return what it printed."""
        installed = stack(changes)

        def version(name: str) -> str:
            if name not in installed:
                raise tjc.metadata.PackageNotFoundError(name)
            return installed[name]

        out = io.StringIO()
        with mock.patch.object(tjc.metadata, "version", side_effect=version), \
                mock.patch.dict(os.environ), redirect_stdout(out):
            if github_actions:
                os.environ["GITHUB_ACTIONS"] = "true"
            else:
                os.environ.pop("GITHUB_ACTIONS", None)
            tjc.verify_jax_stack("0.12.0", today=TODAY)
        return out.getvalue()

    def test_good_stack_passes_without_annotations(self) -> None:
        self.assertEqual(self.verify(github_actions=True), "")

    def test_wrong_stack_stops_the_job(self) -> None:
        with self.assertLogs(tjc.log, level="ERROR") as logs, \
                self.assertRaises(SystemExit) as stop:
            self.verify({"jax-rocm10-plugin": "0.12.0"})
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("jax-rocm10-plugin 0.12.0 is not a nightly ROCm build",
                      logs.output[0])

    def test_warnings_become_github_annotations(self) -> None:
        printed = self.verify({"rocm-sdk-core": None}, github_actions=True)
        self.assertEqual(printed,
                         "::warning title=JAX stack::rocm-sdk-core is not installed\n")

    def test_no_annotations_outside_github_actions(self) -> None:
        self.assertEqual(self.verify({"rocm-sdk-core": None}), "")


class JaxVersionArgumentTest(unittest.TestCase):
    def test_required_for_a_test_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sys, "argv", ["test_jax_collective.py",
                                                "--artifact-dir", tmp,
                                                "--jax-src", tmp]), \
                redirect_stdout(io.StringIO()), \
                mock.patch("sys.stderr", new=io.StringIO()), \
                self.assertRaises(SystemExit) as stop:
            tjc.main()
        self.assertEqual(stop.exception.code, 2)

    def test_not_required_with_discover_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sys, "argv", ["test_jax_collective.py",
                                                "--artifact-dir", tmp,
                                                "--jax-src", tmp,
                                                "--discover-only"]), \
                mock.patch.object(tjc, "find_rccl_library",
                                  return_value=Path(tmp) / "librccl.so"), \
                mock.patch.object(tjc, "find_lib_dirs", return_value=[]), \
                mock.patch.object(tjc, "set_github_output"), \
                mock.patch.object(tjc, "verify_jax_stack") as verify:
            tjc.main()
        verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
