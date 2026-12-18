# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the CPU checks in lstt_hw_health.py.

The checks read /proc/cpuinfo, /sys/devices/system/cpu and /dev/hsmp. These tests
point them at fake trees, so a limited, offline or missing CPU can be tested without
that hardware.

Run with:  python3 -m unittest discover -s .github/scripts/tests -p "lstt_hw_health_test.py"
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import lstt_hw_health as hw

TWO_SOCKETS = "processor : 0\nphysical id : 0\n\nprocessor : 1\nphysical id : 1\n"
KHZ = 1000


class IsolatedEnvTestCase(unittest.TestCase):
    """Keep the tests off the real job summary, the Actions variables and the host name check."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in ("GITHUB_STEP_SUMMARY", "GITHUB_ACTIONS", "EXPECT_HOSTNAME"):
            os.environ.pop(name, None)


class CpuTreeTestCase(IsolatedEnvTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cpu_dir = self.root / "cpu"
        self.cpu_dir.mkdir()
        self.cpuinfo = self.root / "cpuinfo"
        self.cpuinfo.write_text(TWO_SOCKETS)
        self.hsmp = self.root / "hsmp"

    def lists(self, online, present):
        (self.cpu_dir / "online").write_text(online + "\n")
        (self.cpu_dir / "present").write_text(present + "\n")

    def add_cpu(self, number, max_mhz, ceiling_mhz):
        freq = self.cpu_dir / f"cpu{number}" / "cpufreq"
        freq.mkdir(parents=True)
        (freq / "cpuinfo_max_freq").write_text(f"{max_mhz * KHZ}\n")
        (freq / "scaling_max_freq").write_text(f"{ceiling_mhz * KHZ}\n")

    def run_check(self, **kwargs):
        """Run check_cpu on the fake tree; return the report and its printed lines."""
        report = hw.Report()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.check_cpu(
                report,
                cpuinfo=os.fspath(self.cpuinfo),
                cpu_dir=os.fspath(self.cpu_dir),
                hsmp_device=os.fspath(self.hsmp),
                **kwargs,
            )
        return report, out.getvalue()


class HelperTests(unittest.TestCase):
    def test_cpu_list_counts_ranges_and_singles(self):
        self.assertEqual(hw.count_cpu_list("0-31"), 32)
        self.assertEqual(hw.count_cpu_list("0-3,8,10-11"), 7)
        self.assertEqual(hw.count_cpu_list("0"), 1)
        self.assertEqual(hw.count_cpu_list("\n"), 0)

    def test_sockets_are_the_distinct_physical_ids(self):
        self.assertEqual(hw.count_sockets(TWO_SOCKETS), 2)
        self.assertEqual(hw.count_sockets("physical id : 0\nphysical id : 0\n"), 1)
        self.assertIsNone(hw.count_sockets("processor : 0\n"))


class SocketAndCountTests(CpuTreeTestCase):
    def test_a_matching_host_passes(self):
        self.lists("0-63", "0-63")
        report, out = self.run_check(sockets=2, min_cpus=32)
        self.assertFalse(report.failed)
        self.assertIn("CPU sockets: 2", out)
        self.assertIn("CPU count: 64 of 64 online", out)

    def test_a_missing_socket_fails(self):
        self.cpuinfo.write_text("processor : 0\nphysical id : 0\n")
        self.lists("0-31", "0-31")
        report, out = self.run_check(sockets=2)
        self.assertTrue(report.failed)
        self.assertIn("found 1 socket(s), expected 2", out)

    def test_an_unreadable_cpuinfo_fails_instead_of_passing(self):
        self.cpuinfo.unlink()
        self.lists("0-31", "0-31")
        report, _ = self.run_check(sockets=2)
        self.assertTrue(report.failed)

    def test_offline_cpus_fail_even_above_the_minimum(self):
        self.lists("0-39", "0-63")
        report, out = self.run_check(min_cpus=32)
        self.assertTrue(report.failed)
        self.assertIn("only 40 of 64 CPUs are online", out)

    def test_a_single_offline_cpu_fails(self):
        self.lists("0-62", "0-63")
        report, out = self.run_check(min_cpus=32)
        self.assertTrue(report.failed)
        self.assertIn("only 63 of 64 CPUs are online", out)

    def test_smt_turned_off_in_the_os_fails_the_offline_check(self):
        # The sibling threads stay present but offline, so this fails before min_cpus is read.
        self.lists("0-31", "0-63")
        report, out = self.run_check(min_cpus=32)
        self.assertTrue(report.failed)
        self.assertIn("only 32 of 64 CPUs are online", out)

    def test_smt_off_in_the_bios_passes(self):
        self.lists("0-31", "0-31")
        report, _ = self.run_check(min_cpus=32)
        self.assertFalse(report.failed)

    def test_too_few_cpus_fail(self):
        self.lists("0-15", "0-15")
        report, out = self.run_check(min_cpus=32)
        self.assertTrue(report.failed)
        self.assertIn("expected at least 32", out)

    def test_expectations_are_optional(self):
        self.lists("0-3", "0-3")
        report, _ = self.run_check()
        self.assertFalse(report.failed)

    def test_missing_cpu_lists_fail(self):
        report, _ = self.run_check()
        self.assertTrue(report.failed)


class FrequencyTests(CpuTreeTestCase):
    def setUp(self):
        super().setUp()
        self.lists("0-1", "0-1")

    def test_a_healthy_ceiling_passes(self):
        self.add_cpu(0, 3700, 3700)
        self.add_cpu(1, 3700, 3700)
        report, out = self.run_check()
        self.assertFalse(report.failed)
        self.assertIn("no OS frequency limit on 2 of 2 online CPUs", out)

    def test_a_ceiling_far_below_the_maximum_is_a_limit(self):
        self.add_cpu(0, 3700, 3700)
        self.add_cpu(1, 3700, 1000)
        report, out = self.run_check()
        self.assertTrue(report.failed)
        self.assertIn("1 of 2 CPUs have an OS frequency limit", out)

    def test_a_ceiling_at_half_of_the_maximum_is_not_a_limit(self):
        self.add_cpu(0, 3700, 1850)
        report, _ = self.run_check()
        self.assertFalse(report.failed)

    def test_a_ceiling_just_under_half_of_the_maximum_is_a_limit(self):
        self.add_cpu(0, 3700, 1812)  # 49%
        report, _ = self.run_check()
        self.assertTrue(report.failed)

    def test_a_failed_present_read_leaves_no_count_in_the_frequency_line(self):
        (self.cpu_dir / "present").unlink()
        self.add_cpu(0, 3700, 3700)
        report, out = self.run_check()
        self.assertTrue(report.failed)
        self.assertIn("could not read the online CPU list", out)
        self.assertIn("no OS frequency limit on 1 CPUs", out)
        self.assertNotIn("online CPUs", out)

    def test_a_system_without_cpufreq_is_skipped_not_failed(self):
        report, out = self.run_check()
        self.assertFalse(report.failed)
        self.assertIn("not reported by this system, skipped", out)

    def test_an_unreadable_cpu_is_left_out_not_counted_as_limited(self):
        self.add_cpu(0, 3700, 3700)
        (self.cpu_dir / "cpu1" / "cpufreq").mkdir(parents=True)
        report, out = self.run_check()
        self.assertFalse(report.failed)
        self.assertIn("no OS frequency limit on 1 of 2 online CPUs", out)


class HsmpTests(CpuTreeTestCase):
    def setUp(self):
        super().setUp()
        self.lists("0-1", "0-1")

    def test_hsmp_is_not_checked_by_default(self):
        report, out = self.run_check()
        self.assertFalse(report.failed)
        self.assertNotIn("HSMP", out)

    def test_a_missing_hsmp_device_fails_when_required(self):
        report, out = self.run_check(hsmp=True)
        self.assertTrue(report.failed)
        self.assertIn("is missing", out)

    def test_a_present_hsmp_device_passes_when_required(self):
        self.hsmp.write_text("")
        report, out = self.run_check(hsmp=True)
        self.assertFalse(report.failed)
        self.assertIn("CPU HSMP: device present", out)


class ArgumentTests(IsolatedEnvTestCase):
    def run_main(self, *argv):
        err = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["lstt_hw_health.py", *argv]))
            cpu = stack.enter_context(patch.object(hw, "check_cpu"))
            bmc = stack.enter_context(patch.object(hw, "check_bmc"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(err))
            try:
                rc = hw.main()
            except SystemExit as exit_:
                rc = exit_.code
        return rc, cpu, bmc, err.getvalue()

    def test_cpu_only_needs_no_gpu_target(self):
        rc, cpu, bmc, _ = self.run_main(
            "--id", "x", "--cpu-only", "--cpu-sockets", "2", "--min-cpus", "32"
        )
        self.assertEqual(rc, 0)
        cpu.assert_called_once()
        self.assertEqual(cpu.call_args[0][1:], (2, 32, False))
        bmc.assert_not_called()

    def test_hsmp_is_passed_to_the_cpu_check(self):
        rc, cpu, _, _ = self.run_main(
            "--id",
            "x",
            "--cpu-only",
            "--cpu-sockets",
            "2",
            "--min-cpus",
            "32",
            "--hsmp",
        )
        self.assertEqual(rc, 0)
        self.assertEqual(cpu.call_args[0][1:], (2, 32, True))

    def test_bmc_only_needs_no_gpu_target(self):
        rc, cpu, bmc, _ = self.run_main("--id", "x", "--bmc-only")
        self.assertEqual(rc, 0)
        bmc.assert_called_once()
        cpu.assert_not_called()

    def test_the_gpu_target_is_still_required_for_a_full_check(self):
        rc, _, _, err = self.run_main("--id", "x")
        self.assertEqual(rc, 2)
        self.assertIn("--gfx is required", err)

    def test_the_two_host_only_modes_cannot_be_combined(self):
        rc, _, _, err = self.run_main("--id", "x", "--cpu-only", "--bmc-only")
        self.assertEqual(rc, 2)
        self.assertIn("cannot be combined", err)

    def test_a_failed_cpu_check_gives_a_failing_exit_code(self):
        def failing(report, *args):
            report.fail("- CPU: broken", "broken")

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(sys, "argv", ["x", "--id", "i", "--cpu-only"])
            )
            stack.enter_context(patch.object(hw, "check_cpu", failing))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(hw.main(), 1)

    def test_a_wrong_host_stops_the_cpu_check(self):
        os.environ["EXPECT_HOSTNAME"] = "definitely-not-this-host"
        rc, cpu, _, _ = self.run_main("--id", "x", "--cpu-only")
        self.assertEqual(rc, 1)
        cpu.assert_not_called()

    def test_cpu_options_need_cpu_only(self):
        for extra in (["--hsmp"], ["--cpu-sockets", "9"], ["--min-cpus", "4"]):
            with self.subTest(extra=extra):
                rc, cpu, bmc, err = self.run_main("--id", "x", "--bmc-only", *extra)
                self.assertEqual(rc, 2)
                self.assertIn("need --cpu-only", err)
                cpu.assert_not_called()
                bmc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
