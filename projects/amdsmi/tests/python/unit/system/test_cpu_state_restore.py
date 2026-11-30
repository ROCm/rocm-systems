#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for Common.save_cpu_state() / restore_cpu_state() with amdsmi mocked."""

import contextlib
import io
import unittest
from unittest import mock

from common.common import CPU_STATE_ENTRIES, VERBOSITY_NORMAL, Common, amdsmi

NO_HSMP_MSG_SUP = amdsmi.AmdSmiStatus.NO_HSMP_MSG_SUP
HINT = "Put these CPU settings back by hand before running more tests."


def _fail(*_args):
    """Fail a call the way the amdsmi wrapper does."""
    raise amdsmi.AmdSmiLibraryException(NO_HSMP_MSG_SUP.value)


class FakeTest:
    """Collects addCleanup() callbacks and runs them as unittest does after tearDown."""

    def __init__(self):
        self.cleanups = []

    def addCleanup(self, func, *args):
        self.cleanups.append((func, args))

    def run_cleanups(self):
        while self.cleanups:
            func, args = self.cleanups.pop()
            func(*args)


class FakeCpu:
    """Two sockets and two cores; each setter changes the fake state, like firmware."""

    def __init__(self, family=0x1A, model=0x50):
        self.family = family
        self.model = model
        self.sockets = ["s0", "s1"]
        self.cores = ["c0", "c1"]
        self.pwr_mode = {"s0": (4, 55, 130000), "s1": (5, 30, 100000)}
        self.power_cap = {"s0": 550000, "s1": 540000}
        self.lclk = {(s, n): (0, 2) for s in self.sockets for n in range(4)}
        self.boost = {"c0": 3700, "c1": 3600}
        self.calls = []
        self.overrides = {}

    def clobber(self):
        """Change every setting in place, as a CPU write test would."""
        self.pwr_mode.update({s: (0, 0, 0) for s in self.sockets})
        self.power_cap.update({s: 0 for s in self.sockets})
        self.lclk.update({key: (0, 0) for key in self.lclk})
        self.boost.update({c: 400 for c in self.cores})

    def _lclk(self, handle, nbio_id):
        low, high = self.lclk[(handle, nbio_id)]
        return {"nbio_min_dpm_level": low, "nbio_max_dpm_level": high}

    def set_pwr_mode(self, handle, *value):
        self.calls.append(("pwr_efficiency_mode", handle, value))
        mode, util, ppt_limit = value
        # The library zeroes util and ppt_limit outside modes 4 and 5.
        self.pwr_mode[handle] = (mode, util, ppt_limit) if mode in (4, 5) else (mode, 0, 0)

    def set_power_cap(self, handle, value):
        self.calls.append(("socket_power_cap", handle, value))
        self.power_cap[handle] = value

    def set_lclk(self, handle, nbio_id, low, high):
        self.calls.append(("lclk_dpm_level", handle, (nbio_id, low, high)))
        self.lclk[(handle, nbio_id)] = (low, high)

    def set_boost(self, handle, value):
        self.calls.append(("core_boostlimit", handle, value))
        self.boost[handle] = value

    def patches(self):
        api = {
            "amdsmi_get_cpu_handles": lambda: {
                "cpu_count": len(self.sockets),
                "processor_handles": list(self.sockets),
            },
            "amdsmi_get_cpucore_handles": lambda: list(self.cores),
            "amdsmi_get_cpu_family": lambda: self.family,
            "amdsmi_get_cpu_model": lambda: self.model,
            "amdsmi_get_cpu_pwr_efficiency_mode": lambda h: self.pwr_mode[h],
            "amdsmi_get_cpu_socket_power_cap": lambda h: self.power_cap[h],
            "amdsmi_get_cpu_socket_lclk_dpm_level": self._lclk,
            "amdsmi_get_cpu_core_boostlimit": lambda h: self.boost[h],
            "amdsmi_set_cpu_pwr_efficiency_mode": self.set_pwr_mode,
            "amdsmi_set_cpu_socket_power_cap": self.set_power_cap,
            "amdsmi_set_cpu_socket_lclk_dpm_level": self.set_lclk,
            "amdsmi_set_cpu_core_boostlimit": self.set_boost,
        }
        api.update(self.overrides)
        stack = contextlib.ExitStack()
        for name, func in api.items():
            stack.enter_context(mock.patch.object(amdsmi, name, func))
        return stack


class TestCpuStateRestore(unittest.TestCase):
    def setUp(self):
        self.common = Common.for_unit_tests(verbosity=VERBOSITY_NORMAL)
        self.cpu = FakeCpu()

    def _run(self, between=None, tear_down=True):
        """Save, change the fake CPU, restore as tearDown would, run cleanups; return the log."""
        out = io.StringIO()
        test = FakeTest()
        with self.cpu.patches(), contextlib.redirect_stdout(out):
            self.common.save_cpu_state(test)
            if between:
                between()
            if tear_down:
                self.common.restore_cpu_state()
            test.run_cleanups()
        return out.getvalue()

    def _restore_failure(self, between=None, tear_down=True):
        """Like _run(), but the cleanup must fail the test; return the failure lines."""
        with self.assertRaises(AssertionError) as ctx:
            self._run(between=between, tear_down=tear_down)
        return str(ctx.exception).splitlines()

    def test_restores_saved_values_in_table_order(self):
        self._run(between=self.cpu.clobber)
        expected = [
            ("pwr_efficiency_mode", "s0", (4, 55, 130000)),
            ("pwr_efficiency_mode", "s1", (5, 30, 100000)),
            ("socket_power_cap", "s0", 550000),
            ("socket_power_cap", "s1", 540000),
        ]
        expected += [("lclk_dpm_level", s, (n, 0, 2)) for s in ("s0", "s1") for n in range(4)]
        expected += [("core_boostlimit", "c0", 3700), ("core_boostlimit", "c1", 3600)]
        self.assertEqual(self.cpu.calls, expected)
        self.assertEqual(
            {name for name, _, _ in self.cpu.calls}, {entry.name for entry in CPU_STATE_ENTRIES}
        )

    def test_unchanged_values_are_not_written(self):
        self._run()
        self.assertEqual(self.cpu.calls, [])

    def test_only_changed_values_are_written(self):
        def change_one_core():
            self.cpu.boost["c1"] = 400

        self._run(between=change_one_core)
        self.assertEqual(self.cpu.calls, [("core_boostlimit", "c1", 3600)])

    def test_value_that_cannot_be_reread_is_written_and_confirmed(self):
        reads = {"fail_next": False}

        def read_power_cap(handle):
            if reads["fail_next"]:
                reads["fail_next"] = False
                _fail()
            return self.cpu.power_cap[handle]

        def fail_next_read():
            reads["fail_next"] = True

        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = read_power_cap
        self._run(between=fail_next_read)
        self.assertEqual(
            [c for c in self.cpu.calls if c[0] == "socket_power_cap"],
            [("socket_power_cap", "s0", 550000)],
        )

    def test_value_that_does_not_take_fails_after_every_item_is_processed(self):
        def firmware_ignores_write(handle, value):
            self.cpu.calls.append(("socket_power_cap", handle, value))

        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = firmware_ignores_write
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertEqual(
            lines,
            [
                "RESTORE FAILED: socket_power_cap socket 0 is 0, expected 550000",
                "RESTORE FAILED: socket_power_cap socket 1 is 0, expected 540000",
                HINT,
            ],
        )
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_write_error_fails(self):
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertIn(
            "RESTORE FAILED: socket_power_cap socket 0 write failed "
            "(AMDSMI_STATUS_NO_HSMP_MSG_SUP), expected 550000",
            lines,
        )
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_read_back_error_fails(self):
        written = set()

        def read_power_cap(handle):
            if handle in written:
                _fail()
            return self.cpu.power_cap[handle]

        def write_power_cap(handle, value):
            written.add(handle)
            self.cpu.set_power_cap(handle, value)

        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = read_power_cap
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = write_power_cap
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertIn(
            "RESTORE FAILED: socket_power_cap socket 0 read-back failed "
            "(AMDSMI_STATUS_NO_HSMP_MSG_SUP), expected 550000",
            lines,
        )

    def test_unexpected_error_is_a_failure_and_the_rest_is_still_restored(self):
        def broken_setter(handle, value):
            raise TypeError("boom")

        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = broken_setter
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertIn(
            "RESTORE FAILED: socket_power_cap socket 0 write failed (TypeError: boom), "
            "expected 550000",
            lines,
        )
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_read_back_error_of_any_kind_is_a_failure(self):
        written = set()

        def read_power_cap(handle):
            if handle in written:
                raise TypeError("bad read")
            return self.cpu.power_cap[handle]

        def write_power_cap(handle, value):
            written.add(handle)
            self.cpu.set_power_cap(handle, value)

        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = read_power_cap
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = write_power_cap
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertIn(
            "RESTORE FAILED: socket_power_cap socket 0 read-back failed (TypeError: bad read), "
            "expected 550000",
            lines,
        )
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_one_off_error_before_the_write_still_writes_and_confirms(self):
        reads = {"fail_next": False}

        def read_power_cap(handle):
            if reads["fail_next"]:
                reads["fail_next"] = False
                raise TypeError("transient")
            return self.cpu.power_cap[handle]

        def clobber_and_fail_next_read():
            self.cpu.clobber()
            reads["fail_next"] = True

        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = read_power_cap
        self._run(between=clobber_and_fail_next_read)
        self.assertEqual(self.cpu.power_cap, {"s0": 550000, "s1": 540000})

    def test_a_failure_is_reported_once_and_not_carried_to_the_next_test(self):
        state = {"broken": True}

        def flaky_setter(handle, value):
            if state["broken"]:
                _fail()
            self.cpu.set_power_cap(handle, value)

        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = flaky_setter
        self._restore_failure(between=self.cpu.clobber)
        state["broken"] = False
        self.cpu.power_cap.update({"s0": 550000, "s1": 540000})
        self._run(between=self.cpu.clobber)
        self.assertEqual(self.cpu.power_cap, {"s0": 550000, "s1": 540000})

    def test_real_unittest_reports_the_failure_after_tear_down(self):
        common, cpu, result, events = self.common, self.cpu, unittest.TestResult(), []
        cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail

        class WritesCpuState(unittest.TestCase):
            def setUp(inner):
                common.save_cpu_state(inner)

            def tearDown(inner):
                common.restore_cpu_state()
                events.append(("tearDown", len(result.failures)))

            def test_write(inner):
                cpu.clobber()

        with cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            WritesCpuState("test_write").run(result)
        self.assertEqual(events, [("tearDown", 0)])
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn(
            "RESTORE FAILED: socket_power_cap socket 0 write failed", result.failures[0][1]
        )

    def test_restore_records_failures_and_the_cleanup_reports_them_all(self):
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail
        self.cpu.overrides["amdsmi_set_cpu_core_boostlimit"] = _fail
        test = FakeTest()
        with self.cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            self.common.save_cpu_state(test)
            self.cpu.clobber()
            self.common.restore_cpu_state()
            written = len(self.cpu.calls)
            self.common.restore_cpu_state()
            with self.assertRaises(AssertionError) as ctx:
                test.run_cleanups()
        self.assertEqual(len(self.cpu.calls), written)
        failed = [
            line.split(" write failed")[0]
            for line in str(ctx.exception).splitlines()
            if line.startswith("RESTORE FAILED: ")
        ]
        self.assertEqual(
            failed,
            [
                "RESTORE FAILED: socket_power_cap socket 0",
                "RESTORE FAILED: socket_power_cap socket 1",
                "RESTORE FAILED: core_boostlimit core 0",
                "RESTORE FAILED: core_boostlimit core 1",
            ],
        )

    def test_cleanup_restores_what_tear_down_left_behind(self):
        self._run(between=self.cpu.clobber, tear_down=False)
        self.assertEqual(self.cpu.power_cap, {"s0": 550000, "s1": 540000})
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_cleanup_failure_says_tear_down_did_not_restore(self):
        self.cpu.overrides["amdsmi_set_cpu_core_boostlimit"] = _fail
        lines = self._restore_failure(between=self.cpu.clobber, tear_down=False)
        self.assertEqual(
            lines[0], "restore_cpu_state() did not run in tearDown; restored from cleanup"
        )
        self.assertIn(
            "RESTORE FAILED: core_boostlimit core 0 write failed "
            "(AMDSMI_STATUS_NO_HSMP_MSG_SUP), expected 3700",
            lines,
        )

    def test_pwr_efficiency_mode_compares_util_and_ppt_only_in_modes_4_and_5(self):
        self.cpu.pwr_mode["s0"] = (2, 55, 130000)

        def firmware_reports_its_own_util(handle, *value):
            self.cpu.calls.append(("pwr_efficiency_mode", handle, value))
            self.cpu.pwr_mode[handle] = (value[0], 7, 999)

        self.cpu.overrides["amdsmi_set_cpu_pwr_efficiency_mode"] = firmware_reports_its_own_util
        lines = self._restore_failure(between=self.cpu.clobber)
        self.assertIn(("pwr_efficiency_mode", "s0", (2, 55, 130000)), self.cpu.calls)
        self.assertEqual(
            lines,
            [
                "RESTORE FAILED: pwr_efficiency_mode socket 1 is (5, 7, 999), "
                "expected (5, 30, 100000)",
                HINT,
            ],
        )

    def test_pwr_efficiency_mode_with_only_util_changed_outside_modes_4_and_5_is_not_written(self):
        self.cpu.pwr_mode["s0"] = (2, 55, 130000)

        def change_util():
            self.cpu.pwr_mode["s0"] = (2, 7, 999)

        self._run(between=change_util)
        self.assertEqual(self.cpu.calls, [])

    def test_pwr_efficiency_mode_round_trip_outside_modes_4_and_5_passes(self):
        self.cpu.pwr_mode["s0"] = (2, 55, 130000)
        self._run(between=self.cpu.clobber)
        self.assertIn(("pwr_efficiency_mode", "s0", (2, 55, 130000)), self.cpu.calls)
        self.assertEqual(self.cpu.pwr_mode["s0"], (2, 0, 0))

    def test_core_handle_failure_skips_core_entries_and_logs_it(self):
        self.cpu.overrides["amdsmi_get_cpucore_handles"] = _fail
        log = self._run(between=self.cpu.clobber)
        self.assertNotIn("core_boostlimit", [name for name, _, _ in self.cpu.calls])
        self.assertIn(("socket_power_cap", "s0", 550000), self.cpu.calls)
        self.assertIn("CPU state: no core handles (AMDSMI_STATUS_NO_HSMP_MSG_SUP)", log)

    def test_saving_twice_keeps_one_snapshot(self):
        test = FakeTest()
        with self.cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            self.common.save_cpu_state(test)
            once = len(self.common._cpu_state)
            self.common.save_cpu_state(test)
            twice = len(self.common._cpu_state)
            registered = len(test.cleanups)
            test.run_cleanups()
        self.assertGreater(once, 0)
        self.assertEqual(twice, once)
        self.assertEqual(registered, 2)

    def test_failed_read_skips_only_that_item_and_logs_it(self):
        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = lambda h: (
            _fail() if h == "s1" else self.cpu.power_cap[h]
        )
        log = self._run(between=self.cpu.clobber)
        self.assertIn(("socket_power_cap", "s0", 550000), self.cpu.calls)
        self.assertNotIn("s1", [h for name, h, _ in self.cpu.calls if name == "socket_power_cap"])
        self.assertIn(("core_boostlimit", "c1", 3600), self.cpu.calls)
        self.assertIn("socket_power_cap socket 1: read failed (AMDSMI_STATUS_NO_HSMP_MSG_SUP)", log)

    def test_pwr_efficiency_mode_only_on_family_1ah_model_50h_5fh(self):
        cases = {
            (0x1A, 0x50): True,
            (0x1A, 0x5F): True,
            (0x1A, 0x4F): False,
            (0x1A, 0x60): False,
            (0x1A, 0x02): False,
            (0x19, 0x11): False,
            (0x19, 0x50): False,
            (0x1B, 0x50): False,
        }
        for (family, model), supported in cases.items():
            with self.subTest(family=hex(family), model=hex(model)):
                self.cpu = FakeCpu(family=family, model=model)
                getter = mock.Mock(side_effect=lambda h: self.cpu.pwr_mode[h])
                setter = mock.Mock(side_effect=self.cpu.set_pwr_mode)
                self.cpu.overrides["amdsmi_get_cpu_pwr_efficiency_mode"] = getter
                self.cpu.overrides["amdsmi_set_cpu_pwr_efficiency_mode"] = setter
                log = self._run(between=self.cpu.clobber)
                self.assertEqual(getter.called, supported)
                self.assertEqual(setter.called, supported)
                self.assertEqual(log.count("unsupported CPU model"), 0 if supported else 1)
                self.assertIn(("socket_power_cap", "s0", 550000), self.cpu.calls)

    def test_unreadable_cpu_model_skips_pwr_efficiency_mode(self):
        getter, setter = mock.Mock(), mock.Mock()
        self.cpu.overrides.update(
            {
                "amdsmi_get_cpu_family": _fail,
                "amdsmi_get_cpu_pwr_efficiency_mode": getter,
                "amdsmi_set_cpu_pwr_efficiency_mode": setter,
            }
        )
        log = self._run(between=self.cpu.clobber)
        getter.assert_not_called()
        setter.assert_not_called()
        self.assertIn("pwr_efficiency_mode: unsupported CPU model (family/model unreadable)", log)
        self.assertIn(("socket_power_cap", "s0", 550000), self.cpu.calls)

    def test_no_cpu_sockets_reads_and_writes_nothing(self):
        empty = mock.Mock(return_value={"cpu_count": 0, "processor_handles": []})
        for handles, logged in ((empty, False), (_fail, True)):
            with self.subTest(handles=handles):
                self.cpu = FakeCpu()
                getter = mock.Mock()
                self.cpu.overrides["amdsmi_get_cpu_handles"] = handles
                self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = getter
                log = self._run()
                getter.assert_not_called()
                self.assertEqual(self.cpu.calls, [])
                self.assertEqual(
                    "CPU state: no socket handles (AMDSMI_STATUS_NO_HSMP_MSG_SUP)" in log, logged
                )

    def test_restore_without_save_is_a_noop_and_snapshot_is_cleared(self):
        test = FakeTest()
        with self.cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            self.common.restore_cpu_state()
            self.assertEqual(self.cpu.calls, [])
            self.common.save_cpu_state(test)
            self.cpu.clobber()
            self.common.restore_cpu_state()
            restored = len(self.cpu.calls)
            self.cpu.clobber()
            self.common.restore_cpu_state()
            test.run_cleanups()
        self.assertGreater(restored, 0)
        self.assertEqual(len(self.cpu.calls), restored)
