#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for Common.save_cpu_state() / restore_cpu_state() with amdsmi mocked."""

import contextlib
import io
import unittest
from unittest import mock

from common.common import (
    CPU_STATE_ENTRIES,
    VERBOSITY_NORMAL,
    Common,
    _same_pwr_efficiency_mode,
    amdsmi,
)

HINT = "Put these CPU settings back by hand before running more tests."


def _fail(*_args):
    raise amdsmi.AmdSmiLibraryException(amdsmi.AmdSmiStatus.NO_HSMP_MSG_SUP.value)


def _type_error(*_args):
    raise TypeError("boom")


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
    """Two sockets and two cores whose setters change the state they report."""

    def __init__(self, family=0x1A, model=0x50):
        self.family = family
        self.model = model
        self.pwr_mode = {"s0": (4, 55, 130000), "s1": (5, 30, 100000)}
        self.power_cap = {"s0": 550000, "s1": 540000}
        self.lclk = {"s0": (0, 2), "s1": (0, 2)}
        self.boost = {"c0": 3700, "c1": 3600}
        self.apb = {"s0": {"apb_disabled": 0, "pstate": 0}, "s1": {"apb_disabled": 1, "pstate": 2}}
        self.df = {"s0": (0, 2), "s1": (0, 2)}
        self.xgmi = {"s0": (0, 2), "s1": (1, 2)}
        self.calls = []
        self.overrides = {}

    def clobber(self):
        for s in self.power_cap:
            self.pwr_mode[s], self.power_cap[s], self.lclk[s] = (0, 0, 0), 0, (0, 0)
        for c in self.boost:
            self.boost[c] = 400
        for s in self.apb:
            self.apb[s] = {"apb_disabled": 1, "pstate": 7}
            self.df[s], self.xgmi[s] = (5, 5), (0, 0)

    def _setter(self, name, state):
        def set_value(handle, *value):
            self.calls.append((name, handle, value[0] if len(value) == 1 else value))
            state[handle] = value[0] if len(value) == 1 else value

        return set_value

    def _set_lclk(self, handle, nbio_id, low, high):
        self.calls.append(("lclk_dpm_level", handle, (nbio_id, low, high)))
        self.lclk[handle] = (low, high)

    def _set_apb(self, enabled):
        def set_apb(handle, *pstate):
            self.calls.append(("apb_status", handle, "enable" if enabled else pstate[0]))
            self.apb[handle] = (
                {"apb_disabled": 0, "pstate": 0}
                if enabled
                else {"apb_disabled": 1, "pstate": pstate[0]}
            )

        return set_apb

    def patches(self):
        api = {
            "amdsmi_get_cpu_handles": lambda: {"processor_handles": list(self.power_cap)},
            "amdsmi_get_cpucore_handles": lambda: list(self.boost),
            "amdsmi_get_cpu_family": lambda: self.family,
            "amdsmi_get_cpu_model": lambda: self.model,
            "amdsmi_get_cpu_pwr_efficiency_mode": lambda h: self.pwr_mode[h],
            "amdsmi_get_cpu_socket_power_cap": lambda h: self.power_cap[h],
            "amdsmi_get_cpu_socket_lclk_dpm_level": lambda h, n: {
                "nbio_min_dpm_level": self.lclk[h][0],
                "nbio_max_dpm_level": self.lclk[h][1],
            },
            "amdsmi_get_cpu_core_boostlimit": lambda h: self.boost[h],
            "amdsmi_get_cpu_apb_status": lambda h: dict(self.apb[h]),
            "amdsmi_get_cpu_df_pstate_range": lambda h: {
                "min_pstate": self.df[h][0],
                "max_pstate": self.df[h][1],
            },
            "amdsmi_get_cpu_xgmi_width": lambda h: {
                "min_width": self.xgmi[h][0],
                "max_width": self.xgmi[h][1],
            },
            "amdsmi_cpu_apb_enable": self._set_apb(True),
            "amdsmi_cpu_apb_disable": self._set_apb(False),
            "amdsmi_set_cpu_df_pstate_range": self._setter("df_pstate_range", self.df),
            "amdsmi_set_cpu_xgmi_width": self._setter("xgmi_width", self.xgmi),
            "amdsmi_set_cpu_pwr_efficiency_mode": self._setter(
                "pwr_efficiency_mode", self.pwr_mode
            ),
            "amdsmi_set_cpu_socket_power_cap": self._setter("socket_power_cap", self.power_cap),
            "amdsmi_set_cpu_socket_lclk_dpm_level": self._set_lclk,
            "amdsmi_set_cpu_core_boostlimit": self._setter("core_boostlimit", self.boost),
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
        """Save, run *between*, restore as tearDown would, then run the cleanups."""
        test = FakeTest()
        with self.cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            self.common.save_cpu_state(test)
            if between:
                between()
            if tear_down:
                self.common.restore_cpu_state()
            test.run_cleanups()

    def _failure_lines(self, between=None, tear_down=True):
        with self.assertRaises(AssertionError) as ctx:
            self._run(between, tear_down)
        return str(ctx.exception).splitlines()

    def test_restores_every_entry_in_table_order(self):
        self._run(self.cpu.clobber)
        self.assertEqual(
            self.cpu.calls,
            [
                ("pwr_efficiency_mode", "s0", (4, 55, 130000)),
                ("pwr_efficiency_mode", "s1", (5, 30, 100000)),
                ("socket_power_cap", "s0", 550000),
                ("socket_power_cap", "s1", 540000),
                ("lclk_dpm_level", "s0", (0, 0, 2)),
                ("lclk_dpm_level", "s1", (0, 0, 2)),
                ("df_pstate_range", "s0", (0, 2)),
                ("df_pstate_range", "s1", (0, 2)),
                ("apb_status", "s0", "enable"),
                ("apb_status", "s1", 2),
                ("xgmi_width", "s0", (0, 2)),
                ("xgmi_width", "s1", (1, 2)),
                ("core_boostlimit", "c0", 3700),
                ("core_boostlimit", "c1", 3600),
            ],
        )
        self.assertEqual(
            {name for name, _, _ in self.cpu.calls}, {e.name for e in CPU_STATE_ENTRIES}
        )

    def test_only_changed_values_are_written(self):
        self._run(lambda: self.cpu.boost.update(c1=400))
        self.assertEqual(self.cpu.calls, [("core_boostlimit", "c1", 3600)])

    def test_value_that_does_not_take_fails_and_the_rest_is_restored(self):
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = lambda h, v: None
        self.assertEqual(
            self._failure_lines(self.cpu.clobber),
            [
                "RESTORE FAILED: socket_power_cap socket 0 is 0, expected 550000",
                "RESTORE FAILED: socket_power_cap socket 1 is 0, expected 540000",
                HINT,
            ],
        )
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_errors_while_restoring_are_reported(self):
        def raise_after_write(error):
            written = set()

            def read(h):
                if h in written:
                    error()
                return self.cpu.power_cap[h]

            def write(h, v):
                written.add(h)
                self.cpu.power_cap[h] = v

            return {
                "amdsmi_get_cpu_socket_power_cap": read,
                "amdsmi_set_cpu_socket_power_cap": write,
            }

        cases = (
            (
                {"amdsmi_set_cpu_socket_power_cap": _fail},
                "write failed (AMDSMI_STATUS_NO_HSMP_MSG_SUP)",
            ),
            ({"amdsmi_set_cpu_socket_power_cap": _type_error}, "write failed (TypeError: boom)"),
            (raise_after_write(_fail), "read-back failed (AMDSMI_STATUS_NO_HSMP_MSG_SUP)"),
            (raise_after_write(_type_error), "read-back failed (TypeError: boom)"),
        )
        for overrides, reason in cases:
            with self.subTest(reason=reason):
                self.cpu = FakeCpu()
                self.cpu.overrides = overrides
                lines = self._failure_lines(self.cpu.clobber)
                self.assertIn(
                    f"RESTORE FAILED: socket_power_cap socket 0 {reason}, expected 550000", lines
                )
                self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

    def test_apb_compares_equal_while_enabled_whatever_pstate_reads(self):
        self._run(lambda: self.cpu.apb["s0"].update(pstate=0xFF))
        self.assertEqual(self.cpu.calls, [])

    def test_hsmp_readback_settings_fail_when_the_value_does_not_take(self):
        noop = lambda *_args: None
        cases = (
            ("df_pstate_range", "amdsmi_set_cpu_df_pstate_range"),
            ("apb_status", "amdsmi_cpu_apb_disable"),
            ("apb_status", "amdsmi_cpu_apb_enable"),
            ("xgmi_width", "amdsmi_set_cpu_xgmi_width"),
        )
        for name, setter in cases:
            with self.subTest(setting=name, setter=setter):
                self.cpu = FakeCpu()
                self.cpu.overrides[setter] = noop
                lines = self._failure_lines(self.cpu.clobber)
                self.assertTrue(any(f"RESTORE FAILED: {name} socket " in line for line in lines))

    def test_later_write_that_changes_an_earlier_setting_fails(self):
        def apb_disable_moves_df_range(handle, pstate):
            self.cpu.apb[handle] = {"apb_disabled": 1, "pstate": pstate}
            self.cpu.df[handle] = (5, 5)

        self.cpu.overrides["amdsmi_cpu_apb_disable"] = apb_disable_moves_df_range
        lines = self._failure_lines(self.cpu.clobber)
        prefix = "RESTORE FAILED: df_pstate_range socket 1 is"
        self.assertTrue(any(line.startswith(prefix) for line in lines))

    def test_unchanged_setting_is_reread_after_all_writes(self):
        def apb_disable_zeroes_power_cap(handle, pstate):
            self.cpu.apb[handle] = {"apb_disabled": 1, "pstate": pstate}
            self.cpu.power_cap[handle] = 0

        self.cpu.overrides["amdsmi_cpu_apb_disable"] = apb_disable_zeroes_power_cap
        lines = self._failure_lines(
            lambda: self.cpu.apb.update(s1={"apb_disabled": 1, "pstate": 7})
        )
        self.assertEqual(self.cpu.calls, [])
        self.assertIn("RESTORE FAILED: socket_power_cap socket 1 is 0, expected 540000", lines)

    def test_write_error_is_reported_once(self):
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail
        lines = self._failure_lines(self.cpu.clobber)
        self.assertEqual(sum("socket_power_cap socket 0" in line for line in lines), 1)

    def test_unreadable_value_is_written_and_confirmed(self):
        reads = {"fail_next": False}

        def read(h):
            if reads.pop("fail_next", False):
                raise TypeError("transient")
            return self.cpu.power_cap[h]

        def clobber():
            self.cpu.clobber()
            reads["fail_next"] = True

        self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = read
        self._run(clobber)
        self.assertEqual(self.cpu.power_cap, {"s0": 550000, "s1": 540000})

    def test_failure_is_not_carried_to_the_next_test(self):
        self.cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail
        self._failure_lines(self.cpu.clobber)
        self.cpu = FakeCpu()
        self._run(self.cpu.clobber)

    def test_real_unittest_fails_the_test_after_tear_down(self):
        common, cpu, result, events = self.common, self.cpu, unittest.TestResult(), []
        cpu.overrides["amdsmi_set_cpu_socket_power_cap"] = _fail

        class WritesCpuState(unittest.TestCase):
            def setUp(inner):
                common.save_cpu_state(inner)

            def tearDown(inner):
                common.restore_cpu_state()
                events.append(len(result.failures))

            def test_write(inner):
                cpu.clobber()

        with cpu.patches(), contextlib.redirect_stdout(io.StringIO()):
            WritesCpuState("test_write").run(result)
        self.assertEqual(events, [0])
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn("RESTORE FAILED: socket_power_cap socket 0", result.failures[0][1])

    def test_cleanup_restores_what_tear_down_left(self):
        self._run(self.cpu.clobber, tear_down=False)
        self.assertEqual(self.cpu.boost, {"c0": 3700, "c1": 3600})

        self.cpu.overrides["amdsmi_set_cpu_core_boostlimit"] = _fail
        lines = self._failure_lines(self.cpu.clobber, tear_down=False)
        self.assertEqual(
            lines[0], "restore_cpu_state() did not run in tearDown; restored from cleanup"
        )

    def test_unreadable_items_are_not_saved(self):
        cases = (
            (_fail, []),
            (_type_error, ["SAVE FAILED: socket_power_cap socket 0 (TypeError: boom)"]),
        )
        for error, failures in cases:
            with self.subTest(error=error.__name__):
                self.cpu = FakeCpu()
                self.cpu.overrides["amdsmi_get_cpucore_handles"] = _fail
                self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = lambda h: (
                    error() if h == "s0" else self.cpu.power_cap[h]
                )
                if failures:
                    self.assertEqual(self._failure_lines(self.cpu.clobber), failures)
                else:
                    self._run(self.cpu.clobber)
                written = {(name, h) for name, h, _ in self.cpu.calls}
                self.assertNotIn(("socket_power_cap", "s0"), written)
                self.assertIn(("socket_power_cap", "s1"), written)
                self.assertNotIn("core_boostlimit", {name for name, _ in written})

    def test_no_cpu_sockets_touches_nothing(self):
        for handles in (lambda: {"processor_handles": []}, _fail):
            with self.subTest(handles=handles):
                self.cpu = FakeCpu()
                self.cpu.overrides["amdsmi_get_cpu_handles"] = handles
                self.cpu.overrides["amdsmi_get_cpu_socket_power_cap"] = getter = mock.Mock()
                self._run(self.cpu.clobber)
                getter.assert_not_called()
                self.assertEqual(self.cpu.calls, [])

    def test_pwr_efficiency_mode_only_on_family_1ah_model_50h_5fh(self):
        cases = {
            (0x1A, 0x4F): False,
            (0x1A, 0x50): True,
            (0x1A, 0x5F): True,
            (0x1A, 0x60): False,
            (0x19, 0x50): False,
        }
        for (family, model), supported in cases.items():
            with self.subTest(family=hex(family), model=hex(model)):
                self.cpu = FakeCpu(family, model)
                self._run(self.cpu.clobber)
                written = {name for name, _, _ in self.cpu.calls}
                self.assertEqual("pwr_efficiency_mode" in written, supported)
        self.cpu = FakeCpu()
        self.cpu.overrides["amdsmi_get_cpu_family"] = _fail
        self._run(self.cpu.clobber)
        self.assertNotIn("pwr_efficiency_mode", {name for name, _, _ in self.cpu.calls})

    def test_pwr_efficiency_mode_compares_util_and_ppt_only_in_modes_4_and_5(self):
        self.assertTrue(_same_pwr_efficiency_mode((2, 55, 130000), (2, 0, 0)))
        self.assertFalse(_same_pwr_efficiency_mode((2, 55, 130000), (3, 55, 130000)))
        self.assertTrue(_same_pwr_efficiency_mode((3, 55, 130000), (3, 0, 0)))
        self.assertTrue(_same_pwr_efficiency_mode((6, 55, 130000), (6, 0, 0)))
        self.assertFalse(_same_pwr_efficiency_mode((4, 55, 130000), (4, 55, 0)))
        self.assertFalse(_same_pwr_efficiency_mode((4, 55, 130000), (4, 0, 130000)))
        self.assertTrue(_same_pwr_efficiency_mode((5, 30, 100000), (5, 30, 100000)))
        self.assertFalse(_same_pwr_efficiency_mode((5, 30, 100000), (5, 7, 999)))
