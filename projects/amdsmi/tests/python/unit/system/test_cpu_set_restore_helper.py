#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for Common.check_cpu_set_restore: save first, write only what can be restored."""

import unittest

from common.common import Common, _same_pwr_efficiency_mode, amdsmi

S = amdsmi.AmdSmiStatus


def _raise(status):
    raise amdsmi.AmdSmiLibraryException(status.value)


class FakeCpu:
    """A settable value that rejects anything above *limit* the way the library does."""

    def __init__(
        self, value=100, limit=200, accepts_invalid=False, ignores_restore=False, noop_set=False
    ):
        self.value, self.limit = value, limit
        self.accepts_invalid, self.ignores_restore, self.noop_set = (
            accepts_invalid,
            ignores_restore,
            noop_set,
        )
        self.writes = []

    def get(self, _handle):
        return self.value

    def set(self, _handle, value):
        self.writes.append(value)
        if value > self.limit and not self.accepts_invalid:
            _raise(S.INVAL)
        if self.noop_set or (self.ignores_restore and value == 100):
            return
        self.value = value


class TestCheckCpuSetRestore(unittest.TestCase):
    def setUp(self):
        self.common = Common.for_unit_tests()

    def _run(self, cpu, valid=150, **kw):
        self.common.check_cpu_set_restore("v", "h", cpu.get, cpu.set, valid=valid, **kw)

    def test_well_behaved_device_passes_and_original_is_restored(self):
        cpu = FakeCpu()
        self._run(cpu, invalid=999)
        self.assertEqual(cpu.value, 100)
        self.assertEqual(cpu.writes, [999, 150, 100])

    def test_valid_may_be_derived_from_the_original(self):
        cpu = FakeCpu()
        self._run(cpu, valid=lambda orig: orig + 1)
        self.assertEqual(cpu.writes, [101, 100])

    def test_setter_that_does_nothing_fails(self):
        cpu = FakeCpu(noop_set=True)
        with self.assertRaises(AssertionError):
            self._run(cpu)

    def test_invalid_set_that_succeeds_fails_and_still_restores(self):
        cpu = FakeCpu(accepts_invalid=True)
        with self.assertRaises(AssertionError):
            self._run(cpu, invalid=999)
        self.assertEqual(cpu.value, 100)

    def test_failed_valid_set_still_restores(self):
        cpu = FakeCpu(limit=120)
        with self.assertRaises(AssertionError):
            self._run(cpu)
        self.assertEqual(cpu.writes, [150, 100])
        self.assertEqual(cpu.value, 100)

    def test_restore_that_does_not_take_fails(self):
        cpu = FakeCpu(ignores_restore=True)
        with self.assertRaises(AssertionError):
            self._run(cpu)

    def test_valid_equal_to_original_writes_nothing_valid(self):
        cpu = FakeCpu()
        self._run(cpu, valid=100)
        self.assertEqual(cpu.writes, [100])

    def test_malformed_original_fails_before_any_write(self):
        cpu = FakeCpu()
        with self.assertRaises(AssertionError):
            self._run(cpu, invalid=999, validate=lambda v: "bad" if v == 100 else None)
        self.assertEqual(cpu.writes, [])

    def test_malformed_read_back_fails(self):
        with self.assertRaises(AssertionError):
            self._run(FakeCpu(), validate=lambda v: "bad" if v == 150 else None)

    def test_unsupported_getter_probes_only_with_invalid_and_same_status(self):
        def get(_h):
            _raise(S.NOT_SUPPORTED)

        writes = []
        self.common.check_cpu_set_restore("v", "h", get, lambda h, v: writes.append(v), valid=1)
        self.assertEqual(writes, [])
        self.common.check_cpu_set_restore(
            "v", "h", get, lambda h, v: _raise(S.NOT_SUPPORTED), valid=1, invalid=999
        )
        with self.assertRaises(AssertionError):
            self.common.check_cpu_set_restore(
                "v", "h", get, lambda h, v: _raise(S.NO_HSMP_MSG_SUP), valid=1, invalid=999
            )
        with self.assertRaises(AssertionError):
            self.common.check_cpu_set_restore(
                "v", "h", get, lambda h, v: None, valid=1, invalid=999
            )

    def test_unexpected_getter_status_fails_without_writing(self):
        def get(_h):
            _raise(S.INVAL)

        writes = []
        with self.assertRaises(AssertionError):
            self.common.check_cpu_set_restore(
                "v", "h", get, lambda h, v: writes.append(v), valid=1, invalid=999
            )
        self.assertEqual(writes, [])

    def test_unsupported_cpu_only_probes_invalid(self):
        cpu = FakeCpu()
        self._run(cpu, invalid=999, supported=False)
        self.assertEqual(cpu.writes, [999])
        self.assertEqual(cpu.value, 100)

    def test_efficiency_mode_tuple_is_restored_for_modes_4_and_5(self):
        state = {"v": (4, 55, 130000)}
        writes = []

        def set_(_h, value):
            writes.append(value)
            state["v"] = value

        self.common.check_cpu_set_restore(
            "v", "h", lambda _h: state["v"], set_, valid=(1, 0, 0), same=_same_pwr_efficiency_mode
        )
        self.assertEqual(writes, [(1, 0, 0), (4, 55, 130000)])
        self.assertEqual(state["v"], (4, 55, 130000))
